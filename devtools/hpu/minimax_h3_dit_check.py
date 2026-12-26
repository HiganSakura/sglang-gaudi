"""MiniMax-H3 DiT pieces on Gaudi against the CPU: real weights, small packed inputs, per-op comparison.

Usage (one free card): HABANA_VISIBLE_MODULES=4 ... minimax_h3_dit_check.py /data/MiniMax-H3/FL2VA/transformer [--block 0]
Builds the time embedder and one DiT block single-process (TP1), loads their checkpoint tensors, runs the
same inputs on the CPU (SDPA attention) and on the card (the platform's attention), and prints cosine /
max error for every submodule output in execution order so the first diverging op stands out.
"""

import argparse
import json
import os

import torch
from safetensors import safe_open


def _stats(name, ref, got):
    ref = ref.detach().float().cpu().reshape(-1)
    got = got.detach().float().cpu().reshape(-1)
    cos = torch.nn.functional.cosine_similarity(ref, got, dim=0).item()
    err = (ref - got).abs()
    print(
        f"{name:40s} cos {cos:.6f}  max err {err.max().item():.4g}  "
        f"ref absmax {ref.abs().max().item():.4g}  got absmax {got.abs().max().item():.4g}  "
        f"finite {bool(torch.isfinite(got).all())}"
    )


def _load(module, prefix, ckpt_dir):
    with open(os.path.join(ckpt_dir, "model.safetensors.index.json")) as f:
        weight_map = json.load(f)["weight_map"]
    from sglang.multimodal_gen.runtime.loader.weight_utils import default_weight_loader

    for name, param in module.named_parameters():
        key = f"{prefix}{name}"
        with safe_open(os.path.join(ckpt_dir, weight_map[key]), "pt") as f:
            tensor = f.get_tensor(key)
        loader = param.weight_loader if hasattr(param, "weight_loader") else default_weight_loader
        loader(param, tensor)
    for name, buf in module.named_buffers():
        key = f"{prefix}{name}"
        if key in weight_map:
            with safe_open(os.path.join(ckpt_dir, weight_map[key]), "pt") as f:
                buf.copy_(f.get_tensor(key))


def _record(module):
    outputs = []

    def hook(name):
        def fn(_mod, _inp, out):
            if isinstance(out, tuple):
                out = out[0]
            if isinstance(out, torch.Tensor):
                outputs.append((name, out.detach().clone()))

        return fn

    for name, sub in module.named_modules():
        if name:
            sub.register_forward_hook(hook(name))
    return outputs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("ckpt_dir")
    parser.add_argument("--block", type=int, default=0)
    parser.add_argument("--rows", type=int, default=512)
    parser.add_argument(
        "--model-layers",
        type=int,
        default=0,
        help="also run the whole model (embed, refiner, N blocks, final layer) on a t2va packed sequence",
    )
    args = parser.parse_args()

    import habana_frameworks.torch  # noqa: F401

    from sglang.multimodal_gen.configs.models.dits.minimax_h3 import MiniMaxH3DiTConfig
    from sglang.multimodal_gen.runtime.distributed.parallel_state import (
        maybe_init_distributed_environment_and_model_parallel,
    )
    from sglang.multimodal_gen.runtime.layers.attention.backends.hpu_fused_sdpa import (
        HPUFusedSDPABackend,
    )
    from sglang.multimodal_gen.runtime.layers.attention.backends.sdpa import SDPABackend
    from sglang.multimodal_gen.runtime.models.dits import minimax_h3 as h3
    from sglang.multimodal_gen.test.single_test_file.component_accuracy.utils import (
        ensure_distributed_env_defaults,
    )

    ensure_distributed_env_defaults()
    maybe_init_distributed_environment_and_model_parallel(tp_size=1, sp_size=1)
    arch = MiniMaxH3DiTConfig().arch_config

    torch.manual_seed(0)
    # time embedder (FP32 island)
    def build_temb():
        temb = h3.MiniMaxH3TimeEmbedder(arch, prefix="time_embedder")
        _load(temb, "time_embedder.", args.ckpt_dir)
        return temb

    t = torch.tensor([937.0])
    with torch.no_grad():
        ref_t = build_temb()(t)
        got_t = build_temb().to("hpu")(t.to("hpu"))
    _stats("time_embedder", ref_t, got_t)
    adaln_input = torch.nn.functional.silu(ref_t).to(torch.bfloat16)

    def build_block():
        block = h3.MiniMaxH3DiTBlock(arch, None, prefix=f"blocks.{args.block}")
        _load(block, f"blocks.{args.block}.", args.ckpt_dir)
        return block.eval()

    rope = h3.MiniMaxH3Rope(arch.rope_inv_freq_len)
    _load(rope, "rope.", args.ckpt_dir)

    rows = args.rows
    used = rows - 64
    text, audio = 64, 64
    tags = torch.cat(
        [
            torch.full((text,), 2),
            torch.full((audio,), 1),
            torch.zeros(rows - text - audio, dtype=torch.long),
        ]
    ).long()
    combined = tags  # one timestep: inverse index 0
    pos = torch.zeros(1, rows, 3)
    vid = torch.arange(rows - text - audio)
    pos[0, text + audio :, 0] = vid // 64
    pos[0, text + audio :, 1] = (vid // 8) % 8
    pos[0, text + audio :, 2] = vid % 8
    pos[0, :text, 0] = torch.arange(text)
    pos[0, text : text + audio, 0] = torch.arange(audio)
    rope_cache = (
        h3._rope_cos_sin_cache(rope(pos), dtype=torch.bfloat16),
        torch.arange(rows, dtype=torch.long),
    )
    cu = torch.tensor([0, used, rows], dtype=torch.int32)
    x = torch.randn(rows, arch.hidden_size).to(torch.bfloat16)

    def run(mod, device):
        recorded = _record(mod)
        with torch.no_grad():
            out = mod(
                x.clone().to(device),
                adaln_input=adaln_input.to(device),
                combined_indices=combined.to(device),
                rope_cache=tuple(r.to(device) for r in rope_cache),
                cu_seqlens=cu.to(device),
                cu_seqlens_host=tuple(cu.tolist()),
                max_seqlen=used,
            )
        return recorded, out

    cpu_block = build_block()
    hpu_block = build_block().to("hpu")
    cpu_block.attn._set_attention_backend(SDPABackend)
    hpu_block.attn._set_attention_backend(HPUFusedSDPABackend)
    ref_rec, ref_out = run(cpu_block, "cpu")
    got_rec, got_out = run(hpu_block, "hpu")
    print(f"hpu attention backend: {hpu_block.attn._attention_backend_enum}")
    for (name, ref), (gname, got) in zip(ref_rec, got_rec):
        assert name == gname, (name, gname)
        _stats(name, ref[:used], got[:used]) if ref.shape[0] == rows else _stats(name, ref, got)
    _stats("block output (used rows)", ref_out[:used], got_out[:used])
    if args.model_layers:
        _check_model(args, arch, SDPABackend, HPUFusedSDPABackend, h3)


def _check_model(args, arch, cpu_backend, hpu_backend, h3):
    import dataclasses

    from sglang.multimodal_gen.configs.models.dits.minimax_h3 import MiniMaxH3DiTConfig
    from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.denoise_loop import (
        MINIMAX_H3_AUDIO_ROW_WIDTH,
        MINIMAX_H3_VIDEO_ROW_WIDTH,
        MiniMaxH3DenoiseBranch,
    )
    from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.packed_sequence import (
        minimax_h3_packed_sequence,
    )

    config = MiniMaxH3DiTConfig()
    config.arch_config = dataclasses.replace(config.arch_config, num_layers=args.model_layers)
    packed = minimax_h3_packed_sequence(
        text_len=24, latent_t=3, latent_h=8, latent_w=8, audio_t=12, include_keyframe_cond=False
    )
    torch.manual_seed(1)
    text = torch.randn(24, 5120).to(torch.bfloat16) * 4
    n_img = int(packed["img_pos"].numel())
    n_audio = int(packed["audio_pos"].numel())
    video_rows = torch.randn(n_img, MINIMAX_H3_VIDEO_ROW_WIDTH)
    audio_rows = torch.randn(n_audio, MINIMAX_H3_AUDIO_ROW_WIDTH)

    def run(device, backend):
        model = h3.MiniMaxH3DiTModel(config=config, hf_config={}, quant_config=None)
        _load(model, "", args.ckpt_dir)
        model = model.eval().to(device)
        attn = [m for m in model.modules() if isinstance(m, h3.MiniMaxH3Attention)]
        for m in attn:
            m._set_attention_backend(backend)
        model._resolved_attention_backend = backend
        branch = MiniMaxH3DenoiseBranch(
            packed=packed, text_embeddings=text, token_tags=packed["token_tags"], device=torch.device(device)
        )
        plan = branch.prepare_timestep_plan(
            video_timesteps=[0.75], audio_timesteps=[0.75], imgvid_cond_noise_aug=0.0, audio_ref_cond_noise_aug=0.0
        )
        kwargs = branch.forward_kwargs(
            video_rows=video_rows.to(device), audio_rows=audio_rows.to(device), step_timesteps=plan[0]
        )
        recorded = _record(model)
        with torch.no_grad():
            out = model(**kwargs)
        return recorded, out

    ref_rec, ref_out = run("cpu", cpu_backend)
    got_rec, got_out = run("hpu", hpu_backend)
    print(f"--- whole model, {args.model_layers} blocks, seq_len {int(packed['seq_len'])} ---")
    for (name, ref), (gname, got) in zip(ref_rec, got_rec):
        assert name == gname, (name, gname)
        if ref.shape != got.shape:
            print(f"{name}: shape {tuple(ref.shape)} vs {tuple(got.shape)}")
            continue
        _stats(name, ref, got)
    _stats("video logits", ref_out[0], got_out[0])
    _stats("audio logits", ref_out[1], got_out[1])


if __name__ == "__main__":
    main()
