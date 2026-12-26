"""SeedVR2-3B (ByteDance-Seed, Apache-2.0) one-step video super-resolution on Gaudi (HPU) or CPU.

The official code (devtools/hpu/seedvr2/setup.sh puts it in $SEEDVR2_ROOT/src) targets CUDA with flash-attn and apex.
This module loads it unchanged and replaces, at import time:

- flash_attn_varlen_func (window attention over packed windows) -> windows grouped by length, one batched
  F.scaled_dot_product_attention per group;
- apex FusedRMSNorm / FusedLayerNorm -> the same math in plain torch (statistics in FP32);
- the high-rank einops layouts that Gaudi eager gets silently wrong (rank-7 DiT patchify / unpatchify, the VAE's
  rank-8 "b (x y z c) f h w -> b c (f z) (h x) (w y)" upsample shuffle) -> chains of rank <= 4 transposes;
- the VAE's self-attention (all latent pixels of a frame; HPU SDPA holds the scores in FP32, 12.9 GB per 1440p
  frame) -> SDPA in query-row blocks, and its upsample conv + shuffle -> blocks of rows (a 34.7 GB workspace whole);
- AdaSingle's per-token copy of the modulation vector (a [tokens, 2560, 3] tensor per layer kind) -> a broadcast;
  same values, batch 1 only.

Everything else (window layout, RoPE, sampler, VAE) is the official code. Use `load()` then `Upscaler.run_chunk()`;
upscale.py is the CLI.
"""

from __future__ import annotations

import math
import os
import sys
import time
import types
import msgspec
import torch
import torch.nn.functional as F

ROOT = os.environ.get("SEEDVR2_ROOT", "/data/seedvr2")
SRC = os.path.join(ROOT, "src")
WEIGHTS = os.path.join(ROOT, "weights")
TEXT_LEN_PAD = None  # set by load(); positive prompt length


# ----------------------------------------------------------------------------------------------------------------
# Stubs for CUDA-only imports.
# ----------------------------------------------------------------------------------------------------------------
class _RMSNorm(torch.nn.Module):
    def __init__(self, normalized_shape, elementwise_affine=True, eps=1e-6):
        super().__init__()
        self.normalized_shape = (normalized_shape,) if isinstance(normalized_shape, int) else tuple(normalized_shape)
        self.eps = eps
        self.weight = torch.nn.Parameter(torch.ones(self.normalized_shape)) if elementwise_affine else None

    def forward(self, x):
        dims = tuple(range(-len(self.normalized_shape), 0))
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(dims, keepdim=True) + self.eps)
        if self.weight is not None:
            y = y * self.weight.float()
        return y.to(x.dtype)


class _LayerNorm(torch.nn.Module):
    def __init__(self, normalized_shape, elementwise_affine=True, eps=1e-5):
        super().__init__()
        self.normalized_shape = (normalized_shape,) if isinstance(normalized_shape, int) else tuple(normalized_shape)
        self.eps = eps
        if elementwise_affine:
            self.weight = torch.nn.Parameter(torch.ones(self.normalized_shape))
            self.bias = torch.nn.Parameter(torch.zeros(self.normalized_shape))
        else:
            self.weight = self.bias = None

    def forward(self, x):
        w = self.weight.float() if self.weight is not None else None
        b = self.bias.float() if self.bias is not None else None
        return F.layer_norm(x.float(), self.normalized_shape, w, b, self.eps).to(x.dtype)


def _install_stubs():
    import importlib.machinery

    import diffusers.models.attention_processor  # noqa: F401  probes flash_attn / apex by spec; import before stubs

    apex = types.ModuleType("apex")
    apex_norm = types.ModuleType("apex.normalization")
    apex_norm.FusedRMSNorm = _RMSNorm
    apex_norm.FusedLayerNorm = _LayerNorm
    apex.normalization = apex_norm
    sys.modules.setdefault("apex", apex)
    sys.modules.setdefault("apex.normalization", apex_norm)

    flash = types.ModuleType("flash_attn")

    def _no_flash(*args, **kwargs):
        raise RuntimeError("flash_attn is not available; seedvr2_hpu replaces FlashAttentionVarlen.forward")

    flash.flash_attn_varlen_func = _no_flash
    for mod in (apex, apex_norm, flash):  # diffusers probes packages with importlib.util.find_spec
        mod.__spec__ = importlib.machinery.ModuleSpec(mod.__name__, None)
    sys.modules.setdefault("flash_attn", flash)


# ----------------------------------------------------------------------------------------------------------------
# Window attention: packed varlen windows -> batched SDPA per window length.
# ----------------------------------------------------------------------------------------------------------------
_PLANS: dict = {}
SDPA_MAX_SCORE_BYTES = 4 << 30  # cap on one SDPA call's [n, heads, L, L] BF16 score matrix


def _plan(cu_seqlens: torch.Tensor, heads: int, device):
    key = (tuple(cu_seqlens.tolist()), heads, str(device))
    plan = _PLANS.get(key)
    if plan is not None:
        return plan
    cu = list(key[0])
    lengths = [b - a for a, b in zip(cu[:-1], cu[1:])]
    by_len: dict[int, list[int]] = {}
    for i, n in enumerate(lengths):
        by_len.setdefault(n, []).append(i)
    perm, groups = [], []
    for n, wins in sorted(by_len.items()):
        per_call = max(1, SDPA_MAX_SCORE_BYTES // (heads * n * n * 2))
        for s in range(0, len(wins), per_call):
            chunk = wins[s : s + per_call]
            groups.append((n, len(chunk)))
            for w in chunk:
                perm.extend(range(cu[w], cu[w + 1]))
    perm_t = torch.tensor(perm, dtype=torch.long)
    inv_t = torch.argsort(perm_t)
    plan = (perm_t.to(device), inv_t.to(device), groups)
    _PLANS[key] = plan
    return plan


def varlen_attention(q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q=None, max_seqlen_k=None, **_):
    """q, k, v: [L, heads, d] packed windows; window i spans cu_seqlens[i]:cu_seqlens[i+1] (same for q and k)."""
    if cu_seqlens_q is not cu_seqlens_k and not torch.equal(cu_seqlens_q, cu_seqlens_k):
        raise ValueError("SeedVR2 window attention uses the same windows for q and k")
    heads, dim = q.shape[1], q.shape[2]
    perm, inv, groups = _plan(cu_seqlens_q, heads, q.device)
    qp, kp, vp = (t.index_select(0, perm) for t in (q, k, v))
    outs, pos = [], 0
    for n, count in groups:
        rows = n * count
        qg, kg, vg = (t[pos : pos + rows].reshape(count, n, heads, dim).transpose(1, 2) for t in (qp, kp, vp))
        o = F.scaled_dot_product_attention(qg, kg, vg)
        outs.append(o.transpose(1, 2).reshape(rows, heads, dim))
        pos += rows
    return torch.cat(outs).index_select(0, inv)


# ----------------------------------------------------------------------------------------------------------------
# VAE mid-block attention: one window per frame over every latent pixel, in query-row blocks.
# ----------------------------------------------------------------------------------------------------------------
# Cap on one VAE SDPA call's [1, heads, rows, L] scores, counted as FP32: HPU SDPA materialises them in FP32, so one
# 2560x1440 frame (L = 180 x 316) alone asks for 12.9 GB and the frames of a chunk go in one call.
VAE_ATTN_MAX_SCORE_BYTES = 2 << 30


def _row_blocked_sdpa(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """[b, heads, L, d] attention, one batch row and one block of query rows per call (softmax is per row: exact)."""
    b, heads, L, _ = q.shape
    rows = max(1, VAE_ATTN_MAX_SCORE_BYTES // (heads * k.shape[2] * 4))
    outs = []
    for i in range(b):
        qi, ki, vi = q[i : i + 1], k[i : i + 1], v[i : i + 1]
        outs.append(torch.cat([F.scaled_dot_product_attention(qi[:, :, s : s + rows], ki, vi)
                               for s in range(0, L, rows)], dim=2))
    return torch.cat(outs)


class VaeAttnProcessor:
    """diffusers AttnProcessor2_0 for the VAE's self-attention blocks (4-D input, group norm, no mask or cross
    attention), with the SDPA in row blocks."""

    def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None, temb=None, **_):
        if encoder_hidden_states is not None or attention_mask is not None or attn.spatial_norm is not None:
            raise NotImplementedError("VaeAttnProcessor covers mask-free spatial self-attention only")
        if attn.norm_q is not None or attn.norm_k is not None:
            raise NotImplementedError("VaeAttnProcessor: q/k norms")
        residual = hidden_states
        b, c, h, w = hidden_states.shape
        x = hidden_states.view(b, c, h * w).transpose(1, 2)
        if attn.group_norm is not None:
            x = attn.group_norm(x.transpose(1, 2)).transpose(1, 2)
        q, k, v = attn.to_q(x), attn.to_k(x), attn.to_v(x)
        head_dim = k.shape[-1] // attn.heads
        q, k, v = (t.view(b, -1, attn.heads, head_dim).transpose(1, 2) for t in (q, k, v))
        out = _row_blocked_sdpa(q, k, v).transpose(1, 2).reshape(b, -1, attn.heads * head_dim).to(q.dtype)
        out = attn.to_out[1](attn.to_out[0](out))
        out = out.transpose(-1, -2).reshape(b, c, h, w)
        if attn.residual_connection:
            out = out + residual
        return out / attn.rescale_output_factor


# ----------------------------------------------------------------------------------------------------------------
# Rank <= 4 layout replacements.
# ----------------------------------------------------------------------------------------------------------------
def patchify(x: torch.Tensor, h: int, w: int) -> torch.Tensor:
    """[T, H*h, W*w, c] -> [T, H, W, h*w*c] (einops "(T 1) (H h) (W w) c -> T H W (1 h w c)")."""
    T, HH, WW, c = x.shape
    H, W = HH // h, WW // w
    x = x.reshape(T * H, h, W, w * c).transpose(1, 2)
    return x.reshape(T, H, W, h * w * c)


def unpatchify(x: torch.Tensor, h: int, w: int) -> torch.Tensor:
    """[T, H, W, h*w*c] -> [T, H*h, W*w, c]."""
    T, H, W, C = x.shape
    c = C // (h * w)
    x = x.reshape(T * H, W, h, w * c).transpose(1, 2)
    return x.reshape(T, H * h, W * w, c)


def upsample_shuffle(t: torch.Tensor, x: int, y: int, z: int) -> torch.Tensor:
    """[b, (x y z c), f, h, w] -> [b, c, f*z, h*x, w*y] with rank <= 4 transposes."""
    b, C, f, h, w = t.shape
    c = C // (x * y * z)
    outs = []
    for bi in range(b):
        a = t[bi].reshape(x * y * z, c, f * h * w).transpose(0, 1).contiguous()  # c, (x y z), (f h w)
        a = a.reshape(c * x * y, z, f, h * w).transpose(1, 2).contiguous()  # (c x y), f, z, (h w)
        a = a.reshape(c, x * y, f * z, h * w).transpose(1, 2).contiguous()  # c, (f z), (x y), (h w)
        n = c * f * z
        a = a.reshape(n * x, y, h, w).transpose(1, 2).contiguous()  # (n x), h, y, w
        a = a.reshape(n, x, h, y * w).transpose(1, 2).contiguous()  # n, h, x, (y w)
        a = a.reshape(n * h * x, y, w).transpose(1, 2).contiguous()  # (n h x), w, y
        outs.append(a.reshape(c, f * z, h * x, w * y))
    return torch.stack(outs)


# Elements one VAE SiLU launch covers. The SiLUs run on the norm wrapper's "(b t) c h w -> b c t h w" views, and on
# those strided views a 1440p one took a 26 GB Synapse workspace; storage-order blocks take next to none.
VAE_SILU_BLOCK = 64 << 20


class BlockedSiLU(torch.nn.Module):
    """In place over storage-order blocks: every VAE SiLU input is a fresh norm output that nothing reads again."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dense = x.permute(sorted(range(x.ndim), key=lambda d: -x.stride(d)))
        if not dense.is_contiguous():
            raise ValueError(f"BlockedSiLU needs a dense tensor, got strides {x.stride()} for {tuple(x.shape)}")
        flat = dense.view(-1)
        for s in range(0, flat.numel(), VAE_SILU_BLOCK):
            F.silu(flat[s : s + VAE_SILU_BLOCK], inplace=True)
        return x


# Output bytes of one upscale-conv + shuffle block. Whole, a 1440p decoder one ([1, 1024, 5, 720, 1264], 9.3 GB) took
# a 34.7 GB Synapse workspace (with Synapse output permutes on), which the pool then keeps; a block needed 0.7 GB.
UPSAMPLE_MAX_BLOCK_BYTES = 256 << 20


def conv_upsample_shuffle(conv: torch.nn.Module, t: torch.Tensor, x: int, y: int, z: int) -> torch.Tensor:
    """upsample_shuffle(conv(t)) for a pointwise conv, in blocks of input rows (exact: each output row block
    depends only on its input rows)."""
    if tuple(conv.kernel_size) != (1, 1, 1):
        raise ValueError(f"conv_upsample_shuffle needs a 1x1x1 conv, got {conv.kernel_size}")
    b, _, f, h, w = t.shape
    rows = max(1, UPSAMPLE_MAX_BLOCK_BYTES // (conv.out_channels * b * f * w * t.element_size()))
    if rows >= h:
        return upsample_shuffle(conv(t), x, y, z)
    c = conv.out_channels // (x * y * z)
    out = t.new_empty(b, c, f * z, h * x, w * y)
    for r in range(0, h, rows):
        e = min(r + rows, h)
        out[:, :, :, r * x : e * x] = upsample_shuffle(conv(t[:, :, :, r:e]), x, y, z)
    return out


# ----------------------------------------------------------------------------------------------------------------
# Patches applied to the official modules.
# ----------------------------------------------------------------------------------------------------------------
def _apply_patches(device, replace_layouts: bool):
    import common.distributed as cd
    import common.distributed.basic as cdb
    import projects.video_diffusion_sr.infer as infer_mod
    from models.dit import attention as attn_v1_mod
    from models.dit_v2 import attention as attn_mod
    from models.dit_v2 import modulation as mod_mod
    from models.dit_v2 import na
    from models.dit_v2.patch import patch_v1
    from models.video_vae_v3.modules import attn_video_vae as vae_mod
    from models.video_vae_v3.modules.causal_inflation_lib import causal_norm_wrapper, remove_head
    from models.video_vae_v3.modules.types import MemoryState

    dev = torch.device(device)
    for m in (cd, cdb, infer_mod):
        m.get_device = lambda: dev

    # Both DiT generations (dit_v2: the 3B, dit: the 7B) attend through flash_attn's varlen kernel.
    for m in (attn_mod, attn_v1_mod):
        m.FlashAttentionVarlen.forward = lambda self, *a, **kw: varlen_attention(*a, **kw)
    if not replace_layouts:  # the official einops layouts and AdaSingle (CPU reference)
        return

    def patch_in(self, vid, vid_shape, cache=None):
        from common.cache import Cache

        cache = (cache or Cache(disable=True)).namespace("patch")
        cache("vid_shape_before_patchify", lambda: vid_shape)
        t, h, w = self.patch_size
        assert t == 1, "SeedVR2-3B patch is (1, 2, 2)"
        vids = [patchify(x, h, w) for x in na.unflatten(vid, vid_shape)]
        vid, vid_shape = na.flatten(vids)
        return self.proj(vid), vid_shape

    def patch_out(self, vid, vid_shape, cache=None):
        t, h, w = self.patch_size
        assert t == 1
        vid = self.proj(vid)
        vids = [unpatchify(x, h, w) for x in na.unflatten(vid, vid_shape)]
        return na.flatten(vids)

    patch_v1.NaPatchIn.forward = patch_in
    patch_v1.NaPatchOut.forward = patch_out

    # The 7B's DiT (models.dit) patches the same (1, 2, 2) way, through rank-5 einops layouts: same replacements.
    from models.dit import na as na_v1
    from models.dit import patch as patch_dit_v1

    def patch_in_v1(self, vid, vid_shape):
        t, h, w = self.patch_size
        assert t == 1, "SeedVR2-7B patch is (1, 2, 2)"
        vids = [patchify(x, h, w) for x in na_v1.unflatten(vid, vid_shape)]
        vid, vid_shape = na_v1.flatten(vids)
        return self.proj(vid), vid_shape

    def patch_out_v1(self, vid, vid_shape, cache=None):
        t, h, w = self.patch_size
        assert t == 1
        vid = self.proj(vid)
        vids = [unpatchify(x, h, w) for x in na_v1.unflatten(vid, vid_shape)]
        return na_v1.flatten(vids)

    patch_dit_v1.NaPatchIn.forward = patch_in_v1
    patch_dit_v1.NaPatchOut.forward = patch_out_v1

    def ada_forward(self, hid, emb, layer, mode, cache=None, branch_tag="", hid_len=None):
        if emb.shape[0] != 1:
            raise ValueError("seedvr2_hpu AdaSingle broadcast supports batch 1 only")
        idx = self.layers.index(layer)
        # Official forward caches this under "emb_repeat_{idx}_{branch}" shared by every block, so the output
        # layer (layers=["out"], idx 0) gets the blocks' attn split (layers=["attn", "mlp"]); reproduce that.
        n_layers = 2 if self.layers == ["out"] else len(self.layers)
        e = emb.reshape(1, -1, n_layers, 3)[0, :, idx, :]
        shift_a, scale_a, gate_a = e.unbind(-1)
        if mode == "in":
            hid = (hid * (scale_a + getattr(self, f"{layer}_scale"))).to(hid.dtype)
            return (hid + (shift_a + getattr(self, f"{layer}_shift"))).to(hid.dtype)
        if mode == "out":
            return (hid * (gate_a + getattr(self, f"{layer}_gate"))).to(hid.dtype)
        raise NotImplementedError(mode)

    mod_mod.AdaSingle.forward = ada_forward

    def upsample3d_forward(self, hidden_states, output_size=None, memory_state=MemoryState.DISABLED, **kwargs):
        assert hidden_states.shape[1] == self.channels
        if self.norm is not None:
            hidden_states = causal_norm_wrapper(self.norm, hidden_states)
        assert not self.use_conv_transpose
        if self.slicing:
            split = hidden_states.size(2) // 2
            parts = list(hidden_states.split([split, hidden_states.size(2) - split], dim=2))
        else:
            parts = [hidden_states]
        for i in range(len(parts)):
            parts[i] = conv_upsample_shuffle(
                self.upscale_conv, parts[i], self.spatial_ratio, self.spatial_ratio, self.temporal_ratio
            )
        if self.temporal_up and memory_state != MemoryState.ACTIVE:
            parts[0] = remove_head(parts[0])
        hidden_states = parts[0] if not self.slicing else None
        if self.use_conv:
            conv = self.conv if self.name == "conv" else self.Conv2d_0
            if self.slicing:
                raise NotImplementedError("sliced upsample conv")
            hidden_states = conv(hidden_states, memory_state=memory_state)
        return hidden_states if not self.slicing else torch.cat(parts, dim=2)

    vae_mod.Upsample3D.forward = upsample3d_forward


# ----------------------------------------------------------------------------------------------------------------
# Model loading and one chunk of video.
# ----------------------------------------------------------------------------------------------------------------
def _sync(device):
    if str(device).startswith("hpu"):
        torch.hpu.synchronize()


def _mem_gib(device):
    if str(device).startswith("hpu"):
        return torch.hpu.max_memory_allocated() / 2**30
    return float("nan")


def _reset_mem(device):
    if str(device).startswith("hpu"):
        torch.hpu.reset_peak_memory_stats()


class Precision(msgspec.Struct):
    dit_weights: torch.dtype = torch.float32  # checkpoint dtype is kept, compute under autocast
    autocast: torch.dtype | None = torch.bfloat16  # None = no autocast (FP32 reference)
    vae: torch.dtype = torch.bfloat16


class StageTimes(msgspec.Struct):
    encode_s: float = 0.0
    dit_s: float = 0.0
    decode_s: float = 0.0
    encode_peak_gib: float = 0.0
    dit_peak_gib: float = 0.0
    decode_peak_gib: float = 0.0
    decode_tiles: int = 1
    tokens: int = 0
    latent_shape: list = []


# The DiT a model size runs: config directory and checkpoint under WEIGHTS. The 7B is the ComfyUI FP8 E4M3 cast of
# ByteDance-Seed/SeedVR2-7B (numz/SeedVR2_comfyUI @09ced710, plain per-tensor casts, no scales): FP8 is only its
# storage, the weights are upcast at load (_load_safetensors_dit).
MODELS = {
    "3b": ("configs_3b", "seedvr2_ema_3b.pth"),
    "7b": ("configs_7b", "seedvr2_ema_7b_fp8_e4m3fn.safetensors"),
}


class Upscaler:
    def __init__(self, device: str = "hpu", precision: Precision | None = None, vae_split: int = 4,
                 vae_conv_max_mem: float = math.inf, seed: int = 666, model: str = "3b"):
        if model not in MODELS:
            raise ValueError(f"unknown SeedVR2 model {model!r}; one of {sorted(MODELS)}")
        self.model = model
        self.device = torch.device(device)
        self.precision = precision or Precision()
        self.seed = seed
        cwd = os.getcwd()
        os.chdir(SRC)  # the official configs use paths relative to the checkout
        try:
            self._load(vae_split, vae_conv_max_mem)
        finally:
            os.chdir(cwd)

    def _load(self, vae_split, vae_conv_max_mem):
        from common.config import load_config
        from omegaconf import OmegaConf
        from projects.video_diffusion_sr.infer import VideoDiffusionInfer

        config_dir, checkpoint = MODELS[self.model]
        checkpoint = os.path.join(WEIGHTS, checkpoint)
        config = load_config(os.path.join(SRC, config_dir, "main.yaml"))
        runner = VideoDiffusionInfer(config)
        OmegaConf.set_readonly(runner.config, False)
        runner.config.vae.checkpoint = os.path.join(WEIGHTS, "ema_vae.pth")
        runner.config.vae.dtype = str(self.precision.vae).replace("torch.", "")
        runner.config.vae.slicing.split_size = vae_split
        runner.config.diffusion.cfg.scale = 1.0
        runner.config.diffusion.cfg.rescale = 0.0
        runner.config.diffusion.timesteps.sampling.steps = 1
        if checkpoint.endswith(".safetensors"):
            self._load_safetensors_dit(runner, checkpoint)
            runner.dit.to(device=self.device).eval()  # weights keep the storage dtype the load chose
        else:
            runner.configure_dit_model(device="cpu", checkpoint=checkpoint)
            runner.dit.to(device=self.device, dtype=self.precision.dit_weights).eval()
        runner.configure_vae_model()
        from diffusers.models.attention_processor import Attention
        from models.video_vae_v3.modules.causal_inflation_lib import InflatedCausalConv3d

        for mod in runner.vae.modules():
            if isinstance(mod, Attention):
                mod.set_processor(VaeAttnProcessor())
            for name, child in mod.named_children():
                if isinstance(child, torch.nn.SiLU):
                    setattr(mod, name, BlockedSiLU())
        self._causal_convs = [m for m in runner.vae.modules() if isinstance(m, InflatedCausalConv3d)]
        runner.vae.set_memory_limit(conv_max_mem=vae_conv_max_mem, norm_max_mem=vae_conv_max_mem)
        # The conv splits are sized from the input; scale widening convs by in/out so they split by their output too
        # (the encoder's 3 -> 128 conv_in, unsplit on 1440p frames, took a 20 GB Synapse workspace).
        for conv in self._causal_convs:
            if conv.out_channels > conv.in_channels:
                conv.memory_limit *= conv.in_channels / conv.out_channels
        runner.configure_diffusion()
        self.runner = runner
        self.pos_emb = torch.load(os.path.join(WEIGHTS, "pos_emb.pt"), map_location="cpu")
        self.neg_emb = torch.load(os.path.join(WEIGHTS, "neg_emb.pt"), map_location="cpu")

    def _load_safetensors_dit(self, runner, checkpoint: str) -> None:
        """configure_dit_model's checkpoint load for a safetensors file: FP8 tensors upcast to the DiT dtype, except
        matrix weights under BF16 autocast, which go to BF16 (E4M3 is exact in BF16 and autocast feeds them to the
        matmuls as BF16 anyway: bit-identical outputs, 15.4 GiB on the card instead of 31). Vectors (modulation, norms) stay
        FP32: in BF16 their elementwise math rounds differently (DiT output rel. L2 0.023)."""
        from common.distributed.meta_init_utils import meta_non_persistent_buffer_init_fn
        from safetensors.torch import load_file

        runner.configure_dit_model(device="cpu", checkpoint=None)
        state = load_file(checkpoint, device="cpu")
        fp8 = (torch.float8_e4m3fn, torch.float8_e5m2)
        bf16 = set()
        if self.precision.autocast == torch.bfloat16:
            bf16 = {k for k, p in runner.dit.named_parameters() if p.ndim >= 2}
        state = {k: (v.to(torch.bfloat16 if k in bf16 else self.precision.dit_weights) if v.dtype in fp8 else v)
                 for k, v in state.items()}
        info = runner.dit.load_state_dict(state, strict=True, assign=True)
        print(f"Loading pretrained ckpt from {checkpoint}: {info}")
        runner.dit = meta_non_persistent_buffer_init_fn(runner.dit)

    def _autocast(self):
        if self.precision.autocast is None:
            return torch.autocast(self.device.type, enabled=False)
        return torch.autocast(self.device.type, dtype=self.precision.autocast)

    @torch.no_grad()
    def encode(self, video: torch.Tensor) -> torch.Tensor:
        """video [c, t, H, W] in [-1, 1] (t = 4n+1, H, W multiples of 16) -> latent [t', h, w, 16]."""
        latent = self.runner.vae_encode([video.to(self.device)])[0]
        self._drop_vae_memory()
        return latent

    @torch.no_grad()
    def dit(self, latent: torch.Tensor, noise: torch.Tensor | None = None) -> torch.Tensor:
        if self.model == "7b":
            from models.dit import na
        else:
            from models.dit_v2 import na

        runner = self.runner
        if noise is None:
            g = torch.Generator().manual_seed(self.seed)
            noise = torch.randn(latent.shape, generator=g, dtype=torch.float32).to(self.device, latent.dtype)
        cond = runner.get_condition(noise, task="sr", latent_blur=latent)  # cond noise scale 0: latent as is
        latents, latents_shapes = na.flatten([noise])
        latents_cond, _ = na.flatten([cond])
        txt, txt_shape = na.flatten([self.pos_emb.to(self.device, torch.float32)])  # BF16-exact; autocast recasts
        with self._autocast():
            out = runner.sampler.sample(
                x=latents,
                f=lambda args: runner.dit(
                    vid=torch.cat([args.x_t, latents_cond], dim=-1),
                    txt=txt,
                    vid_shape=latents_shapes,
                    txt_shape=txt_shape,
                    timestep=args.t.repeat(1),
                ).vid_sample,
            )
        return na.unflatten(out, latents_shapes)[0]

    @torch.no_grad()
    def decode(self, latent: torch.Tensor, tiling=None) -> torch.Tensor:
        """latent [t', h, w, 16] -> video [c, t, H, W] in about [-1, 1]; with a plan.DecodeTiling, decoded in
        spatial tiles and returned on the CPU in FP32."""
        if tiling is not None:
            return self._decode_tiled(latent, tiling)
        video = self.runner.vae_decode([latent])[0]
        self._drop_vae_memory()
        return video

    def _decode_tiled(self, latent: torch.Tensor, tiling) -> torch.Tensor:
        """Each tile (a row span x a column span, plan.DecodeTiling) runs through all its temporal slices with its own
        causal state, then is cross-faded into the frame on the CPU: its weight is the product of its row and column
        weights (plan.tile_weights), so the weights still sum to 1 at every pixel. Not the whole-frame function:
        group-norm statistics and the mid-block attention see one tile."""
        import plan

        scale = plan.VAE_SCALE
        h_weights = dict(zip(tiling.h, plan.tile_weights(tiling.h, tiling.margin)))
        w_weights = dict(zip(tiling.w, plan.tile_weights(tiling.w, tiling.margin)))
        out = None
        for (hs, he), (ws, we) in tiling.tiles():
            z = latent.narrow(1, hs, he - hs).narrow(2, ws, we - ws).contiguous()
            tile = self.runner.vae_decode([z])[0].float().cpu()  # [c, t, H, W]
            self._drop_vae_memory()
            if out is None:
                out = torch.zeros(*tile.shape[:2], latent.shape[1] * scale, latent.shape[2] * scale, dtype=torch.float32)
            wh = torch.tensor(h_weights[(hs, he)], dtype=torch.float32)
            ww = torch.tensor(w_weights[(ws, we)], dtype=torch.float32)
            used_h, used_w = wh.nonzero().flatten(), ww.nonzero().flatten()
            a, b = int(used_h[0]), int(used_h[-1]) + 1
            c, d = int(used_w[0]), int(used_w[-1]) + 1
            weight = wh[a:b].view(-1, 1) * ww[c:d].view(1, -1)
            out[:, :, hs * scale + a : hs * scale + b, ws * scale + c : ws * scale + d].add_(
                tile[:, :, a:b, c:d] * weight)
        return out

    def _drop_vae_memory(self) -> None:
        """The causal convs keep each temporal slice's tail for the next slice; once a clip is through, that only
        holds device memory (~13 GB after a 2560x1440 encode) through the DiT and the decode."""
        for conv in self._causal_convs:
            conv.memory = None

    def run_chunk(self, video: torch.Tensor, tiling=None, checkpoint=None) -> tuple[torch.Tensor, StageTimes]:
        """video [c, t, H, W] -> upscaled [c, t, H, W]. `tiling`: a plan.DecodeTiling for the VAE decode.
        `checkpoint()` runs between the stages and may raise to abandon the chunk (nothing is left on the card)."""
        checkpoint = checkpoint or (lambda: None)
        st = StageTimes()
        dev = self.device
        _sync(dev), _reset_mem(dev)
        t0 = time.perf_counter()
        latent = self.encode(video)
        _sync(dev)
        t1 = time.perf_counter()
        st.encode_peak_gib = _mem_gib(dev)
        checkpoint()
        _reset_mem(dev)
        sample = self.dit(latent)
        _sync(dev)
        t2 = time.perf_counter()
        st.dit_peak_gib = _mem_gib(dev)
        checkpoint()
        _reset_mem(dev)
        out = self.decode(sample, tiling=tiling)
        _sync(dev)
        t3 = time.perf_counter()
        st.decode_peak_gib = _mem_gib(dev)
        st.encode_s, st.dit_s, st.decode_s = t1 - t0, t2 - t1, t3 - t2
        st.decode_tiles = 1 if tiling is None else len(tiling.tiles())
        st.latent_shape = list(latent.shape)
        st.tokens = int(latent.shape[0] * (latent.shape[1] // 2) * (latent.shape[2] // 2))
        return out, st


def setup(device: str, replace_layouts: bool = True):
    """Import the official code with the CUDA-only pieces replaced. Call before Upscaler().

    replace_layouts=False keeps the official einops layouts and AdaSingle (a CPU reference for the replacements).
    """
    if device.startswith("hpu"):
        import habana_frameworks.torch.core  # noqa: F401  lazy mode does not autoload the HPU backend
    for p in (os.path.join(ROOT, "pydeps"), SRC):
        if p not in sys.path:
            sys.path.insert(0, p)
    _install_stubs()
    _apply_patches(device, replace_layouts)
    if not torch.distributed.is_initialized():  # the official @log_runtime calls barrier(); one process, one rank
        torch.distributed.init_process_group("gloo", store=torch.distributed.HashStore(), rank=0, world_size=1)
