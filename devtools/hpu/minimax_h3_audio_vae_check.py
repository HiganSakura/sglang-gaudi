"""MiniMax-H3 audio VAE on Gaudi against the CPU: encode a real waveform on the CPU (FP32, the reference-audio
recipe: posterior mean), decode it on the CPU and on the card, and compare each decode to the input and to each other;
then the encode itself on the card against the CPU's.

  minimax_h3_audio_vae_check.py /data/MiniMax-H3/Ref2VA/audio_vae SPEECH.wav [--seconds 5] [--cpu-only]
                                [--save-dir DIR] [--per-module]

Run with one card visible (HABANA_VISIBLE_MODULES) and the Gaudi env of devtools/hpu/minimax_h3_serve.sh; --cpu-only
needs no card. SNR is 10 log10(|x|^2 / |x - y|^2) over the waveform. --per-module runs every decoder submodule on
the card on its CPU input and reports the SNR of its output against the CPU's.
"""

import argparse
import os
import subprocess

import numpy as np
import torch
from safetensors.torch import load_file


def _load_vae(vae_dir: str):
    from sglang.multimodal_gen.configs.models.vaes.minimax_h3_audio import MiniMaxH3AudioVAEConfig
    from sglang.multimodal_gen.runtime.models.vaes.minimax_h3 import MiniMaxH3AudioVAE

    vae = MiniMaxH3AudioVAE(MiniMaxH3AudioVAEConfig())
    state = load_file(os.path.join(vae_dir, "model.safetensors"))
    missing, unexpected = vae.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise RuntimeError(f"audio VAE state dict: missing {missing[:8]}, unexpected {unexpected[:8]}")
    return vae.float().eval()


def _waveform(path: str, seconds: float) -> torch.Tensor:
    """[2, samples] FP32 at 32 kHz through ffmpeg (stereo, resampled)."""
    pcm = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", path, "-t", str(seconds), "-ac", "2", "-ar", "32000", "-f", "f32le", "pipe:1"],
        check=True, capture_output=True,
    ).stdout
    return torch.from_numpy(np.frombuffer(pcm, dtype=np.float32).reshape(-1, 2).T.copy())


def _snr(reference: torch.Tensor, test: torch.Tensor) -> float:
    n = min(reference.shape[-1], test.shape[-1])
    reference, test = reference[..., :n].double(), test[..., :n].double()
    return float(10 * torch.log10(reference.pow(2).sum() / (reference - test).pow(2).sum()))


@torch.no_grad()
def _encode(vae, waveform: torch.Tensor) -> torch.Tensor:
    audio = vae.preprocess(waveform.unsqueeze(1), 32000)
    z = vae.encoder(audio)
    z = vae.pre_block(z.transpose(1, 2)).transpose(1, 2)
    return vae.mean_proj(z).float()


@torch.no_grad()
def _decode(vae, latent: torch.Tensor, device: str) -> torch.Tensor:
    vae = vae.to(device)
    out = vae.decode(latent.to(device))
    if device == "hpu":
        torch.hpu.synchronize()
    return out.float().cpu()


@torch.no_grad()
def _per_module(vae, latent: torch.Tensor) -> None:
    """Each decoder submodule on the card, fed its own CPU input: where the card first departs from the CPU."""
    inputs = {}

    def record(name):
        def hook(module, args, out):
            # Copies: the decoder updates some outputs in place afterwards (xs += ...).
            args = tuple(a.clone() if isinstance(a, torch.Tensor) else a for a in args)
            inputs.setdefault(name, (args, out.clone()))

        return hook

    hooks = [
        module.register_forward_hook(record(name))
        for name, module in vae.named_modules()
        if name.startswith(("dec_in_proj", "decoder")) and name.count(".") <= 4
    ]
    vae.decode(latent)
    for hook in hooks:
        hook.remove()
    modules = dict(vae.named_modules())
    for name, (args, out) in inputs.items():
        module = modules[name].to("hpu")
        got = module(*(a.to("hpu") if isinstance(a, torch.Tensor) else a for a in args))
        torch.hpu.synchronize()
        print(f"{name:48s} {type(modules[name]).__name__:18s} {tuple(out.shape)} SNR {_snr(out, got.cpu()):7.2f} dB",
              flush=True)
        modules[name].to("cpu")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("vae_dir")
    parser.add_argument("audio")
    parser.add_argument("--seconds", type=float, default=5.0)
    parser.add_argument("--cpu-only", action="store_true")
    parser.add_argument("--save-dir", help="write the decodes as WAVs here")
    parser.add_argument("--per-module", action="store_true")
    args = parser.parse_args()

    vae = _load_vae(args.vae_dir)
    waveform = _waveform(args.audio, args.seconds)
    latent = _encode(vae, waveform)
    print(f"input {tuple(waveform.shape)}, latent {tuple(latent.shape)} (std {latent.std():.3f})", flush=True)
    if args.per_module:
        _per_module(vae, latent)
        return
    decodes = {"cpu": _decode(vae, latent, "cpu").squeeze(1)}
    if not args.cpu_only:
        decodes["hpu"] = _decode(vae, latent, "hpu").squeeze(1)
    for name, out in decodes.items():
        print(f"{name} decode {tuple(out.shape)}: SNR vs input {_snr(waveform, out):.2f} dB, finite "
              f"{bool(torch.isfinite(out).all())}", flush=True)
    if "hpu" in decodes:
        print(f"hpu vs cpu decode: SNR {_snr(decodes['cpu'], decodes['hpu']):.2f} dB", flush=True)
        card_latent = _encode(vae.to("hpu"), waveform.to("hpu")).cpu()
        print(f"hpu vs cpu encode (reference audio): latent SNR {_snr(latent, card_latent):.2f} dB", flush=True)
    if args.save_dir:
        os.makedirs(args.save_dir, exist_ok=True)
        for name, out in decodes.items():
            pcm = out.T.contiguous().numpy().astype(np.float32).tobytes()
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "f32le", "-ar", "32000", "-ac", "2", "-i", "pipe:0",
                            os.path.join(args.save_dir, f"audio-vae-{name}.wav")], input=pcm, check=True)


if __name__ == "__main__":
    main()
