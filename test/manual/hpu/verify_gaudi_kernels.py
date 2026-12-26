"""Verify the `sglang.kernels.ops.hpu` kernels against the Gaudi2 Triton backend.

Run this on a Gaudi2 host with the backend installed (see
``3rdparty/README.md``). For every kernel in
``python/sglang/kernels/ops/hpu/triton_kernels.py`` it checks the full path:

    @triton.jit -> TTIR -> strict matcher -> TPC-C -> tpc-clang -> ELF

The backend is strict and fails closed, so a kernel that drifts from the TTIR
shape its matcher expects shows up here as a compile error rather than as a
miscompile on the card.

This cannot be a CPU CI test: it needs a Gaudi-enabled Triton and ``tpc-clang``,
neither of which has a macOS or plain-x86 build. The CPU-side counterparts
(the torch references, the dispatch vocabulary, the registration) live in
``test/registered/unit/test_gaudi_v41_triton_kernels.py``.

    python test/manual/hpu/verify_gaudi_kernels.py
"""

from __future__ import annotations

import argparse
import pathlib
import shutil
import subprocess
import sys
import tempfile
import traceback

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
KERNEL_DIR = REPO_ROOT / "python" / "sglang" / "kernels" / "ops" / "hpu"


def import_kernels():
    """Import the kernel module without importing the whole sglang package.

    ``triton_kernels`` has exactly one intra-package import (``blocks``); the
    two files are copied to a scratch directory with that import rewritten, so
    this runs on a host whose venv lacks sglang's dependency chain.
    """
    scratch = pathlib.Path(tempfile.mkdtemp(prefix="hpu_kernels_"))
    for name in ("triton_kernels.py", "blocks.py"):
        shutil.copy(KERNEL_DIR / name, scratch / name)
    source = (scratch / "triton_kernels.py").read_text()
    (scratch / "triton_kernels.py").write_text(
        source.replace(
            "from sglang.kernels.ops.hpu.blocks import",
            "from blocks import",
        )
    )
    sys.path.insert(0, str(scratch))
    import triton_kernels  # noqa: PLC0415

    return triton_kernels


def build_cases(tk):
    """(name, kernel, signature, constexprs, expected KernelKind)."""
    fp8_quant_signature = {
        "input_ptr": "*bf16",
        "output_ptr": "*fp8e4nv",
        "scale_ptr": "*fp32",
        "N_COLS": "constexpr",
        "BLOCK_SIZE": "constexpr",
        "FP8_MAX": "constexpr",
        "SCALE_EPSILON": "constexpr",
    }
    return [
        (
            "gaudi_add_f32",
            tk.gaudi_add_f32,
            {
                "lhs_ptr": "*fp32",
                "rhs_ptr": "*fp32",
                "output_ptr": "*fp32",
                "bound": "i32",
                "BLOCK_SIZE": "constexpr",
            },
            {"BLOCK_SIZE": 256},
            "elementwise",
        ),
        (
            "gaudi_add_bf16",
            tk.gaudi_add_bf16,
            {
                "lhs_ptr": "*bf16",
                "rhs_ptr": "*bf16",
                "output_ptr": "*bf16",
                "bound": "i32",
                "BLOCK_SIZE": "constexpr",
            },
            {"BLOCK_SIZE": 256},
            "elementwise",
        ),
        (
            # The DeepSeek-V4.1 attention norm: n_cols 5120, block 8192.
            "gaudi_fused_add_rms_norm_bf16",
            tk.gaudi_fused_add_rms_norm_bf16,
            {
                "hidden_ptr": "*bf16",
                "residual_ptr": "*bf16",
                "weight_ptr": "*bf16",
                "output_ptr": "*bf16",
                "residual_output_ptr": "*bf16",
                "epsilon": "fp32",
                "N_COLS": "constexpr",
                "BLOCK_SIZE": "constexpr",
            },
            {"N_COLS": 5120, "BLOCK_SIZE": 8192},
            "fused_add_rms_norm",
        ),
        (
            # The DeepSeek-V4.1 plain norm: q_norm / kv_norm / the final norm.
            "gaudi_rms_norm_bf16",
            tk.gaudi_rms_norm_bf16,
            {
                "input_ptr": "*bf16",
                "weight_ptr": "*bf16",
                "output_ptr": "*bf16",
                "epsilon": "fp32",
                "N_COLS": "constexpr",
                "BLOCK_SIZE": "constexpr",
            },
            {"N_COLS": 5120, "BLOCK_SIZE": 8192},
            "rms_norm",
        ),
        (
            # math.quantize_activation: through E4M3 and back.
            "gaudi_quant_roundtrip_bf16",
            tk.gaudi_quant_roundtrip_bf16,
            {
                "input_ptr": "*bf16",
                "output_ptr": "*bf16",
                "N_COLS": "constexpr",
                "BLOCK_SIZE": "constexpr",
                "FP8_MAX": "constexpr",
                "SCALE_EPSILON": "constexpr",
            },
            {
                "N_COLS": 5120,
                "BLOCK_SIZE": 8192,
                "FP8_MAX": 240.0,
                "SCALE_EPSILON": 1.0e-8,
            },
            "quant_roundtrip",
        ),
        (
            "gaudi_dynamic_quant_bf16_fp8",
            tk.gaudi_dynamic_quant_bf16_fp8,
            fp8_quant_signature,
            {
                "N_COLS": 5120,
                "BLOCK_SIZE": 8192,
                "FP8_MAX": 240.0,
                "SCALE_EPSILON": 1.0e-8,
            },
            "dynamic_quant",
        ),
        (
            # The fused shared-expert epilogue: width 3584, block 4096.
            "gaudi_silu_and_mul_dynamic_quant_bf16_fp8",
            tk.gaudi_silu_and_mul_dynamic_quant_bf16_fp8,
            fp8_quant_signature,
            {
                "N_COLS": 3584,
                "BLOCK_SIZE": 4096,
                "FP8_MAX": 240.0,
                "SCALE_EPSILON": 1.0e-8,
            },
            "silu_and_mul_dynamic_quant",
        ),
        (
            "gaudi_silu_and_mul_bf16",
            tk.gaudi_silu_and_mul_bf16,
            {
                "input_ptr": "*bf16",
                "output_ptr": "*bf16",
                "N_COLS": "constexpr",
                "BLOCK_SIZE": "constexpr",
            },
            {"N_COLS": 3584, "BLOCK_SIZE": 128},
            "silu_and_mul",
        ),
        (
            # DeepSeek-V4.1's swiglu_limit, which the vendor MoE kernel omits.
            "gaudi_silu_and_mul_clamp_bf16",
            tk.gaudi_silu_and_mul_clamp_bf16,
            {
                "input_ptr": "*bf16",
                "output_ptr": "*bf16",
                "limit": "fp32",
                "N_COLS": "constexpr",
                "BLOCK_SIZE": "constexpr",
            },
            {"N_COLS": 3584, "BLOCK_SIZE": 128},
            "silu_and_mul",
        ),
    ]


def compile_tpc_c(source: str, tpc_clang: str) -> tuple[bool, str]:
    with tempfile.TemporaryDirectory() as directory:
        src = pathlib.Path(directory) / "kernel.c"
        obj = pathlib.Path(directory) / "kernel.o"
        src.write_text(source)
        result = subprocess.run(
            [
                tpc_clang,
                "-Wall",
                "-Werror",
                "-march=gaudi2",
                "-O2",
                "-c",
                str(src),
                "-o",
                str(obj),
            ],
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            lines = result.stderr.strip().splitlines()
            return False, (lines[0][:300] if lines else "failed")
        if not obj.read_bytes().startswith(b"\x7fELF"):
            return False, "output is not an ELF"
    return True, "ELF"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--keep-going",
        action="store_true",
        help="report every kernel instead of stopping at the first failure",
    )
    args = parser.parse_args()

    import triton
    from triton.backends.compiler import GPUTarget
    from triton.backends.gaudi.artifact import GaudiKernelArtifactV1
    from triton.compiler import ASTSource

    tpc_clang = shutil.which("tpc-clang")
    if tpc_clang is None:
        print("tpc-clang is not on PATH", file=sys.stderr)
        return 2

    tk = import_kernels()
    cases = build_cases(tk)
    target = GPUTarget("gaudi", "gaudi2")
    failures = 0

    for name, fn, signature, constexprs, expected_kind in cases:
        try:
            compiled = triton.compile(
                ASTSource(fn=fn, signature=signature, constexprs=constexprs),
                target=target,
            )
        except Exception as exc:  # noqa: BLE001 - report the diagnostic, keep going
            failures += 1
            print(
                f"FAIL  {name}: {type(exc).__name__}: {str(exc).splitlines()[0][:200]}"
            )
            for line in traceback.format_exc().splitlines()[-4:]:
                print(f"        {line[:180]}")
            if not args.keep_going:
                return 1
            continue

        kind = GaudiKernelArtifactV1.from_bytes(compiled.asm["gabin"]).manifest["kind"]
        source = compiled.asm.get("tpc_c", "")
        compiled_ok, detail = compile_tpc_c(source, tpc_clang)
        ok = kind == expected_kind and compiled_ok
        failures += 0 if ok else 1
        print(
            f"{'OK  ' if ok else 'BAD '} {name}: kind={kind} "
            f"(want {expected_kind}) tpc-clang={detail} lines={len(source.splitlines())}"
        )

    print(f"\n{len(cases) - failures}/{len(cases)} kernels lowered and compiled")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
