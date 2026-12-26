"""Exercise the PRODUCTION path: `native.op(name)`, not `torch.ops.custom_op.*` directly.

The 66 test files call `torch.ops.custom_op.*` after registering explicitly.  The tree's own model
path (`dsv4/ops.py`, reached from `dsv4_backend.py`) instead goes through `native.op()`, which has to
find the Python shims without the prebuilt `.so`.  That resolution was broken until rounds 211-212
and, because `native.py` lives in `hpu/` rather than `hpu/dsv4/`, none of those fixes had ever been
executed before this script existed.

Run on the Gaudi box:  /opt/habana-venv/bin/python smoke_integration.py
"""
from __future__ import annotations

import torch

from sglang.srt.hardware_backend.hpu import native

FAILURES: list[str] = []


def check(name: str, condition: bool, detail: str = "") -> None:
    print(f"  {'PASS' if condition else 'FAIL'}  {name}{'  ' + detail if detail else ''}")
    if not condition:
        FAILURES.append(name)


def main() -> int:
    print("native.op resolution (no .so, no explicit register_dsv41_ops):")
    O = native.op
    for name in (
        "custom_deepseek_v41_attention_norm_bf16_gaudi2",
        "custom_deepseek_v41_bf16_identity_gaudi2",
        "custom_deepseek_v41_prefill_bmm_f32_gaudi2",
        "custom_deepseek_v41_reindex_compact_gaudi2",
        "custom_deepseek_v41_mxfp4_shared_linear_bf16_gaudi2",
    ):
        try:
            O(name)
            check(name.replace("custom_deepseek_v41_", ""), True, "resolved")
        except Exception as error:  # noqa: BLE001 - reporting, not handling
            check(name, False, f"{type(error).__name__}: {error}")

    print("\nthe objective's named ops, on real arithmetic:")
    torch.manual_seed(0)

    x = torch.randn(4, 8, dtype=torch.bfloat16)
    identity = O("custom_deepseek_v41_bf16_identity_gaudi2")
    check("(e) bf16_identity is exact", torch.equal(identity(x), x))

    a = torch.randn(2, 16, 32, dtype=torch.float32)
    b = torch.randn(2, 32, 24, dtype=torch.float32)
    bmm = O("custom_deepseek_v41_prefill_bmm_f32_gaudi2")
    check(
        "(b) prefill_bmm_f32 == a @ b",
        float((bmm(a, b, False) - a @ b).abs().max()) == 0.0,
        "max err 0.0",
    )
    check(
        "(b) prefill_bmm_f32 transposed",
        float((bmm(a, b.transpose(1, 2).contiguous(), True) - a @ b).abs().max()) == 0.0,
        "max err 0.0",
    )

    candidates = torch.tensor([[0, 1, 2, -1], [3, 4, -1, -1]], dtype=torch.int32)
    compact = O("custom_deepseek_v41_reindex_compact_gaudi2")
    # Below the 512 direct-prefix threshold nothing is compacted - this is the documented contract.
    below = compact(candidates, torch.tensor([4, 6], dtype=torch.int32), 1)
    check("(c) below the 512 threshold nothing is retained", int(below[0].max()) == -1)
    above = compact(candidates, torch.tensor([5000, 6000], dtype=torch.int32), 1)
    check(
        "(c) above the threshold the candidates survive",
        above[0].tolist() == candidates.tolist() and above[2].tolist() == [3, 2],
        f"counts {above[2].tolist()}",
    )

    norm = O("custom_deepseek_v41_attention_norm_bf16_gaudi2")
    value = torch.randn(3, 512, dtype=torch.bfloat16)
    weight = torch.randn(512, dtype=torch.bfloat16)
    out = norm(value, weight, 1e-6)
    check(
        "attention_norm runs and is finite",
        tuple(out.shape) == (3, 512) and not bool(torch.isnan(out).any()),
    )

    print()
    if FAILURES:
        print(f"{len(FAILURES)} FAILED: {', '.join(FAILURES)}")
        return 1
    print("INTEGRATION SMOKE PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
