"""The fused operators the decode path selects, and the DP-X layout's flags, without a model or a step.

``moe._select_prepared_op_name`` is the one place the fused decode operator is chosen, and it is pure so the choice
can be checked without a device.  These assertions are the contract the step depends on: a decode step's rows take
the C1 operator in one call, a wider tile takes the token-major one, and the names are the operators the record
cites rather than anything invented here.
"""

import pathlib
import sys

import torch

sys.path.insert(0, str(pathlib.Path.home() / "Dev/sglang-gaudi/python"))
sys.path.insert(0, str(pathlib.Path.home() / "Dev/sglang-gaudi"))

from sglang.srt.hardware_backend.hpu import moe
from sglang.srt.hardware_backend.hpu.dsv4 import router
from sglang.srt.hardware_backend.hpu.dsv4.ops import mla_rows_op_name

# --- the operator names are the ones the record cites -------------------------------------------------
assert (
    moe._PREPARED_OP_N256_FP8_C1
    == "custom_deepseek_v41_expert_n256_moe_direct_finalize_prefetch_w2_fp8_gaudi2"
), moe._PREPARED_OP_N256_FP8_C1
assert moe._PREPARED_OP_N256_FP8.endswith("_n256_moe_fp8_gaudi2"), moe._PREPARED_OP_N256_FP8
assert mla_rows_op_name(2) == "custom_deepseek_v41_mla_mme_rows2_gaudi2"
for rows in (2, 3, 4, 5, 6):
    assert mla_rows_op_name(rows).endswith(f"rows{rows}_gaudi2"), mla_rows_op_name(rows)
for bad in (1, 7):
    try:
        mla_rows_op_name(bad)
    except ValueError:
        pass
    else:
        raise AssertionError(f"the MLA-rows family accepted {bad} rows")
print("the C1, N256 and MLA-rows (2..6) fused operator names are the ones the record cites")

# --- every tile the C1 operator accepts takes it (the native router's rows among them); a wider one the token-major --
moe._EXPERTS_N256 = True  # the layout flag alone: set_experts_n256 also binds the native ops
rows = moe._c1_rows()
assert rows == max(moe._C1_MAX_ROWS, router.max_rows()), f"the C1 row limit is the operator's ({rows})"
assert rows >= router.max_rows(), f"the native router's rows ({router.max_rows()}) must reach the C1 operator"
assert moe._select_prepared_op_name(1) == moe._PREPARED_OP_N256_FP8_C1
assert moe._select_prepared_op_name(rows) == moe._PREPARED_OP_N256_FP8_C1
assert moe._select_prepared_op_name(rows + 1) == moe._PREPARED_OP_N256_FP8
print(f"tiles of up to {rows} row(s) take the C1 operator; {rows + 1} takes the token-major N256 operator")

# --- without n256 planes the default operator is the prepared BF16 one ---------------------------------
moe._EXPERTS_N256 = False
assert moe._select_prepared_op_name(1) == moe._PREPARED_OP, moe._select_prepared_op_name(1)
assert moe._select_prepared_op_name(64) == moe._PREPARED_OP
print("without n256 planes every tile keeps the prepared BF16 operator")

# --- the DP-X layout's flags exist and default to the served contract ---------------------------------
from sglang.srt.environ import envs  # noqa: E402

assert envs.SGLANG_HPU_DSV41_EXPERT_RESIDENT_GB.get() == 64.0  # the cache is on by default on DP-X
assert envs.SGLANG_HPU_DSV41_EXPERT_POLICY.get() == "lru"
assert envs.SGLANG_HPU_DSV41_DP_SIZE.get() == 1
print("the DP-X flags ship the cache on; the TP2 x PP2 path reads none of them")

# --- the launch guard: DP-X is 1..8 replicas and never mixed with a shard ---------------------------
from devtools.hpu.launch import (  # noqa: E402
    GAUDI_V41_MAX_DP_SIZE,
    dp_size_from_args,
    validate_dp_size,
    validate_gaudi_server_args,
)

assert GAUDI_V41_MAX_DP_SIZE == 8
assert dp_size_from_args(["--dp-size", "4", "--tp-size", "1"]) == 4
assert dp_size_from_args(["--data-parallel-size=8"]) == 8
assert dp_size_from_args([]) == 1
assert validate_dp_size(["--dp-size", "8", "--tp-size", "1"]) == 8
for bad in (["--dp-size", "0"], ["--dp-size", "9"]):
    try:
        validate_dp_size(bad + ["--tp-size", "1"])
    except ValueError:
        pass
    else:
        raise AssertionError(f"an out-of-range DP size was accepted: {bad}")
try:
    validate_dp_size(["--dp-size", "8", "--tp-size", "8"])
except ValueError as exc:
    assert "tp-size 1" in str(exc), exc
else:
    raise AssertionError("DP-X was accepted together with a tensor-parallel shard")
# --- the launcher accepts DP-X only: a tensor-parallel or pipeline shard is refused, naming the archive --------
assert validate_gaudi_server_args(["--dp-size", "8", "--tp-size", "1"]) == 8
assert validate_gaudi_server_args(["--tp-size", "1"]) == 1
for bad, needle in (
    (["--tp-size", "8"], "tp-size 8"),
    (["--tp-size", "4"], "tp-size 4"),
    (["--pp-size", "2"], "pp-size 2"),
):
    try:
        validate_gaudi_server_args(bad)
    except ValueError as exc:
        assert needle in str(exc), (bad, exc)
    else:
        raise AssertionError(f"the launcher accepted a non-DP-X layout: {bad}")
print("DP-X accepts 1..8 replicas with tp 1 and refuses anything else")
