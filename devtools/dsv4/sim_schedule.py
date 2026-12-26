"""The served DeepSeek-V4.1 step, as TensorSim op records.

This module is the *same code* path, not a second model: the architecture comes
from the checkpoint's ``config.json`` and ``dsv4/geometry.py`` (passed in by the
CLI, so a checkpoint that changes shape changes the simulated graph), the op
schedule is the native operator inventory of ``dsv4/ops.py``, and the deployment
and the measured host costs come from ``sim.yaml``.

It is deliberately free of torch and of the ``sglang`` package, so the schedule
can be built and tested anywhere; ``test_gaudi_v41_simulate`` pins it against
the real ``geometry`` and ``ops`` modules.

Two ways in, one wire format:

* **Here** (``python -m ...dsv4.simulate``): build the op records offline and
  stream them to a ``tensorsim serve`` instance.
* **On silicon** (:mod:`hook`): mirror the real ``native.op`` calls to the same
  server while the model actually runs, so the graph is whatever the runtime
  issued rather than whatever we predicted.
"""

from __future__ import annotations

import json
import pathlib
from dataclasses import dataclass, field
from typing import Any

# The native MLA shapes the Gaudi kernels are specialized for. `geometry.py`
# owns them for the runtime; the CLI asserts these agree.
NATIVE_HEAD_DIM = 512
NATIVE_ROPE_HEAD_DIM = 64
NATIVE_HIDDEN_WIDTH = 5120


SIM_YAML = pathlib.Path(__file__).resolve().parent / "sim.yaml"

BYTES_PER_DTYPE = {"bf16": 2, "fp16": 2, "fp32": 4, "fp8": 1, "mxfp4": 0.5}


# ---------------------------------------------------------------------------
# the setup file
# ---------------------------------------------------------------------------


def load_yaml(path: pathlib.Path) -> dict:
    """Parse a YAML file.

    PyYAML is already a sglang dependency; the import is local so that importing
    this module (from a hook, or a CPU test) never pulls it in.
    """
    import yaml  # noqa: PLC0415  (deliberately lazy)

    with open(path, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


@dataclass(frozen=True)
class LaunchCosts:
    """What one host launch costs, measured on silicon.

    The measured facts are the *section totals* of an eager decode step. The
    per-op cost is those totals divided by the number of ops the emitter
    actually issues, so changing the schedule moves the total instead of being
    absorbed by a constant. A per-op cost may also be stated outright, in which
    case the total falls out of the schedule.
    """

    rest_ns: int | None
    attention_ns: int | None
    moe_ns: int | None
    rest_ms: float | None
    attention_ms: float | None
    moe_ms: float | None
    per_step_ns: int
    prefill_dispatch_ns_per_row: int

    def per_op(self, section: str, count: int) -> int | None:
        """Cost of one op of `section`, or `None` when nothing is stated."""
        explicit = {
            SECTION_REST: self.rest_ns,
            SECTION_ATTENTION: self.attention_ns,
            SECTION_MOE: self.moe_ns,
        }[section]
        if explicit is not None:
            return int(explicit)
        total_ms = {
            SECTION_REST: self.rest_ms,
            SECTION_ATTENTION: self.attention_ms,
            SECTION_MOE: self.moe_ms,
        }[section]
        if total_ms is None or count <= 0:
            return None
        return int(round(total_ms * 1.0e6 / count))

    def resolve(self, census: "OpCensus") -> dict[str, int]:
        """Per-op cost of every section, given what the schedule issues."""
        counts = {
            SECTION_REST: census.rest,
            SECTION_ATTENTION: census.attention,
            SECTION_MOE: census.moe,
        }
        resolved: dict[str, int] = {}
        for section, count in counts.items():
            cost = self.per_op(section, count)
            if cost is not None:
                resolved[section] = cost
        return resolved


@dataclass(frozen=True)
class SimSetup:
    """``sim.yaml``: the model, the deployment, the run, and the host costs."""

    model: dict
    geometry: dict
    deployment: dict
    run: dict
    launch: LaunchCosts
    regions_per_layer: float
    path: pathlib.Path

    @property
    def setup_id(self) -> str:
        return self.deployment["setup"]

    @property
    def parallel(self) -> dict:
        return self.deployment.get("parallel", {})


def load_setup(path: pathlib.Path | None = None) -> SimSetup:
    """Read ``sim.yaml``."""
    source = pathlib.Path(path) if path is not None else SIM_YAML
    document = load_yaml(source)
    launch = document["launch"]
    measured = launch.get("measured_section_ms", {})
    return SimSetup(
        model=document["model"],
        geometry=document.get("geometry", {}),
        deployment=document["deployment"],
        run=document.get("run", {}),
        launch=LaunchCosts(
            rest_ns=launch.get("rest_ns"),
            attention_ns=launch.get("attention_ns"),
            moe_ns=launch.get("moe_ns"),
            rest_ms=measured.get("rest"),
            attention_ms=measured.get("attention"),
            moe_ms=measured.get("moe"),
            per_step_ns=int(launch.get("per_step_ns", 0)),
            prefill_dispatch_ns_per_row=int(launch.get("prefill_dispatch_ns_per_row", 0)),
        ),
        regions_per_layer=float(document.get("regions_per_layer", 0.0)),
        path=source,
    )


# ---------------------------------------------------------------------------
# the model shape
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ModelGeometry:
    """Everything the op schedule needs, from the checkpoint or the fallback."""

    hidden: int
    layers: int
    heads: int
    q_lora: int
    kv_lora: int
    qk_rope: int
    experts: int
    top_k: int
    shared_experts: int
    moe_inter: int

    @property
    def head_dim(self) -> int:
        """The native MLA head width, owned by :mod:`geometry`."""
        return NATIVE_HEAD_DIM

    @property
    def qk_width(self) -> int:
        """Query/key head width after the up-projection: heads x head dim."""
        return self.heads * self.head_dim

    @classmethod
    def from_dict(cls, values: dict) -> "ModelGeometry":
        return cls(
            hidden=int(values["hidden_size"]),
            layers=int(values["num_hidden_layers"]),
            heads=int(values["num_attention_heads"]),
            q_lora=int(values["q_lora_rank"]),
            kv_lora=int(values["kv_lora_rank"]),
            qk_rope=int(values["qk_rope_head_dim"]),
            experts=int(values["n_routed_experts"]),
            top_k=int(values["num_experts_per_tok"]),
            shared_experts=int(values.get("n_shared_experts", 1)),
            moe_inter=int(values["moe_intermediate_size"]),
        )


def resolve_geometry(setup: SimSetup, hf_config: dict | None) -> ModelGeometry:
    """Checkpoint facts where available, the YAML fallback where not.

    The fixed shape literals still come from :mod:`geometry`, which is what the
    native kernels are specialized for.
    """
    values = dict(setup.geometry)
    if hf_config is not None:
        for key in (
            "hidden_size",
            "num_hidden_layers",
            "num_attention_heads",
            "q_lora_rank",
            "kv_lora_rank",
            "qk_rope_head_dim",
            "n_routed_experts",
            "num_experts_per_tok",
            "n_shared_experts",
            "moe_intermediate_size",
        ):
            if key in hf_config:
                values[key] = hf_config[key]
    values.setdefault("hidden_size", NATIVE_HIDDEN_WIDTH)
    values.setdefault("qk_rope_head_dim", NATIVE_ROPE_HEAD_DIM)
    if int(values["qk_rope_head_dim"]) != NATIVE_ROPE_HEAD_DIM:
        raise SystemExit(
            f"checkpoint rope head dim {values['qk_rope_head_dim']} does not match the "
            f"native kernels' {NATIVE_ROPE_HEAD_DIM}"
        )
    return ModelGeometry.from_dict(values)


def load_hf_config(path: pathlib.Path | None) -> dict | None:
    """Read a checkpoint ``config.json``, if one was given."""
    if path is None:
        return None
    with open(path, "r", encoding="utf-8") as handle:
        document = json.load(handle)
    # Multimodal checkpoints nest the text config.
    return document.get("text_config", document)


# ---------------------------------------------------------------------------
# the op schedule
# ---------------------------------------------------------------------------

# The native operator each record stands for, as `ops.py` names them. Kept as
# strings so emitting a graph does not import torch; `test_gaudi_v41_simulate`
# greps `ops.py` for every name here, so drift fails the suite.
OP_ATTENTION_NORM = "custom_deepseek_v41_attention_norm_bf16_gaudi2"
OP_Q_NORM_PROJECTION_ROPE = "custom_deepseek_v41_q_norm_projection_rope_gaudi2"
OP_KV_NORM_ROPE = "custom_deepseek_v41_kv_norm_rope_bf16_gaudi2"
OP_COMPRESSOR_PAIR = "custom_deepseek_v41_compressor_pair_bf16_gaudi2"
OP_MLA = "custom_deepseek_v41_mla_mme_gaudi2"
OP_O_PROJECTION = "custom_deepseek_v41_woa_fp8_roundtrip_wide_gaudi2"
OP_SWA_WRITE = "custom_deepseek_v41_swa_paged_decoded_write_bf16_gaudi2"
OP_FINAL_NORM = "custom_deepseek_v41_final_collapse_norm_bf16"
OP_TP_ALL_REDUCE = "hccl_all_reduce"

SECTION_REST = "rest"
SECTION_ATTENTION = "attention"
SECTION_MOE = "moe"


def _record(
    *,
    rank: int,
    section: str,
    costs: dict[str, int],
    op_class: str = "gemm",
    flops: float = 0.0,
    nbytes: int = 0,
    dtype: str = "bf16",
    label: str = "",
) -> dict:
    """One compute record; `fixed_ns` is the measured per-op host launch cost."""
    record: dict = {
        "op": "compute",
        "rank": rank,
        "op_class": op_class,
        "flops": flops,
        "bytes": nbytes,
        "dtype": dtype,
        "label": label,
    }
    cost = costs.get(section)
    if cost:
        record["fixed_ns"] = cost
    return record


def _collective_record(
    *,
    algo: str,
    ranks: list[int],
    nbytes: int,
    label: str,
    section: str,
    costs: dict[str, int],
) -> dict:
    """One collective record; the fabric ladder is the setup's business."""
    record: dict = {
        "op": "collective",
        "algo": algo,
        "ranks": ranks,
        "bytes": nbytes,
        "dtype": "bf16",
        "label": label,
    }
    cost = costs.get(section)
    if cost:
        record["fixed_ns"] = cost
    return record


@dataclass
class OpCensus:
    """How many ops of each section one rank's critical path runs.

    Not the number of records: every rank issues the same compute ops and the
    collectives are one record each, so the step's wall time is what one rank
    runs. The measured section totals in `sim.yaml` are wall time for the step,
    which is why the per-op cost divides by these counts and not by the record
    count.
    """

    counts: dict[str, int] = field(default_factory=dict)
    labels: dict[str, int] = field(default_factory=dict)

    def add(self, section: str, label: str = "") -> None:
        self.counts[section] = self.counts.get(section, 0) + 1
        if label:
            self.labels[label] = self.labels.get(label, 0) + 1

    def total(self) -> int:
        return sum(self.counts.values())

    def implied_section_ms(self, op_time_ns: dict) -> dict[str, float]:
        """What the card's per-operator times say each section should cost.

        This is the check that the card's measured per-op model and the
        measured section totals agree; a mismatch means one of them is stale.
        """
        totals = {SECTION_REST: 0.0, SECTION_ATTENTION: 0.0, SECTION_MOE: 0.0}
        for label, count in self.labels.items():
            ns = op_time_ns.get(label)
            if ns is None:
                continue
            section = SECTION_ATTENTION if "mla" in label else (
                SECTION_MOE if label.startswith(("moe_", "shared_")) else SECTION_REST
            )
            totals[section] += count * ns / 1.0e6
        return totals

    @property
    def rest(self) -> int:
        return self.counts.get(SECTION_REST, 0)

    @property
    def attention(self) -> int:
        return self.counts.get(SECTION_ATTENTION, 0)

    @property
    def moe(self) -> int:
        return self.counts.get(SECTION_MOE, 0)

    def as_dict(self) -> dict:
        return {
            "total": self.total(),
            "rest": self.rest,
            "attention": self.attention,
            "moe": self.moe,
        }


def build_step_records(
    geom: ModelGeometry,
    costs: dict[str, int],
    *,
    tp: int,
    rows: int,
    context_len: int,
    activation_dtype: str = "bf16",
    weight_dtype: str = "mxfp4",
    regions: float = 0.0,
) -> tuple[list[dict], OpCensus]:
    """The ops one decode step issues, as TensorSim wire records.

    The schedule mirrors ``PagedCSA2Attention.forward`` and
    ``DeepseekV4DecoderLayer.forward_hc_pre_from_prev``: attention block, then
    MoE block, once per layer. Each rank issues its own compute ops; the four
    collectives are issued once per layer over the whole tensor-parallel group,
    which is what the runtime does.
    """
    tp = max(int(tp), 1)
    rows = max(int(rows), 1)
    element = BYTES_PER_DTYPE[activation_dtype]
    census = OpCensus()
    records: list[dict] = []
    group = list(range(tp))
    shard = float(tp)

    hidden = geom.hidden
    head_dim = geom.head_dim
    qk_width = geom.qk_width
    v_width = qk_width

    q_down = 2.0 * rows * hidden * geom.q_lora
    q_up = 2.0 * rows * geom.q_lora * qk_width
    kv_down = 2.0 * rows * hidden * (geom.kv_lora + geom.qk_rope)
    kv_up = 2.0 * rows * geom.kv_lora * (geom.heads * head_dim + v_width)
    o_proj = 2.0 * rows * v_width * hidden
    attn = 4.0 * rows * context_len * geom.heads * head_dim
    router = 2.0 * rows * hidden * geom.experts
    per_expert = 3.0 * 2.0 * hidden * geom.moe_inter
    routed = geom.top_k * per_expert * rows
    shared = geom.shared_experts * per_expert * rows

    dispatch_bytes = int(geom.top_k * rows * hidden * element)
    activation_bytes = int(rows * hidden * element)

    # A captured step is one guarded region entry per Dynamo graph break per
    # layer. `regions` is the measured count for the step being modelled, and the
    # entries are emitted as their own records because that is what they are: a
    # host-side event on every rank, not a property of any one op.
    total_regions = max(int(round(regions * geom.layers)), 0) if regions else 0

    for layer in range(geom.layers):
        for rank in range(tp):

            def emit(
                section: str,
                *,
                op_class: str = "gemm",
                flops: float = 0.0,
                nbytes: int = activation_bytes,
                dtype: str = activation_dtype,
                label: str,
            ) -> None:
                record = _record(
                    rank=rank,
                    section=section,
                    costs=costs,
                    op_class=op_class,
                    flops=flops,
                    nbytes=nbytes,
                    dtype=dtype,
                    label=label,
                )
                records.append(record)
                if rank == 0:
                    # Every rank runs the same schedule, so one rank's ops are
                    # the critical path the measured totals describe.
                    census.add(section, label)

            # --- attention block ------------------------------------------
            emit(
                SECTION_REST,
                op_class="elementwise",
                flops=2.0 * rows * hidden,
                label=OP_ATTENTION_NORM,
            )
            emit(
                SECTION_REST,
                flops=(q_down + q_up) / shard,
                label=OP_Q_NORM_PROJECTION_ROPE,
            )
            emit(
                SECTION_REST,
                flops=(kv_down + kv_up) / shard,
                label=OP_KV_NORM_ROPE,
            )
            emit(
                SECTION_REST,
                flops=2.0 * rows * hidden * geom.kv_lora / shard,
                label=OP_COMPRESSOR_PAIR,
            )
            emit(
                SECTION_ATTENTION,
                op_class="attention",
                flops=attn / shard,
                nbytes=int(rows * (geom.kv_lora + geom.qk_rope) * element),
                label=OP_MLA,
            )
            emit(SECTION_REST, flops=o_proj / shard, label=OP_O_PROJECTION)
            emit(
                SECTION_REST,
                op_class="elementwise",
                flops=2.0 * rows * v_width,
                nbytes=int(rows * v_width * element),
                label=OP_SWA_WRITE,
            )

            # --- MoE block ------------------------------------------------
            emit(SECTION_MOE, flops=router / shard, label="moe_router")
            emit(
                SECTION_MOE,
                flops=routed / shard,
                dtype=weight_dtype,
                label="moe_experts",
            )
            emit(SECTION_MOE, flops=shared / shard, label="shared_expert")
            emit(
                SECTION_REST,
                op_class="elementwise",
                flops=2.0 * rows * hidden,
                label=OP_FINAL_NORM,
            )

        # --- the layer's collectives, once each ---------------------------
        for section, algo, nbytes, label in (
            (SECTION_REST, "hccl_all_reduce", activation_bytes, OP_TP_ALL_REDUCE),
            (SECTION_MOE, "all_to_all", dispatch_bytes, "moe_dispatch"),
            (SECTION_MOE, "all_to_all", dispatch_bytes, "moe_combine"),
            (SECTION_REST, "hccl_all_reduce", activation_bytes, OP_TP_ALL_REDUCE),
        ):
            collective = _collective_record(
                algo=algo,
                ranks=group,
                nbytes=nbytes,
                label=label,
                section=section,
                costs=costs,
            )
            records.append(collective)
            census.add(section, label)

    for index in range(total_regions):
        records.append(
            {
                "op": "region",
                "ranks": group,
                "label": f"captured_region_{index}",
            }
        )

    return records, census


def census_of(
    geom: ModelGeometry,
    *,
    tp: int,
    rows: int,
    context_len: int,
    activation_dtype: str = "bf16",
    weight_dtype: str = "mxfp4",
) -> OpCensus:
    """What a step issues, before any cost is known.

    The count does not depend on the costs, so this builds the graph once with
    no launch costs attached.
    """
    _records, census = build_step_records(
        geom,
        {},
        tp=tp,
        rows=rows,
        context_len=context_len,
        activation_dtype=activation_dtype,
        weight_dtype=weight_dtype,
    )
    return census


def priced_step_records(
    geom: ModelGeometry,
    launch: LaunchCosts,
    *,
    tp: int,
    rows: int,
    context_len: int,
    activation_dtype: str = "bf16",
    weight_dtype: str = "mxfp4",
    emit_launch: bool = False,
    regions: float = 0.0,
) -> tuple[list[dict], OpCensus, dict[str, int]]:
    """One decode step, with the launch costs resolved from its own census.

    With a measured section total in ``sim.yaml`` this is the honest order:
    count the ops the schedule issues, then divide the measured milliseconds by
    that count, so a schedule change moves the total instead of being absorbed.
    """
    census = census_of(
        geom,
        tp=tp,
        rows=rows,
        context_len=context_len,
        activation_dtype=activation_dtype,
        weight_dtype=weight_dtype,
    )
    costs = launch.resolve(census) if emit_launch else {}
    records, census = build_step_records(
        geom,
        costs,
        tp=tp,
        rows=rows,
        context_len=context_len,
        activation_dtype=activation_dtype,
        weight_dtype=weight_dtype,
        regions=regions,
    )
    return records, census, costs


def priced_extend_records(
    geom: ModelGeometry,
    launch: LaunchCosts,
    *,
    tp: int,
    rows: int,
    activation_dtype: str = "bf16",
    weight_dtype: str = "mxfp4",
    emit_launch: bool = False,
    regions: float = 0.0,
    eager: bool = True,
) -> tuple[list[dict], OpCensus, dict[str, int]]:
    """One prefill/extend pass, plus the row-proportional eager dispatch.

    The per-row term is what an *eager* extend pays for re-launching the loop
    once per prompt row. It is not a section-derived cost, so it does not
    depend on `emit_launch`; a captured extend does not pay it at all.
    """
    records, census, costs = priced_step_records(
        geom,
        launch,
        tp=tp,
        rows=rows,
        context_len=rows,
        activation_dtype=activation_dtype,
        weight_dtype=weight_dtype,
        emit_launch=emit_launch,
        regions=regions,
    )
    dispatch_ns = launch.prefill_dispatch_ns_per_row * max(int(rows), 1) if eager else 0
    if dispatch_ns:
        records.append(
            {"op": "host", "rank": 0, "nanos": dispatch_ns, "label": "extend_dispatch"}
        )
    return records, census, costs
