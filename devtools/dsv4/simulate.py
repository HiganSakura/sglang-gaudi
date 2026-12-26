"""Price the served DeepSeek-V4.1 step with TensorSim, with no Gaudi card present.

This is the command line over :mod:`sim_schedule`: it supplies the native shapes
from :mod:`geometry` and the checkpoint, streams the resulting op records to a
running ``tensorsim serve``, and prints tokens/second.

    tensorsim serve --addr 127.0.0.1:8765 --setup dsv41-8x-gaudi2 &
    python -m sglang.srt.hardware_backend.hpu.dsv4.simulate --context-len 8192
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import pathlib
import sys

# ---------------------------------------------------------------------------
# the siblings, reached by path
#
# **These modules are deliberately free of torch and of the `sglang` package**
# -- `sim_schedule`'s docstring says so, and it is what makes the schedule
# buildable anywhere. `from sglang.srt... import ...` runs `sglang/__init__.py`,
# which imports a whole serving runtime (`orjson`, transformers patches, ...)
# that the schedule does not need.
#
# So the package route is tried **first**, and a real deployment behaves exactly
# as before; if the package is not importable, the four modules are loaded from
# disk. `geometry` and `ops` live in the runtime tree, `sim_schedule` and
# `sim_client` beside this file.
# ---------------------------------------------------------------------------

_HERE = pathlib.Path(__file__).resolve().parent
_RUNTIME = (
    _HERE.parents[1]
    / "python"
    / "sglang"
    / "srt"
    / "hardware_backend"
    / "hpu"
    / "dsv4"
)


def _load_from_path(name: str, path: pathlib.Path):
    """Load one module from an explicit file, without the package around it."""
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:  # pragma: no cover - unreadable file
        raise ImportError(f"cannot load {name} from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


try:
    from sglang.srt.hardware_backend.hpu.dsv4 import geometry, sim_schedule
    from sglang.srt.hardware_backend.hpu.dsv4.sim_client import DEFAULT_URL, SimClient
except ModuleNotFoundError:  # pragma: no cover - depends on the environment
    # **Loaded one file at a time, and deliberately not by putting `_RUNTIME` on
    # `sys.path`.** That directory holds `math.py`, `state.py` and `layout.py`,
    # which shadow the standard library's `math` -- and `math` is imported by
    # `random`, by `tempfile`, and so by `urllib`. Loading by explicit path does
    # not add the directory, so the shadowing cannot happen.
    geometry = _load_from_path("_dsv4_geometry", _RUNTIME / "geometry.py")
    sim_schedule = _load_from_path("_dsv4_sim_schedule", _HERE / "sim_schedule.py")
    _client = _load_from_path("_dsv4_sim_client", _HERE / "sim_client.py")
    DEFAULT_URL = _client.DEFAULT_URL
    SimClient = _client.SimClient

# `sim.yaml` is data, and it lives with the runtime modules rather than with this
# entry point; the beside-me path is kept for the layout the docstring describes.
SIM_YAML = _HERE / "sim.yaml"
if not SIM_YAML.exists():
    SIM_YAML = _RUNTIME / "sim.yaml"

# The schedule hard-codes the native MLA shapes so it can be built without
# torch; the runtime's geometry module owns them, so they must agree.
if geometry.HEAD_DIM != sim_schedule.NATIVE_HEAD_DIM:  # pragma: no cover - import guard
    raise RuntimeError(
        f"geometry.HEAD_DIM is {geometry.HEAD_DIM}, but sim_schedule assumes "
        f"{sim_schedule.NATIVE_HEAD_DIM}"
    )
if geometry.ROPE_HEAD_DIM != sim_schedule.NATIVE_ROPE_HEAD_DIM:  # pragma: no cover
    raise RuntimeError(
        f"geometry.ROPE_HEAD_DIM is {geometry.ROPE_HEAD_DIM}, but sim_schedule assumes "
        f"{sim_schedule.NATIVE_ROPE_HEAD_DIM}"
    )

# ---------------------------------------------------------------------------
# the command line
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m sglang.srt.hardware_backend.hpu.dsv4.simulate",
        description=(
            "Price the served DeepSeek-V4.1 step with TensorSim and print "
            "tokens/second, with no Gaudi card present."
        ),
    )
    parser.add_argument("--url", default=DEFAULT_URL, help="a running `tensorsim serve`")
    parser.add_argument("--setup-file", default=str(SIM_YAML), help="the model setup YAML")
    parser.add_argument("--setup", default=None, help="override the TensorSim catalog setup id")
    parser.add_argument("--hf-config", default=None, help="checkpoint config.json")
    parser.add_argument("--batch", type=int, default=None, help="concurrent sequences")
    parser.add_argument("--context-len", type=int, default=None, help="cached context per sequence")
    parser.add_argument("--prompt-tokens", type=int, default=None, help="rows in the extend pass")
    parser.add_argument(
        "--emit-launch-costs",
        action="store_true",
        help=(
            "compute a per-op cost from the measured section totals instead of "
            "letting the card's measured per-operator times price the graph"
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="build the op records and print the census without contacting the server",
    )
    parser.add_argument("--json", action="store_true", help="machine readable output")
    return parser


def _execution_mode(client: SimClient | None, setup_id: str) -> str:
    """`eager` or `graph`, as the TensorSim setup resolves it."""
    if client is None:
        return "eager"
    try:
        described = client.describe_setup(setup_id)
    except Exception:  # noqa: BLE001 - fall back to the eager contract
        return "eager"
    return described.get("resolved", {}).get("execution", "eager")


def run(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    setup = sim_schedule.load_setup(pathlib.Path(args.setup_file))
    geometry_facts = sim_schedule.resolve_geometry(
        setup, sim_schedule.load_hf_config(pathlib.Path(args.hf_config) if args.hf_config else None)
    )
    setup_id = args.setup or setup.setup_id
    tp = int(setup.parallel.get("tp", 1))
    batch = args.batch if args.batch is not None else int(setup.run.get("batch", 1))
    context_len = (
        args.context_len if args.context_len is not None else int(setup.run.get("context_len", 0))
    )
    prompt_tokens = (
        args.prompt_tokens
        if args.prompt_tokens is not None
        else int(setup.run.get("prefill_tokens", 0))
    )

    client = None if args.dry_run else SimClient(args.url)
    execution = _execution_mode(client, setup_id)
    # The card's measured per-operator times are the time model; the section
    # totals in sim.yaml are the check on it. Only ask the emitter to invent
    # per-op costs when told to, and only a captured step has regions.
    emit_launch = bool(args.emit_launch_costs)
    # Only a captured step has regions, and how many is a measurement.
    regions = float(setup.regions_per_layer) if execution == "graph" else 0.0

    activation_dtype = str(setup.model.get("activation_dtype", "bf16"))
    weight_dtype = str(setup.model.get("weight_dtype", "mxfp4"))

    decode_records, decode_census, decode_costs = sim_schedule.priced_step_records(
        geometry_facts,
        setup.launch,
        tp=tp,
        rows=batch,
        context_len=context_len,
        activation_dtype=activation_dtype,
        weight_dtype=weight_dtype,
        emit_launch=emit_launch,
        regions=regions,
    )
    prefill_records: list[dict] = []
    prefill_census = sim_schedule.OpCensus()
    prefill_costs: dict[str, int] = {}
    if prompt_tokens:
        prefill_records, prefill_census, prefill_costs = sim_schedule.priced_extend_records(
            geometry_facts,
            setup.launch,
            tp=tp,
            rows=batch * prompt_tokens,
            activation_dtype=activation_dtype,
            weight_dtype=weight_dtype,
            emit_launch=emit_launch,
            regions=regions,
            eager=execution == "eager",
        )

    # Check the card's per-operator model against the measured section totals.
    section_check = None
    card_note = None
    if client is not None and not emit_launch:
        # The card is named by the setup, not by sim.yaml, so ask the server.
        try:
            card_id = client.describe_setup(setup_id)["resolved"]["card"]
            card = client.describe_card(card_id)
            op_times = card.get("launch", {}).get("op_time_ns", {})
        except Exception as error:  # noqa: BLE001 - the check is advisory
            card_note = f"could not read the card's op times: {error}"
            op_times = {}
        if op_times:
            implied = decode_census.implied_section_ms(op_times)
            measured = {
                "rest": setup.launch.rest_ms,
                "attention": setup.launch.attention_ms,
                "moe": setup.launch.moe_ms,
            }
            section_check = {
                section: {
                    "implied_ms": round(implied.get(section, 0.0), 1),
                    "measured_ms": measured.get(section),
                }
                for section in ("rest", "attention", "moe")
                if measured.get(section) is not None
            }
        elif card_note is None:
            card_note = (
                "the card declares no op_time_ns, so the graph is priced by its "
                "op-class fallbacks rather than by measured per-operator times"
            )

    report: dict = {
        "model": setup.model["id"],
        "setup": setup_id,
        "execution": execution,
        "tp": tp,
        "batch": batch,
        "context_len": context_len,
        "prompt_tokens": prompt_tokens,
        "op_census": decode_census.as_dict(),
        "extend_op_census": prefill_census.as_dict(),
        "per_op_ns": decode_costs,
        "section_check": section_check,
        "card_note": card_note,
        "regions": regions,
        "notes": (
            [
                "graph execution is priced per captured region: the card derives a "
                "per-region cost from its measured dispatch (6.11: 267 949 us) over its "
                "measured region count (6.34: 998 entries), and this graph emits one "
                "entry per guarded region, so it scales with the layer count. The eager "
                "contract is the one with a per-operator model."
            ]
            if execution == "graph"
            else []
        ),
        "setup_file": str(setup.path),
    }

    if args.dry_run:
        report["decode_ops"] = len(decode_records)
        if prefill_records:
            report["extend_ops"] = len(prefill_records)
        print(json.dumps(report, indent=2) if args.json else _format_dry(report))
        return 0

    assert client is not None
    try:
        client.open(setup=setup_id, name=f"{setup.model['id']}-{setup_id}")
        client.ops(decode_records)
        step = client.step()
        report["decode"] = {
            "step_seconds": step["step_with_host_glue_seconds"],
            "forward_seconds": step["step_seconds"],
            "tokens_per_second": step["decode_tokens_per_second"],
            "itl_seconds": step["step_with_host_glue_seconds"],
            "tokens_per_second_per_gpu": step["decode_tokens_per_second"] / max(tp, 1),
        }
        if prefill_records:
            client.reset()
            client.ops(prefill_records)
            extend = client.step()
            rows = batch * prompt_tokens
            report["extend"] = {
                "step_seconds": extend["step_with_host_glue_seconds"],
                "forward_seconds": extend["step_seconds"],
                "ttft_seconds": extend["step_with_host_glue_seconds"],
                "prompt_tokens_per_second": rows / extend["step_with_host_glue_seconds"],
            }
    finally:
        client.close()

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(_format_report(report))
    return 0


def _format_dry(report: dict) -> str:
    census = report["op_census"]
    lines = [
        f"{report['model']} on setup `{report['setup']}` ({report['execution']} mode)",
        f"decode ops: {census['total']} "
        f"({census['rest']} rest, {census['attention']} attention, {census['moe']} moe)",
    ]
    extend_census = report.get("extend_op_census") or {}
    if extend_census.get("total"):
        lines.append(f"extend ops: {extend_census['total']}")
    check = report.get("section_check")
    if check:
        lines.append("card op times vs measured sections:")
        for section, row in check.items():
            lines.append(
                f"  {section:<10} implied {row['implied_ms']:>7.1f} ms"
                f"  measured {row['measured_ms']:>7.1f} ms"
            )
    if report.get("card_note"):
        lines.append(f"note: {report['card_note']}")
    for note in report.get("notes", ()):
        lines.append(f"note: {note}")
    if report.get("per_op_ns"):
        charged = ", ".join(
            f"{section} {value / 1e3:.1f} us/op"
            for section, value in sorted(report["per_op_ns"].items())
        )
        lines.append(f"launch charged: {charged}")
    lines.append("dry run: nothing was sent to the simulator")
    return "\n".join(lines)


def _format_report(report: dict) -> str:
    lines = [
        f"{report['model']} on `{report['setup']}` "
        f"({report['execution']} mode, TP{report['tp']})",
        f"op census: {report['op_census']['total']} ops per decode step "
        f"({report['op_census']['rest']} rest, {report['op_census']['attention']} attention, "
        f"{report['op_census']['moe']} moe)",
    ]
    decode = report.get("decode")
    if decode:
        lines.append(
            f"decode : {decode['step_seconds'] * 1e3:.1f} ms/token "
            f"| {decode['tokens_per_second']:.2f} tok/s "
            f"({decode['tokens_per_second_per_gpu']:.3f} tok/s/GPU)"
        )
    extend = report.get("extend")
    if extend:
        lines.append(
            f"extend : {extend['ttft_seconds'] * 1e3:.1f} ms TTFT "
            f"| {extend['prompt_tokens_per_second']:.1f} prompt tok/s"
        )
    check = report.get("section_check")
    if check:
        lines.append("card op times vs the measured sections in sim.yaml:")
        for section, row in check.items():
            lines.append(
                f"  {section:<10} implied {row['implied_ms']:>7.1f} ms"
                f"   measured {row['measured_ms']:>7.1f} ms"
            )
    if report.get("card_note"):
        lines.append(f"note: {report['card_note']}")
    for note in report.get("notes", ()):
        lines.append(f"note: {note}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    try:
        return run(argv)
    except KeyboardInterrupt:  # pragma: no cover - interactive only
        return 130


if __name__ == "__main__":
    sys.exit(main())
