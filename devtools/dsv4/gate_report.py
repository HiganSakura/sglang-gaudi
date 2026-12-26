"""Client-side gate harness for the DeepSeek-V4.1 Gaudi serving phases.

Every remaining phase of the plan gates on the same externally visible numbers:
the served text and its inter-token latency, the per-card device memory, and -
when the scheduler runs with ``SGLANG_HPU_STEP_PROFILE=1`` - the per-phase split
it logs for every step.  This module measures those three from outside the
server, so "did the phase pass its gate?" is one command instead of a shell
transcript.

It imports only the standard library and never imports ``torch``: the Gaudi
device is exclusive, so the harness must stay safe to run on a host that only
speaks HTTP to a server someone else started.  Device state is read from
``hl-smi`` text, which is parsed rather than queried, so a dump captured while
the device was free can stand in for a live card (``--hl-smi-text``).

The two parsers - :func:`parse_step_profile_lines` and :func:`parse_hl_smi` -
are pure functions over already-captured text and are covered on CPU with no
server and no device by
``test/registered/unit/test_gaudi_v41_gate_report.py``.
"""

import os
import sys

# ``gate_report`` sits in ``dsv4/`` beside ``math.py``.  Executed as a script,
# Python puts that directory first on ``sys.path``, so the ``math`` that
# ``selectors`` (reached through ``socket`` and ``subprocess``) and other
# stdlib modules import resolves to the sibling ``dsv4/math.py``, whose
# ``import torch`` kills the harness on a host with no Gaudi runtime.  Drop the
# directory before the rest of the imports; for a normal package import there
# is no such entry and the filter is a no-op.
_THIS_DIR = os.path.realpath(os.path.dirname(__file__))
sys.path[:] = [entry for entry in sys.path if os.path.realpath(entry) != _THIS_DIR]

import argparse
import dataclasses
import json
import re
import statistics
import subprocess
import time
import urllib.request
from typing import Dict, List, Optional, Sequence

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8031
DEFAULT_MAX_NEW_TOKENS = 8
DEFAULT_SEED = 0
DEFAULT_MAX_CARD_MEM_FRAC = 0.80
DEFAULT_ITL_TARGET_MS = 20.0
DEFAULT_TIMEOUT_S = 3600.0
DEFAULT_HL_SMI_BIN = "hl-smi"

# The plan's latency ladder in ms/token: today's 1Cat baseline, the Phase 3
# gate, and the final target.  Reported in order, strictest last.
ITL_LADDER_MS = (2000.0, 50.0, 20.0)

# The three prompts from the deployment-coherence check: a bare prompt and the
# two conversational ones that the earlier degenerate prompts were replaced by.
DEFAULT_PROMPTS = ("2+2=", "The capital of France is", "Q: 2+2 =\nA:")

# ``hl-smi`` wraps its table cells in box-drawing characters and pads them, so
# every value is found by column index (from the header) and not by position.
_ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_AIP_PCT = re.compile(r"(\d+)\s*%")
_MEM_MIB = re.compile(r"(\d+)\s*MiB\s*/\s*(\d+)\s*MiB")
_LEADING_INT = re.compile(r"^\s*(\d+)\b")
_KEY_VALUE = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)=(\S+)")

# The ``STEP_PROFILE iter=...`` line emitted by ``managers/scheduler.py`` when
# ``SGLANG_HPU_STEP_PROFILE=1``.  ``detok``/``tokenizer`` lines from the same
# switch do not carry ``iter=`` and are filtered out by the marker below.
_STEP_PREFIX = "STEP_PROFILE "
_STEP_MARKER = "STEP_PROFILE iter="
_STEP_INT_FIELDS = (
    "iter",
    "bs",
    "recv_us",
    "sched_us",
    "dispatch_us",
    "drain_us",
    "result_us",
    "glue_us",
    "cpu_us",
    "wall_us",
)


@dataclasses.dataclass(frozen=True)
class StepSample:
    """One scheduler step, as parsed from a ``STEP_PROFILE iter=...`` line."""

    forward_iter: int
    mode: str
    batch_size: int
    recv_us: int
    sched_us: int
    dispatch_us: int
    drain_us: int
    result_us: int
    glue_us: int
    cpu_us: int
    wall_us: int
    rid: str


@dataclasses.dataclass(frozen=True)
class CardSample:
    """One ``hl-smi`` device row.

    ``used_mib``/``total_mib`` stay ``None`` for a card whose memory cell reads
    ``N/A`` instead of ``<used>MiB / <total>MiB``; ``aip_util_pct`` is ``None``
    when the AIP-Util column has no percentage on that row.
    """

    index: int
    used_mib: Optional[int]
    total_mib: Optional[int]
    aip_util_pct: Optional[int]


@dataclasses.dataclass(frozen=True)
class MedianRange:
    """A phase statistic in milliseconds: median plus observed range."""

    median: float
    low: float
    high: float


@dataclasses.dataclass(frozen=True)
class ModeSummary:
    """Per-phase millisecond statistics for one forward mode."""

    mode: str
    count: int
    dispatch: MedianRange
    drain: MedianRange
    cpu: MedianRange
    wall: MedianRange


@dataclasses.dataclass(frozen=True)
class GenerateResult:
    """One greedy ``/generate`` round trip."""

    prompt: str
    text: str
    completion_tokens: int
    prompt_tokens: int
    elapsed_s: float

    def tokens_per_second(self) -> float:
        return self.completion_tokens / self.elapsed_s

    def itl_ms(self) -> float:
        return self.elapsed_s * 1000.0 / self.completion_tokens


@dataclasses.dataclass(frozen=True)
class GateResult:
    """One pass/fail line of the closing summary."""

    name: str
    passed: bool
    detail: str
    skipped: bool = False


def _strip_ansi(text: str) -> str:
    return _ANSI.sub("", text)


def parse_step_profile_line(line: str) -> Optional[StepSample]:
    """Parse one ``STEP_PROFILE iter=...`` log line, or return ``None``.

    ``None`` means the line is not one of the scheduler's per-step lines or it
    was truncated before the trailing ``wall_us=`` (a partially flushed last
    line).  A line that carries the marker but omits any required field raises
    ``KeyError`` naming the field: the format changed and the gate must not
    silently drop samples.
    """
    if _STEP_MARKER not in line:
        return None
    body = line.split(_STEP_PREFIX, 1)[1]
    fields = dict(_KEY_VALUE.findall(body))
    if "wall_us" not in fields:
        return None
    values: Dict[str, int] = {}
    for name in _STEP_INT_FIELDS:
        values[name] = int(fields[name])
    return StepSample(
        forward_iter=values["iter"],
        mode=fields["mode"],
        batch_size=values["bs"],
        recv_us=values["recv_us"],
        sched_us=values["sched_us"],
        dispatch_us=values["dispatch_us"],
        drain_us=values["drain_us"],
        result_us=values["result_us"],
        glue_us=values["glue_us"],
        cpu_us=values["cpu_us"],
        wall_us=values["wall_us"],
        rid=fields["rid"],
    )


def parse_step_profile_lines(text: str) -> List[StepSample]:
    """Extract every complete ``STEP_PROFILE iter=...`` line from a log."""
    samples: List[StepSample] = []
    for line in _strip_ansi(text).splitlines():
        sample = parse_step_profile_line(line)
        if sample is not None:
            samples.append(sample)
    return samples


def _header_cell_index(lines: Sequence[str], name: str) -> int:
    """Return the ``|``-delimited cell index of a named ``hl-smi`` column."""
    for line in lines:
        for position, cell in enumerate(line.split("|")):
            if name in cell:
                return position
    raise ValueError(
        f"hl-smi output has no {name!r} column; the table format changed and "
        "the memory/AIP gate cannot be read"
    )


def parse_hl_smi(text: str) -> List[CardSample]:
    """Parse ``hl-smi`` device rows into :class:`CardSample` objects.

    A card spans two table rows: the AIP-Util (and device index) on the first,
    the ``<used>MiB / <total>MiB`` memory on the second.  Columns are located
    from the header cells so padded values cannot shift the extraction, and a
    single-row dump with both values is accepted too.
    """
    lines = _strip_ansi(text).splitlines()
    aip_column = _header_cell_index(lines, "AIP")
    mem_column = _header_cell_index(lines, "Memory-Usage")
    cards: List[CardSample] = []
    for line in lines:
        cells = line.split("|")
        if aip_column >= len(cells) or mem_column >= len(cells):
            continue
        aip_hit = _AIP_PCT.search(cells[aip_column])
        mem_hit = _MEM_MIB.search(cells[mem_column])
        if aip_hit is None and mem_hit is None:
            continue
        if aip_hit is not None:
            used_mib = int(mem_hit.group(1)) if mem_hit is not None else None
            total_mib = int(mem_hit.group(2)) if mem_hit is not None else None
            index = _leading_int(cells[0], len(cards))
            cards.append(CardSample(index, used_mib, total_mib, int(aip_hit.group(1))))
            continue
        if not cards:
            continue
        previous = cards[-1]
        cards[-1] = dataclasses.replace(
            previous, used_mib=int(mem_hit.group(1)), total_mib=int(mem_hit.group(2))
        )
    return cards


def _leading_int(cell: str, fallback: int) -> int:
    match = _LEADING_INT.match(cell)
    if match is None:
        return fallback
    return int(match.group(1))


def _median_range(values: Sequence[int]) -> MedianRange:
    return MedianRange(
        median=statistics.median(values) / 1000.0,
        low=min(values) / 1000.0,
        high=max(values) / 1000.0,
    )


def _mode_summary(mode: str, samples: Sequence[StepSample]) -> ModeSummary:
    return ModeSummary(
        mode=mode,
        count=len(samples),
        dispatch=_median_range([sample.dispatch_us for sample in samples]),
        drain=_median_range([sample.drain_us for sample in samples]),
        cpu=_median_range([sample.cpu_us for sample in samples]),
        wall=_median_range([sample.wall_us for sample in samples]),
    )


def summarize_by_mode(samples: Sequence[StepSample]) -> Dict[str, ModeSummary]:
    """Group samples into one :class:`ModeSummary` per forward mode."""
    grouped: Dict[str, List[StepSample]] = {}
    for sample in samples:
        if sample.mode not in grouped:
            grouped[sample.mode] = []
        grouped[sample.mode].append(sample)
    return {mode: _mode_summary(mode, group) for mode, group in grouped.items()}


def request_generate(
    host: str,
    port: int,
    prompt: str,
    max_new_tokens: int,
    seed: int,
    timeout_s: float,
) -> GenerateResult:
    """POST one greedy, non-streaming ``/generate`` request."""
    payload = {
        "text": prompt,
        "sampling_params": {
            "temperature": 0.0,
            "sampling_seed": seed,
            "max_new_tokens": max_new_tokens,
        },
        "stream": False,
    }
    request = urllib.request.Request(
        f"http://{host}:{port}/generate",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    started = time.perf_counter()
    with urllib.request.urlopen(request, timeout=timeout_s) as response:
        body = response.read().decode("utf-8")
    elapsed_s = time.perf_counter() - started
    answer = json.loads(body)
    meta_info = answer["meta_info"]
    return GenerateResult(
        prompt=prompt,
        text=answer["text"],
        completion_tokens=int(meta_info["completion_tokens"]),
        prompt_tokens=int(meta_info["prompt_tokens"]),
        elapsed_s=elapsed_s,
    )


def read_hl_smi(text_path: Optional[str], binary: str, timeout_s: float) -> str:
    """Return an ``hl-smi`` dump, from a saved file or from the binary."""
    if text_path is not None:
        with open(text_path, "r", encoding="utf-8") as handle:
            return handle.read()
    completed = subprocess.run(
        [binary],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=timeout_s,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            f"{binary} exited {completed.returncode}: {completed.stderr.strip()}"
        )
    return completed.stdout


def _card_fraction(card: CardSample) -> Optional[float]:
    if card.used_mib is None or card.total_mib is None:
        return None
    if card.total_mib == 0:
        return None
    return card.used_mib / card.total_mib


def _ladder_rung(itl_ms: float) -> Optional[float]:
    """The strictest ladder rung the measured ITL already satisfies.

    The rungs are the smallest (strictest) target at or above the measurement:
    49 ms/token is on the 50 ms rung, not the 2000 ms one.
    """
    for rung in sorted(ITL_LADDER_MS):
        if itl_ms <= rung:
            return rung
    return None


def _format_rung(rung: Optional[float]) -> str:
    if rung is None:
        return "below the 2000 ms entry (not yet on the ladder)"
    return f"{rung:.0f} ms ({1000.0 / rung:.1f} tok/s)"


def _print_prompt_results(results: Sequence[GenerateResult]) -> None:
    print("=== Prompts (greedy, temperature 0) ===")
    for position, result in enumerate(results, start=1):
        print(f"[{position}] prompt: {result.prompt!r}")
        print(f"    text: {result.text!r}")
        if result.completion_tokens == 0:
            print(f"    0 tok in {result.elapsed_s:.2f}s (stopped immediately)")
            continue
        print(
            f"    {result.completion_tokens} tok in {result.elapsed_s:.2f}s, "
            f"{result.tokens_per_second():.3f} tok/s, {result.itl_ms():.1f} ms/token"
        )


def _print_profile(samples: Sequence[StepSample]) -> None:
    print("=== STEP_PROFILE (scheduler phases, ms) ===")
    if not samples:
        print("    no 'STEP_PROFILE iter=...' lines found")
        return
    for mode, summary in summarize_by_mode(samples).items():
        print(f"    mode={mode} steps={summary.count}")
        phases = (
            ("dispatch", summary.dispatch),
            ("drain", summary.drain),
            ("cpu", summary.cpu),
            ("wall", summary.wall),
        )
        for name, stats in phases:
            print(
                f"        {name:<9} median {stats.median:>10.1f}  "
                f"range {stats.low:.1f}-{stats.high:.1f}"
            )


def _print_hardware(cards: Sequence[CardSample], max_frac: float) -> None:
    print("=== Hardware (hl-smi) ===")
    if not cards:
        print("    no device rows parsed")
        return
    worst_fraction = -1.0
    worst_index = -1
    for card in cards:
        fraction = _card_fraction(card)
        aip = "?" if card.aip_util_pct is None else f"{card.aip_util_pct}%"
        if fraction is None:
            print(f"    card {card.index}: memory N/A  AIP {aip}")
            continue
        print(
            f"    card {card.index}: {card.used_mib} / {card.total_mib} MiB "
            f"({fraction * 100.0:.1f}%)  AIP {aip}"
        )
        if fraction > worst_fraction:
            worst_fraction = fraction
            worst_index = card.index
    if worst_index >= 0:
        verdict = "PASS" if worst_fraction <= max_frac else "FAIL"
        print(
            f"    max card memory {worst_fraction * 100.0:.1f}% on card "
            f"{worst_index} vs limit {max_frac * 100.0:.1f}%: {verdict}"
        )


def _print_gates(gates: Sequence[GateResult]) -> bool:
    print("=== Gates ===")
    all_passed = True
    for gate in gates:
        label = "SKIP" if gate.skipped else ("PASS" if gate.passed else "FAIL")
        if not gate.passed and not gate.skipped:
            all_passed = False
        print(f"    {gate.name}: {label}  ({gate.detail})")
    return all_passed


def _memory_gate(cards: Sequence[CardSample], max_frac: float) -> GateResult:
    worst_fraction = -1.0
    worst_index = -1
    for card in cards:
        fraction = _card_fraction(card)
        if fraction is None:
            continue
        if fraction > worst_fraction:
            worst_fraction = fraction
            worst_index = card.index
    if worst_index < 0:
        return GateResult(
            name="per-card memory",
            passed=False,
            detail="no usable Memory-Usage row in the hl-smi dump",
        )
    return GateResult(
        name="per-card memory",
        passed=worst_fraction <= max_frac,
        detail=(
            f"max {worst_fraction * 100.0:.1f}% on card {worst_index} vs limit "
            f"{max_frac * 100.0:.1f}%"
        ),
    )


def _itl_gate(
    results: Sequence[GenerateResult], target_ms: float, request_error: Optional[str]
) -> GateResult:
    if request_error is not None:
        return GateResult(
            name="inter-token latency",
            passed=False,
            detail=f"a /generate request failed: {request_error}",
        )
    measured = [result.itl_ms() for result in results if result.completion_tokens > 0]
    if not measured:
        return GateResult(
            name="inter-token latency",
            passed=False,
            detail="no completion tokens returned, ITL undefined",
        )
    median_itl = statistics.median(measured)
    rung = _ladder_rung(median_itl)
    return GateResult(
        name="inter-token latency",
        passed=median_itl <= target_ms,
        detail=(
            f"median {median_itl:.1f} ms/token, ladder rung {_format_rung(rung)}, "
            f"target <= {target_ms:.1f} ms/token"
        ),
    )


def _parse_args(argv: Optional[Sequence[str]]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="gate_report",
        description=(
            "Measure the DeepSeek-V4.1 Gaudi serving gates over HTTP: greedy "
            "completion text and ITL, the scheduler's STEP_PROFILE phases when "
            "the log is given, and per-card memory/AIP from hl-smi."
        ),
    )
    parser.add_argument(
        "--host",
        default=DEFAULT_HOST,
        help=f"server host to send /generate to (default: {DEFAULT_HOST}).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=DEFAULT_PORT,
        help=f"server port to send /generate to (default: {DEFAULT_PORT}).",
    )
    parser.add_argument(
        "--prompt",
        action="append",
        metavar="TEXT",
        help=(
            "prompt to send; repeat for several (default: the three "
            "deployment-coherence prompts)."
        ),
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=DEFAULT_MAX_NEW_TOKENS,
        help=(
            "completion length per prompt, also the token count that sets ITL "
            f"(default: {DEFAULT_MAX_NEW_TOKENS})."
        ),
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=(
            "sampling seed; greedy temperature 0 is already deterministic, the "
            f"seed only pins ties (default: {DEFAULT_SEED})."
        ),
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=DEFAULT_TIMEOUT_S,
        help=f"per-request HTTP timeout in seconds (default: {DEFAULT_TIMEOUT_S:.0f}).",
    )
    parser.add_argument(
        "--max-card-mem-frac",
        type=float,
        default=DEFAULT_MAX_CARD_MEM_FRAC,
        help=(
            "gate: fail if any card's used/total device memory exceeds this "
            f"fraction (default: {DEFAULT_MAX_CARD_MEM_FRAC})."
        ),
    )
    parser.add_argument(
        "--itl-target-ms",
        type=float,
        default=DEFAULT_ITL_TARGET_MS,
        help=(
            "gate: fail if median client ITL exceeds this many ms/token "
            f"(default: {DEFAULT_ITL_TARGET_MS:.0f}, the last rung of the "
            "2000 -> 50 -> 20 ms ladder)."
        ),
    )
    parser.add_argument(
        "--log",
        metavar="PATH",
        default=None,
        help=(
            "server log to parse for SGLANG_HPU_STEP_PROFILE=1 STEP_PROFILE "
            "lines; omit to skip the phase split."
        ),
    )
    parser.add_argument(
        "--hl-smi-bin",
        default=DEFAULT_HL_SMI_BIN,
        help=f"binary used for per-card memory/AIP (default: {DEFAULT_HL_SMI_BIN}).",
    )
    parser.add_argument(
        "--hl-smi-text",
        metavar="PATH",
        default=None,
        help=(
            "parse a saved hl-smi dump instead of running the binary, for when "
            "the device is exclusive or not visible from here."
        ),
    )
    parser.add_argument(
        "--no-smi",
        action="store_true",
        help="skip the hl-smi section and its per-card memory gate.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _parse_args(argv)
    prompts = list(DEFAULT_PROMPTS) if args.prompt is None else list(args.prompt)

    print(f"server: http://{args.host}:{args.port}/generate")
    print(
        f"greedy: max_new_tokens={args.max_new_tokens}, seed={args.seed}, "
        f"stream=off, prompts={len(prompts)}"
    )

    results: List[GenerateResult] = []
    request_error: Optional[str] = None
    for prompt in prompts:
        try:
            result = request_generate(
                args.host,
                args.port,
                prompt,
                args.max_new_tokens,
                args.seed,
                args.timeout,
            )
        except OSError as error:
            request_error = f"{prompt!r}: {error}"
            print(f"[error] /generate failed for {prompt!r}: {error}", file=sys.stderr)
            break
        results.append(result)
    if results:
        _print_prompt_results(results)

    samples: List[StepSample] = []
    if args.log is not None:
        with open(args.log, "r", encoding="utf-8") as handle:
            samples = parse_step_profile_lines(handle.read())
        print(f"log: {args.log}")
        _print_profile(samples)
    else:
        print("log: (none given, STEP_PROFILE section skipped)")

    gates: List[GateResult] = []
    if args.no_smi:
        gates.append(
            GateResult(
                name="per-card memory",
                passed=False,
                skipped=True,
                detail="--no-smi",
            )
        )
    else:
        dump = read_hl_smi(args.hl_smi_text, args.hl_smi_bin, args.timeout)
        cards = parse_hl_smi(dump)
        _print_hardware(cards, args.max_card_mem_frac)
        gates.append(_memory_gate(cards, args.max_card_mem_frac))

    gates.append(_itl_gate(results, args.itl_target_ms, request_error))
    passed = _print_gates(gates)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
