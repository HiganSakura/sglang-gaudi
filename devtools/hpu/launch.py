"""Gaudi launcher for the supported DeepSeek-V4.1 serving contract.

The Habana runtime reads several environment variables before PyTorch (and
therefore the Gaudi bridge) is imported, so this launcher must set them and
then re-exec a *fresh* interpreter running ``sglang.launch_server``.

Usage::

    python -m sglang.srt.hardware_backend.hpu.launch -- \
        --model-path <deepseek-v4.1-flash> --tp-size 8 --device hpu

Use ``--print-capability-report`` to print a machine-readable report of what
the host can do without launching a server.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

from sglang.srt.hardware_backend.hpu.config import (
    GAUDI_V41_SUPPORTED_TP_SIZES,
    GAUDI_V41_TP_SIZE,
    build_capability_report,
    runtime_environment_defaults,
    runtime_environment_required,
)

# runtime_check.py sits beside this script, not inside the sglang package, so a
# package-relative import fails with ModuleNotFoundError. Load it from the
# script's own directory.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from runtime_check import check_gaudi_runtime  # noqa: E402


def resolve_gaudi_environment(base: dict[str, str] | None = None) -> dict[str, str]:
    """Return ``base`` (or ``os.environ``) with the Gaudi contract applied.

    Two tables, applied two ways, because they are two different things.

    :func:`runtime_environment_required` holds the values this deployment has
    been *measured* to require (`PT_HPU_LAZY_MODE`,
    `PT_HPU_ENABLE_LAZY_COLLECTIVES`).  Those are overridden, not defaulted: a
    wrong value does not degrade the server, it stops it - the lazy frontend is
    the only one there is, and the collectives flag is what lets a tensor
    parallel forward survive an all-reduce at all
    (``dsv4/STEP_LATENCY_NOTES.md`` 6.42).  An inherited value from a parent
    process silently breaking the launch is a failure this project has paid for
    repeatedly, so when an override actually changes something, it says so
    rather than doing it quietly.

    :func:`runtime_environment_defaults` holds the rest, which an operator may
    reasonably want to change, and those keep the ``setdefault`` contract.
    """
    env = dict(os.environ if base is None else base)
    for key, value in runtime_environment_required().items():
        inherited = env.get(key)
        if inherited is not None and inherited != value:
            print(
                f"warning: {key}={inherited} was inherited but this deployment "
                f"requires {value}; overriding it. It is not a tunable - see "
                f"hpu/config.py.",
                file=sys.stderr,
            )
        env[key] = value
    for key, value in runtime_environment_defaults().items():
        env.setdefault(key, value)
    return env


def _int_arg(server_args: list[str], names: tuple[str, ...], default: int) -> int:
    """The last value given for any of ``names`` (``--name N`` or ``--name=N``), else ``default``."""
    value = default
    for index, arg in enumerate(server_args):
        for name in names:
            if arg == name and index + 1 < len(server_args):
                value = int(server_args[index + 1])
            elif arg.startswith(name + "="):
                value = int(arg.split("=", 1)[1])
    return value


#: The DP-X layout (EXPERT_RESIDENCY_PLAN.md 1, 7): X independent replicas, one card each, each holding the whole
#: model's non-expert weights and a budgeted part of the expert set.  There is no card-to-card traffic, which is why
#: the layout is expressed as a replica count rather than a shard count, and why it cannot exceed the cards present.
from sglang.srt.hardware_backend.hpu.config import GAUDI_V41_MAX_DP_SIZE  # noqa: E402  (8, one a card)

_TP_NAMES = ("--tp-size", "--tensor-parallel-size")
_PP_NAMES = ("--pp-size", "--pipeline-parallel-size")
_DP_NAMES = ("--dp-size", "--data-parallel-size")


def dp_size_from_args(server_args: list[str]) -> int:
    """The ``--dp-size`` in ``server_args``, defaulting to SGLang's 1."""
    return _int_arg(server_args, _DP_NAMES, 1)


def validate_dp_size(server_args: list[str], *, cards: int = GAUDI_V41_MAX_DP_SIZE) -> int:
    """Reject a DP-X layout that cannot be served: X in 1..cards, and never with a tensor-parallel shard."""
    dp_size = dp_size_from_args(server_args)
    if dp_size < 1 or dp_size > cards:
        raise ValueError(f"DeepSeek-V4.1 Gaudi DP-X needs --dp-size in 1..{cards}, got {dp_size}")
    if dp_size > 1 and _int_arg(server_args, _TP_NAMES, 1) != 1:
        raise ValueError(
            f"the DP-X layout places one replica on each card and shards nothing; "
            f"--dp-size {dp_size} needs --tp-size 1, got {_int_arg(server_args, _TP_NAMES, 1)}"
        )
    return dp_size


def validate_gaudi_server_args(server_args: list[str]) -> int:
    """Accept only the DP-X layout, and return the replica count (which is the world size).

    The TP2 x PP2 contract this function used to enforce is archived rather than supported: its plan, its
    measurements and its launcher notes are SERVING_PERFORMANCE.md 505-519 and ``dsv4/ARCHIVE.md``.  DP-X replaces it
    - one replica per card, no collectives, experts budgeted per card and paged from host memory
    (EXPERT_RESIDENCY_PLAN.md 1-4) - so a tensor-parallel or pipeline shard is refused here rather than silently
    served with a layout nothing checks.
    """
    dp_size = validate_dp_size(server_args)
    tp_size = _int_arg(server_args, _TP_NAMES, 1)
    pp_size = _int_arg(server_args, _PP_NAMES, 1)
    if tp_size != 1:
        raise ValueError(
            f"the DP-X layout shards nothing: --tp-size {tp_size} was the archived TP2 x PP2 contract "
            "(SERVING_PERFORMANCE.md 505-519, dsv4/ARCHIVE.md). Use --tp-size 1 with --dp-size 1..8."
        )
    if pp_size != 1:
        raise ValueError(
            f"the DP-X layout has no pipeline stage: --pp-size {pp_size} was the archived split's. "
            "Use --pp-size 1 with --dp-size 1..8."
        )
    return dp_size


def capability_report_json(
    *,
    tp_size: int = GAUDI_V41_TP_SIZE,
    require_flashinfer_gaudi: bool = False,
) -> str:
    report = build_capability_report().as_dict()
    world_size = tp_size
    report["runtime_check"] = check_gaudi_runtime(
        world_size=world_size,
        require_flashinfer_gaudi=require_flashinfer_gaudi,
    ).as_dict()
    return json.dumps(report, indent=2, sort_keys=True)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--print-capability-report",
        action="store_true",
        help="Print the Gaudi capability report as JSON and exit.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate arguments and print the command instead of launching.",
    )
    parser.add_argument(
        "--require-flashinfer-gaudi",
        action="store_true",
        help="Fail the pre-flight check when flashinfer_gaudi is missing "
        "(required for DeepSeek-V4.1).",
    )
    parser.add_argument(
        "--skip-runtime-check",
        action="store_true",
        help="Skip the pre-flight bridge/module checks.",
    )
    parser.add_argument(
        "server_args",
        nargs=argparse.REMAINDER,
        help="Arguments after '--' are forwarded to sglang.launch_server.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.print_capability_report:
        print(
            capability_report_json(
                require_flashinfer_gaudi=args.require_flashinfer_gaudi
            )
        )
        return 0

    server_args = args.server_args
    if server_args[:1] == ["--"]:
        server_args = server_args[1:]
    if not server_args:
        parser.error("server arguments are required after '--'")

    world_size = validate_gaudi_server_args(server_args)

    if not args.skip_runtime_check:
        check = check_gaudi_runtime(
            world_size=world_size,
            require_flashinfer_gaudi=args.require_flashinfer_gaudi,
        )
        for warning in check.warnings:
            print(f"warning: {warning}", file=sys.stderr)
        if not check.ok:
            for error in check.errors:
                print(f"error: {error}", file=sys.stderr)
            return 2

    command = [sys.executable, "-m", "sglang.launch_server", *server_args]
    if args.dry_run:
        print(" ".join(command))
        return 0

    env = resolve_gaudi_environment()
    os.execvpe(command[0], command, env)
    return 0  # unreachable


if __name__ == "__main__":
    raise SystemExit(main())
