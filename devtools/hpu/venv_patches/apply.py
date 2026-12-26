#!/usr/bin/env python3
"""Reapply the site-packages patches a Gaudi host needs to load this model.

Three edits to installed packages were needed before DeepSeek-V4.1 Flash would
load at all on gaudi-host. They are not in this repository's code and they do
not survive a reprovision, so they are recorded here as something a new image
can replay. Run it with the venv's own interpreter:

    /opt/habana-venv/bin/python devtools/hpu/venv_patches/apply.py

Pass ``--check`` to report status without writing anything, and ``--venv`` to
point at a venv other than the running interpreter's. Every step is idempotent:
running it twice is the same as running it once, and it says so.

    --check              report only; exit 1 if anything is unpatched
    --venv PATH          venv to patch (default: sys.prefix)
    --restore-torchaudio undo the package move, for bisecting a load failure

Each patch is applied by transformation rather than by ``patch(1)`` against a
recorded diff. The diffs are kept beside this file for the record, but a
provision will not necessarily have the same torchvision or flashinfer build,
and a context-sensitive diff fails closed on a version bump while the
transformation still describes the intent.
"""

from __future__ import annotations

import argparse
import shutil
import sys
import sysconfig
from dataclasses import dataclass
from pathlib import Path

# --------------------------------------------------------------------------
# torchvision: skip fake registrations for operators this build does not have.
#
# torchvision 0.28.0+cu130 shipped a Python half that registers fake impls for
# `torchvision::nms` and `torchvision::qnms` while its own `_C` extension on
# this host does not define them, so importing torchvision raises
#
#     RuntimeError: operator torchvision::nms does not exist
#
# and takes down everything that imports it -- including transformers'
# AutoImageProcessor, which is on the model-load path. There is nothing to
# register for an operator that does not exist, so the decorator becomes
# tolerant and the two registrations stay.
# --------------------------------------------------------------------------

_TORCHVISION_HELPER = '''def _register_fake_if_present(qualname):
    """Register a fake impl only when the op exists in this build.

    The C++ extension and the Python half of a torchvision wheel can disagree:
    the build here registers fakes for operators its own _C never defines, which
    raises RuntimeError at import time and takes the whole package -- and
    anything importing it, transformers' AutoImageProcessor included -- down with
    it. There is nothing to register for an op that does not exist, so skip it
    and stay importable.
    """

    def decorator(fn):
        try:
            return torch.library.register_fake(qualname)(fn)
        except RuntimeError:
            return fn

    return decorator


'''

_TORCHVISION_OLD = "@torch.library.register_fake("
_TORCHVISION_NEW = "@_register_fake_if_present("
_TORCHVISION_MARKER = "_register_fake_if_present"

# --------------------------------------------------------------------------
# flashinfer: fail as ImportError, not AssertionError, without CUDA.
#
# flashinfer 0.6.18 is a CUDA-only package that SGLang imports behind a
# `try/except ImportError`. On a Gaudi host `torch.cuda.is_available()` is
# False, so the import got past that guard and died later inside a device query
# with `AssertionError: Torch not compiled with CUDA enabled` -- an exception
# the callers do not catch. Raising ImportError up front is both the truth and
# the contract the callers already implement.
# --------------------------------------------------------------------------

_FLASHINFER_BLOCK = '''import torch as _torch

if not _torch.cuda.is_available():
    # A CUDA-less torch means every flashinfer symbol is unusable. Signal that
    # as ImportError, which is what callers guarding this import expect, rather
    # than letting a later device query raise AssertionError and abort them.
    raise ImportError(
        "flashinfer requires CUDA, which this torch build does not have"
    )


'''

_FLASHINFER_MARKER = "flashinfer requires CUDA, which this torch build does not have"


@dataclass
class Outcome:
    name: str
    status: str  # "patched" | "already" | "missing" | "restored"
    detail: str = ""


def _venv_site_packages(venv: Path) -> Path:
    """The venv's site-packages, without importing the venv's own python."""
    lib = venv / "lib"
    candidates = sorted(lib.glob("python3.*/site-packages"))
    if not candidates:
        raise SystemExit(f"no site-packages under {lib}/python3.*")
    return candidates[-1]


def patch_torchvision(site_packages: Path, check: bool) -> Outcome:
    target = site_packages / "torchvision" / "_meta_registrations.py"
    if not target.is_file():
        return Outcome("torchvision", "missing", f"no {target}")
    text = target.read_text()
    if _TORCHVISION_MARKER in text:
        return Outcome("torchvision", "already", str(target))
    if _TORCHVISION_OLD not in text:
        # A build that registers nothing, or does it differently. Not an error,
        # but say so rather than reporting a patch that did not happen.
        return Outcome(
            "torchvision", "missing", f"{target} has no {_TORCHVISION_OLD!r}"
        )
    count = text.count(_TORCHVISION_OLD)
    patched = text.replace(
        _TORCHVISION_OLD, _TORCHVISION_NEW
    )
    first = patched.index(_TORCHVISION_NEW)
    patched = patched[:first] + _TORCHVISION_HELPER + patched[first:]
    if not check:
        _write_with_backup(target, patched)
    return Outcome(
        "torchvision",
        "would-patch" if check else "patched",
        f"{count} registration(s) to guard in {target.name}",
    )


def patch_flashinfer(site_packages: Path, check: bool) -> Outcome:
    target = site_packages / "flashinfer" / "__init__.py"
    if not target.is_file():
        return Outcome("flashinfer", "missing", f"no {target}")
    text = target.read_text()
    if _FLASHINFER_MARKER in text:
        return Outcome("flashinfer", "already", str(target))
    # After the module docstring, before the first import.
    try:
        first = text.index('"""')
        second = text.index('"""', first + 3)
    except ValueError:
        return Outcome("flashinfer", "missing", f"{target} has no docstring")
    insert_at = text.index("\n", second) + 1
    patched = text[:insert_at] + "\n" + _FLASHINFER_BLOCK + text[insert_at:].lstrip("\n")
    if not check:
        _write_with_backup(target, patched)
    return Outcome(
        "flashinfer",
        "would-patch" if check else "patched",
        f"CUDA guard to add to {target.name}",
    )


def disable_torchaudio(venv: Path, site_packages: Path, check: bool, restore: bool) -> Outcome:
    """Move torchaudio aside, where it cannot be imported.

    torchaudio 2.11.0 is built against a torchaudio ABI this torch does not
    provide, and importing it aborts the process rather than raising -- so the
    usual `try/except ImportError` does not contain it. Moving the package out
    of site-packages is the only thing that has worked.
    """
    live = site_packages / "torchaudio"
    disabled = venv / ".disabled-pkgs"
    if restore:
        if not (disabled / "torchaudio").is_dir():
            return Outcome("torchaudio", "missing", "nothing to restore")
        if not check:
            for entry in sorted(disabled.iterdir()):
                if entry.name.startswith("torchaudio"):
                    shutil.move(str(entry), str(site_packages / entry.name))
        return Outcome("torchaudio", "restored", str(site_packages))
    if not live.is_dir():
        return Outcome("torchaudio", "already", "not importable from site-packages")
    if not check:
        disabled.mkdir(exist_ok=True)
        for entry in sorted(site_packages.glob("torchaudio*")):
            shutil.move(str(entry), str(disabled / entry.name))
    return Outcome(
        "torchaudio",
        "would-patch" if check else "patched",
        f"to move to {disabled}",
    )


def _write_with_backup(target: Path, text: str) -> None:
    """Write, keeping the pre-patch file the first time only."""
    backup = target.with_suffix(target.suffix + ".pre-sglang-patch")
    if not backup.exists():
        shutil.copy2(target, backup)
    target.write_text(text)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="report, do not write")
    parser.add_argument(
        "--venv",
        default=sysconfig.get_paths()["data"],
        help="venv to patch (default: the running interpreter's)",
    )
    parser.add_argument(
        "--restore-torchaudio",
        action="store_true",
        help="move torchaudio back, to bisect a load failure",
    )
    args = parser.parse_args(argv)

    venv = Path(args.venv)
    site_packages = _venv_site_packages(venv)
    print(f"venv          {venv}")
    print(f"site-packages {site_packages}")
    print()

    outcomes = [
        patch_torchvision(site_packages, args.check),
        patch_flashinfer(site_packages, args.check),
        disable_torchaudio(
            venv, site_packages, args.check, args.restore_torchaudio
        ),
    ]
    for outcome in outcomes:
        print(f"  {outcome.status:<9} {outcome.name:<12} {outcome.detail}")

    unresolved = [o for o in outcomes if o.status in ("missing", "would-patch")]
    if args.check:
        print()
        if unresolved:
            print("unpatched: " + ", ".join(o.name for o in unresolved))
            return 1
        print("all patches applied")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
