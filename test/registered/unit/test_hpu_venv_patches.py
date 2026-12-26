"""The Gaudi venv patches have to be replayable on a reprovision.

`devtools/hpu/venv_patches/apply.py` rewrites installed packages that are not in
this repository, so it only runs on a host and nothing else exercises it. These
tests drive it against synthetic fixtures shaped like the real files, which is
enough to pin the two properties that matter: that the transformation happens,
and that a second run does nothing.
"""

from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[3]
_APPLY_PATH = _REPO_ROOT / "devtools" / "hpu" / "venv_patches" / "apply.py"

_spec = importlib.util.spec_from_file_location("hpu_venv_patches_apply", _APPLY_PATH)
assert _spec is not None and _spec.loader is not None
apply_module = importlib.util.module_from_spec(_spec)
# @dataclass resolves its own module through sys.modules while the class body
# runs, so the module has to be registered before exec_module, not after.
sys.modules[_spec.name] = apply_module
_spec.loader.exec_module(apply_module)


# Shaped like torchvision's _meta_registrations.py: a docstring, then fake
# registrations, of which the build here defines neither.
_TORCHVISION_FIXTURE = '''"""Meta registrations for torchvision ops."""

import torch


@torch.library.register_fake("torchvision::nms")
def meta_nms(dets, scores, iou_threshold):
    return dets.new_empty(0, dtype=torch.long)


@torch.library.register_fake("torchvision::qnms")
def meta_qnms(dets, scores, iou_threshold):
    return dets.new_empty(0, dtype=torch.long)
'''

_FLASHINFER_FIXTURE = '''"""
Copyright 2023 flashinfer.

Licensed under the Apache License, Version 2.0.
"""

import contextlib
import importlib.util


def some_symbol():
    return 1
'''


def _make_venv(root: Path, *, torchvision: bool = True, flashinfer: bool = True,
               torchaudio: bool = True) -> Path:
    site_packages = root / "lib" / "python3.12" / "site-packages"
    site_packages.mkdir(parents=True)
    if torchvision:
        target = site_packages / "torchvision"
        target.mkdir()
        (target / "_meta_registrations.py").write_text(_TORCHVISION_FIXTURE)
    if flashinfer:
        target = site_packages / "flashinfer"
        target.mkdir()
        (target / "__init__.py").write_text(_FLASHINFER_FIXTURE)
    if torchaudio:
        (site_packages / "torchaudio").mkdir()
        (site_packages / "torchaudio" / "__init__.py").write_text("")
        (site_packages / "torchaudio-2.11.0.dist-info").mkdir()
    return site_packages


class TestVenvPatchApplication(unittest.TestCase):
    def test_torchvision_registrations_become_tolerant(self):
        with tempfile.TemporaryDirectory() as tmp:
            site_packages = _make_venv(Path(tmp))
            outcome = apply_module.patch_torchvision(site_packages, check=False)

            self.assertEqual(outcome.status, "patched")
            text = (site_packages / "torchvision" / "_meta_registrations.py").read_text()
            self.assertIn("def _register_fake_if_present(qualname):", text)
            self.assertIn('@_register_fake_if_present("torchvision::nms")', text)
            self.assertIn('@_register_fake_if_present("torchvision::qnms")', text)
            # The bare decorator is what raised at import time.
            self.assertNotIn('@torch.library.register_fake("torchvision::', text)
            # The helper is defined before the first use.
            self.assertLess(
                text.index("def _register_fake_if_present"),
                text.index("@_register_fake_if_present("),
            )

    def test_flashinfer_fails_as_importerror_before_its_imports(self):
        with tempfile.TemporaryDirectory() as tmp:
            site_packages = _make_venv(Path(tmp))
            outcome = apply_module.patch_flashinfer(site_packages, check=False)

            self.assertEqual(outcome.status, "patched")
            text = (site_packages / "flashinfer" / "__init__.py").read_text()
            guard = text.index("if not _torch.cuda.is_available():")
            self.assertLess(guard, text.index("import contextlib"))
            self.assertIn('raise ImportError(', text)
            # The docstring has to survive: it is the license header.
            self.assertIn("Licensed under the Apache License", text)

    def test_torchaudio_is_moved_out_of_import_reach(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            site_packages = _make_venv(root)
            outcome = apply_module.disable_torchaudio(
                root, site_packages, check=False, restore=False
            )

            self.assertEqual(outcome.status, "patched")
            self.assertFalse((site_packages / "torchaudio").exists())
            self.assertTrue((root / ".disabled-pkgs" / "torchaudio").is_dir())
            # The .dist-info has to move too, or pip still reports it installed.
            self.assertTrue(
                (root / ".disabled-pkgs" / "torchaudio-2.11.0.dist-info").is_dir()
            )

    def test_torchaudio_can_be_restored_for_bisecting(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            site_packages = _make_venv(root)
            apply_module.disable_torchaudio(
                root, site_packages, check=False, restore=False
            )
            outcome = apply_module.disable_torchaudio(
                root, site_packages, check=False, restore=True
            )

            self.assertEqual(outcome.status, "restored")
            self.assertTrue((site_packages / "torchaudio").is_dir())

    def test_every_step_is_idempotent(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            site_packages = _make_venv(root)

            apply_module.patch_torchvision(site_packages, check=False)
            apply_module.patch_flashinfer(site_packages, check=False)
            apply_module.disable_torchaudio(
                root, site_packages, check=False, restore=False
            )
            torchvision_after_first = (
                site_packages / "torchvision" / "_meta_registrations.py"
            ).read_text()
            flashinfer_after_first = (
                site_packages / "flashinfer" / "__init__.py"
            ).read_text()

            second = (
                apply_module.patch_torchvision(site_packages, check=False),
                apply_module.patch_flashinfer(site_packages, check=False),
                apply_module.disable_torchaudio(
                    root, site_packages, check=False, restore=False
                ),
            )

            for outcome in second:
                self.assertEqual(outcome.status, "already", outcome.name)
            self.assertEqual(
                torchvision_after_first,
                (site_packages / "torchvision" / "_meta_registrations.py").read_text(),
            )
            self.assertEqual(
                flashinfer_after_first,
                (site_packages / "flashinfer" / "__init__.py").read_text(),
            )

    def test_a_second_apply_does_not_clobber_the_backup(self):
        with tempfile.TemporaryDirectory() as tmp:
            site_packages = _make_venv(Path(tmp))
            target = site_packages / "torchvision" / "_meta_registrations.py"
            apply_module.patch_torchvision(site_packages, check=False)
            backup = target.with_suffix(target.suffix + ".pre-sglang-patch")
            self.assertTrue(backup.exists())
            # The backup has to hold the original, not the patched text.
            self.assertEqual(backup.read_text(), _TORCHVISION_FIXTURE)


class TestVenvPatchCheckMode(unittest.TestCase):
    """``--check`` is the image build's smoke test, so its exit code matters."""

    def test_check_reports_work_it_did_not_do(self):
        with tempfile.TemporaryDirectory() as tmp:
            site_packages = _make_venv(Path(tmp))
            outcome = apply_module.patch_torchvision(site_packages, check=True)

            self.assertEqual(outcome.status, "would-patch")
            # And it really did not write.
            self.assertEqual(
                (site_packages / "torchvision" / "_meta_registrations.py").read_text(),
                _TORCHVISION_FIXTURE,
            )

    def test_check_exits_nonzero_while_anything_is_unpatched(self):
        with tempfile.TemporaryDirectory() as tmp:
            _make_venv(Path(tmp))
            self.assertEqual(apply_module.main(["--venv", tmp, "--check"]), 1)

    def test_check_exits_zero_once_everything_is_applied(self):
        with tempfile.TemporaryDirectory() as tmp:
            site_packages = _make_venv(Path(tmp))
            apply_module.patch_torchvision(site_packages, check=False)
            apply_module.patch_flashinfer(site_packages, check=False)
            apply_module.disable_torchaudio(
                Path(tmp), site_packages, check=False, restore=False
            )
            self.assertEqual(apply_module.main(["--venv", tmp, "--check"]), 0)

    def test_a_missing_package_is_reported_not_crashed_on(self):
        with tempfile.TemporaryDirectory() as tmp:
            site_packages = _make_venv(
                Path(tmp), torchvision=False, flashinfer=False, torchaudio=False
            )
            outcome = apply_module.patch_torchvision(site_packages, check=False)
            self.assertEqual(outcome.status, "missing")


if __name__ == "__main__":
    unittest.main()
