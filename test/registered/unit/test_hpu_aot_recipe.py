"""The AOT recipe runner has to stay free of the PyTorch bridge.

``aot_recipe.py`` drives `libSynapse.so` directly, and the point of that is that
a serve-time launch pulls in no PyTorch, no lazy frontend and no eager dispatch.
Importing it as part of the ``dsv4`` package drags the package's own imports
along, so the property is only true of the module and has to be checked against
the module. That is what this file does, plus the arithmetic the runner relies
on for sizes.
"""

from __future__ import annotations

import importlib.util
import subprocess
import sys
import unittest
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[3]
_MODULE_PATH = (
    _REPO_ROOT
    / "python"
    / "sglang"
    / "srt"
    / "hardware_backend"
    / "hpu"
    / "dsv4"
    / "aot_recipe.py"
)


def _load_module():
    spec = importlib.util.spec_from_file_location("_aot_recipe_under_test", _MODULE_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


aot_recipe = _load_module()


class TestNoPyTorchBridge(unittest.TestCase):
    """Checked in a subprocess.

    Asserting against this process's ``sys.modules`` would only hold if no test
    file collected before this one had imported torch, which is not something
    this test controls. The claim is about what loading the module does, so it
    is measured in a fresh interpreter.
    """

    def _modules_after_loading(self) -> str:
        script = (
            "import importlib.util, sys;\n"
            f"spec = importlib.util.spec_from_file_location('m', {str(_MODULE_PATH)!r});\n"
            "m = importlib.util.module_from_spec(spec); sys.modules['m'] = m;\n"
            "spec.loader.exec_module(m);\n"
            "print('torch' in sys.modules);\n"
            "print(any(k.startswith('habana_frameworks') for k in sys.modules))\n"
        )
        result = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            check=True,
        )
        return result.stdout.strip()

    def test_loading_it_pulls_in_neither_torch_nor_the_bridge(self):
        self.assertEqual(self._modules_after_loading().splitlines(), ["False", "False"])

    def test_it_uses_ctypes_against_libsynapse(self):
        self.assertTrue(aot_recipe._LIBRARY.endswith("libSynapse.so"))


class TestElementSizes(unittest.TestCase):
    def test_the_dtypes_the_recipe_reports_have_sizes(self):
        # syn_type_bf16, syn_type_single, syn_type_int32
        self.assertEqual(aot_recipe._DTYPE_BYTES[2], 2)
        self.assertEqual(aot_recipe._DTYPE_BYTES[4], 4)
        self.assertEqual(aot_recipe._DTYPE_BYTES[16], 4)

    def test_sub_byte_types_are_fractional(self):
        # int4 and uint4 are half a byte, and rounding them to 0 would size a
        # section to nothing.
        self.assertEqual(aot_recipe._DTYPE_BYTES[64], 0.5)
        self.assertEqual(aot_recipe._DTYPE_BYTES[128], 0.5)


class TestRecipeTensor(unittest.TestCase):
    def test_section_end_is_offset_plus_size(self):
        tensor = aot_recipe.RecipeTensor(
            name="c",
            tensor_id=2,
            section=6,
            offset=128,
            bytes=64,
            shape=(16,),
            is_input=False,
        )
        self.assertEqual(tensor.section_end, 192)


class TestRunnerGuards(unittest.TestCase):
    def test_a_missing_recipe_is_reported_before_any_device_call(self):
        with self.assertRaises(FileNotFoundError):
            aot_recipe.RecipeRunner("/nonexistent/path/to.recipe")

    def test_the_error_type_is_exported(self):
        self.assertTrue(issubclass(aot_recipe.SynapseError, RuntimeError))


if __name__ == "__main__":
    unittest.main()
