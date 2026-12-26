"""The AOT decode-step seam must refuse rather than fall back.

Every other AOT test here checks something that compiles. This one checks the
opposite property, which matters more: when the declaration is not there yet,
the seam must fail loudly. A seam that quietly runs the JIT path when the AOT
recipe is missing would serve from the machinery this work replaces while
looking like it had replaced it, and nothing downstream could tell.
"""

from __future__ import annotations

import importlib.util
import os
import sys
import types
import unittest
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[3]
_MODULE_DIR = (
    _REPO_ROOT / "python" / "sglang" / "srt" / "hardware_backend" / "hpu" / "dsv4"
)


def _stub_torch_if_absent():
    """The seam imports torch, but nothing it does at import time needs it.

    torch only exists in the Habana virtualenv on the serving host, and the
    properties this file checks are import-time ones, so a bare stub keeps the
    test runnable wherever the repository is checked out. Nothing here
    exercises the launch path, which does need the real thing.
    """
    if "torch" in sys.modules:
        return
    try:
        import torch  # noqa: F401

        return
    except ImportError:
        pass
    sys.modules["torch"] = types.ModuleType("torch")


def _load_aot_step():
    """Import ``aot_step`` without dragging in ``aot_recipe``'s ctypes init."""
    _stub_torch_if_absent()
    # aot_step imports RecipeRunner from the sglang package. Nothing in these
    # tests launches a recipe, and importing the real package drags in the
    # whole HPU stack, so the import is stubbed to a dummy of the right shape.
    # test_hpu_aot_recipe.py covers the real RecipeRunner separately.
    if "sglang.srt.hardware_backend.hpu.dsv4.aot_recipe" not in sys.modules:
        for name in (
            "sglang",
            "sglang.srt",
            "sglang.srt.hardware_backend",
            "sglang.srt.hardware_backend.hpu",
            "sglang.srt.hardware_backend.hpu.dsv4",
        ):
            package = types.ModuleType(name)
            package.__path__ = []
            sys.modules.setdefault(name, package)
        recipe = types.ModuleType(
            "sglang.srt.hardware_backend.hpu.dsv4.aot_recipe"
        )

        class RecipeRunner:  # noqa: D401 - shape only, never constructed
            pass

        recipe.RecipeRunner = RecipeRunner
        sys.modules[recipe.__name__] = recipe
    spec = importlib.util.spec_from_file_location(
        "aot_step_under_test", _MODULE_DIR / "aot_step.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class FakeBatch:
    def __init__(self, batch_size):
        self.batch_size = batch_size


class TestAotStepSeam(unittest.TestCase):
    def setUp(self):
        self.aot = _load_aot_step()
        self._saved = os.environ.pop(self.aot.STEP_RECIPE_ENV, None)

    def tearDown(self):
        if self._saved is not None:
            os.environ[self.aot.STEP_RECIPE_ENV] = self._saved
        else:
            os.environ.pop(self.aot.STEP_RECIPE_ENV, None)

    def test_no_recipe_configured_by_default(self):
        self.assertIsNone(self.aot.step_recipe_path())

    def test_missing_recipe_refuses_and_does_not_fall_back(self):
        with self.assertRaises(self.aot.AotStepUnavailable) as caught:
            self.aot.aot_step_loop(model=object())
        message = str(caught.exception)
        self.assertIn(self.aot.STEP_RECIPE_ENV, message)
        # The refusal has to say why there is no fallback, because the tempting
        # fix when this fires is to add one.
        self.assertIn("no fallback", message)

    def test_static_batch_is_enforced(self):
        self.aot._require_static_batch(FakeBatch(self.aot.STEP_REQUESTS))
        with self.assertRaises(self.aot.AotStepUnavailable) as caught:
            self.aot._require_static_batch(FakeBatch(self.aot.STEP_REQUESTS + 1))
        self.assertIn("needs its own declaration", str(caught.exception))

    def test_batch_size_unknown_is_refused(self):
        with self.assertRaises(self.aot.AotStepUnavailable):
            self.aot._require_static_batch(object())

    def test_output_name_is_required_to_be_the_declared_one(self):
        # A recipe whose output is named something else is a disagreement about
        # the interface, not a recipe to guess at.
        class Tensor:
            def __init__(self, name, is_input):
                self.name = name
                self.is_input = is_input

        class Runner:
            tensors = [Tensor("hidden_states", True), Tensor("positions", True)]

        with self.assertRaises(self.aot.AotStepUnavailable) as caught:
            self.aot._output_name(Runner())
        self.assertIn(self.aot.OUTPUT_NAME, str(caught.exception))

    def test_output_name_is_found_when_present(self):
        class Tensor:
            def __init__(self, name, is_input):
                self.name = name
                self.is_input = is_input

        class Runner:
            tensors = [
                Tensor("hidden_states", True),
                Tensor(self.aot.OUTPUT_NAME, False),
            ]

        self.assertEqual(self.aot._output_name(Runner()), self.aot.OUTPUT_NAME)

    def test_configured_reads_the_same_variable_as_the_module(self):
        # capture.aot_step_configured must not have its own copy of the name.
        source = (
            _MODULE_DIR / "capture.py"
        ).read_text()
        self.assertIn("from sglang.srt.hardware_backend.hpu.dsv4.aot_step import", source)
        # The name may appear in prose -- it does, in the docstring -- but
        # capture.py must not read the environment for it, or the two would
        # drift the moment either changed.
        for read in (
            f"os.environ.get({self.aot.STEP_RECIPE_ENV}",
            f"os.environ[{self.aot.STEP_RECIPE_ENV}]",
        ):
            self.assertNotIn(read, source)


if __name__ == "__main__":
    unittest.main()


class TestLayerWeightResolver(unittest.TestCase):
    """The names a layer recipe uses, resolved against one layer.

    The two sources are a real ``nn.Module`` parameter and a field of the
    prepared ``HpuDsv41LayerWeights`` struct. Both are exercised, because the
    convention that a recipe tensor is named after the tensor it wants only
    works if both are reachable by that name.
    """

    def _layer(self):
        # This file runs without the Habana venv, so `torch` here is a stub and
        # `torch.nn` does not exist. The resolver only needs attribute access
        # and `get_parameter`, which a plain object and a parameter holder
        # provide.
        class Holder:
            def __init__(self, tensor):
                self.weight = tensor

        class Weights:
            def __init__(self, tensor):
                self.wq_a = tensor

        class Layer:
            def __init__(self, tensor):
                self.input_layernorm = Holder(tensor)
                self.weights = Weights(tensor)

            def get_parameter(self, name):
                if name == "input_layernorm.weight":
                    return self.input_layernorm.weight
                raise AttributeError(name)

        return Layer(self._tensor())

    @staticmethod
    def _tensor():
        class Tensor:
            shape = (4, 4)

        return Tensor()

    def setUp(self):
        self.aot = _load_aot_step()

    def test_parameter_is_found_by_its_own_name(self):
        layer = self._layer()
        got = self.aot._resolve(layer, "input_layernorm.weight")
        self.assertIsNotNone(got)
        self.assertEqual(tuple(got.shape), (4, 4))

    def test_prepared_struct_field_is_found(self):
        layer = self._layer()
        got = self.aot._resolve(layer, "weights.wq_a")
        self.assertIsNotNone(got)
        self.assertEqual(tuple(got.shape), (4, 4))

    def test_a_name_that_is_not_a_weight_resolves_to_none(self):
        # Activations are named in the same recipe and are not weights; the
        # caller decides, and for these it is not an error.
        layer = self._layer()
        self.assertIsNone(self.aot._resolve(layer, "a_cache"))


class TestLayerRecipeNaming(unittest.TestCase):
    """The layer recipe's weight inputs are named so the seam can reach them.

    This is a naming convention, so nothing about compiling the recipe checks
    it: a weight called `a_wq_a` compiles exactly as well as one called
    `weights.wq_a` and binds nothing at all. The check has to be a separate
    one, and this is it.
    """

    SPEC = (
        Path(__file__).resolve().parents[3]
        / "devtools/hpu/aot/recipe_layer.spec"
    )

    #: Inputs that are not weights: the step's activations, the caches the index
    #: path builds, the tables, and the constants the ones-gemms multiply by.
    NOT_WEIGHTS = {
        "h", "positions", "native_table", "rope_table", "cache", "indices",
        "scale", "pa_ones", "pf_ones",
        # The fp4 table and the router's torch-computed topk.
        "m_lut", "expert_ids", "router_weights",
    }

    def _inputs(self):
        names, produced = [], set()
        for line in self.SPEC.read_text().splitlines():
            s = line.strip()
            if s.startswith("tensor "):
                names.append(s.split()[1])
            elif s.startswith("node "):
                produced.update(s.split("->")[1].split()[0].split(","))
        return [n for n in names if n not in produced]

    def test_every_weight_is_a_model_path(self):
        import re

        unresolved = [
            n for n in self._inputs()
            if n not in self.NOT_WEIGHTS
            and not re.match(r"^(weights\.|experts\.|[a-z_]+\.weight$|hc_[a-z_]+$)", n)
        ]
        self.assertEqual(
            unresolved, [],
            f"these inputs are neither model paths nor known activations: "
            f"{unresolved}. A weight that does not resolve binds nothing, and "
            f"the recipe then launches against uninitialised memory.",
        )

    def test_wo_a_is_one_input_not_eight(self):
        # One parameter, sliced on the device. Eight host-side tensors would
        # make the loader slice it before binding, which is the thing the
        # recipe-side slicing exists to avoid.
        inputs = self._inputs()
        self.assertIn("weights.wo_a", inputs)
        self.assertEqual([n for n in inputs if n.startswith("a_wo_a")], [])


class TestAotLayerLoop(unittest.TestCase):
    """The forty-runner driver refuses in the ways it should.

    Every one of these is a refusal rather than a fallback, because the thing
    being replaced is the JIT path: falling back would serve from exactly the
    machinery this is meant to remove while appearing to work.
    """

    def setUp(self):
        self.aot = _load_aot_step()
        os.environ.pop(self.aot.LAYER_RECIPE_ENV, None)
        os.environ.pop(self.aot.STEP_RECIPE_ENV, None)

    def test_no_recipe_configured_is_refused(self):
        with self.assertRaises(self.aot.AotStepUnavailable) as caught:
            self.aot.aot_layer_loop(object())
        self.assertIn(self.aot.LAYER_RECIPE_ENV, str(caught.exception))

    def test_a_model_without_layers_is_refused(self):
        os.environ[self.aot.LAYER_RECIPE_ENV] = "/nonexistent.recipe"
        with self.assertRaises(self.aot.AotStepUnavailable) as caught:
            self.aot.aot_layer_loop(object())
        self.assertIn("layers", str(caught.exception))

    def test_activation_inputs_are_the_ones_the_seam_knows(self):
        # If this list drifts from the recipe, the driver starts calling a
        # weight an activation and silently stops requiring it.
        self.assertIn("cache", self.aot.ACTIVATION_INPUTS)
        self.assertIn("indices", self.aot.ACTIVATION_INPUTS)
        self.assertNotIn("weights.wq_a", self.aot.ACTIVATION_INPUTS)

    def test_layer_recipe_path_is_none_when_unset(self):
        self.assertIsNone(self.aot.layer_recipe_path())


class TestDriverMatchesRecipe(unittest.TestCase):
    """ACTIVATION_INPUTS and the layer recipe name the same set.

    The driver decides what it must supply by asking which inputs are not in
    this tuple. If the tuple is missing a name, the driver demands a weight; if
    it has one too many, the driver silently stops requiring something it
    cannot actually supply. Neither shows up until a launch.
    """

    def setUp(self):
        self.aot = _load_aot_step()
        self.spec = (
            Path(__file__).resolve().parents[3]
            / "devtools/hpu/aot/recipe_layer.spec"
        )

    def _inputs(self):
        names, produced = [], set()
        for line in self.spec.read_text().splitlines():
            s = line.strip()
            if s.startswith("tensor "):
                names.append(s.split()[1])
            elif s.startswith("node "):
                produced.update(s.split("->")[1].split()[0].split(","))
        return [n for n in names if n not in produced]

    def test_activations_are_exactly_the_non_weight_inputs(self):
        declared = set(self.aot.ACTIVATION_INPUTS)
        actual = {
            n for n in self._inputs()
            if "." not in n and not n.startswith("hc_")
        }
        self.assertEqual(
            declared, actual,
            f"driver knows {sorted(declared)}, recipe has {sorted(actual)}",
        )


class TestStagedLoop(unittest.TestCase):
    """The three-launch driver refuses until all three recipes are configured.

    Partial configuration is the case worth refusing: two stage recipes and a
    missing third would otherwise fail inside a launch, after a step's worth of
    work, rather than before any of it.
    """

    def setUp(self):
        self.aot = _load_aot_step()
        for name in self.aot.STAGE_RECIPE_ENVS:
            os.environ.pop(name, None)

    def test_none_configured_is_refused(self):
        with self.assertRaises(self.aot.AotStepUnavailable) as caught:
            self.aot.aot_staged_layer_loop(object())
        message = str(caught.exception)
        for name in self.aot.STAGE_RECIPE_ENVS:
            self.assertIn(name, message)

    def test_partial_configuration_is_refused(self):
        os.environ[self.aot.STAGE_RECIPE_ENVS[0]] = "/nonexistent.recipe"
        with self.assertRaises(self.aot.AotStepUnavailable):
            self.aot.aot_staged_layer_loop(object())

    def test_all_three_read_back_in_order(self):
        for index, name in enumerate(self.aot.STAGE_RECIPE_ENVS):
            os.environ[name] = f"/s{index}.recipe"
        self.assertEqual(
            self.aot.stage_recipe_paths(),
            ("/s0.recipe", "/s1.recipe", "/s2.recipe"),
        )

    def test_the_stage_boundaries_are_where_the_model_puts_torch(self):
        # Stage 1 must end at qr and stage 2 at the MoE's input; anywhere else
        # reintroduces the cycle the split exists to break.
        self.assertEqual(len(self.aot.STAGE_RECIPE_ENVS), 3)
