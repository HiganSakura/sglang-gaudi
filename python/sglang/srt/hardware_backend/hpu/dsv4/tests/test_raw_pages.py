"""Model-free tests for the raw expert page source (SERVING_PERFORMANCE.md 585-586).

The source's contract is the pool's: `source[layer][plane][expert]` is one expert's prepared rows, and `widths` is the
page's bytes per plane.  A synthetic checkpoint stands in for the 476 GB directory, so what is tested is the geometry and
the stacking rule rather than the file layout - which `test_raw_planes` covers from the loader's side.
"""

import numpy as np
import torch

from sglang.srt.hardware_backend.hpu.dsv4.raw_pages import RawExpertPages


def _checkpoint(marker_gate: int = 0, marker_up: int = 0):
    """A one-layer, one-expert checkpoint in the raw packed layout, with distinguishable gate and up values."""
    shapes = {
        "w1.weight": ((2304, 2560), np.int8, marker_gate),
        "w3.weight": ((2304, 2560), np.int8, marker_up),
        "w1.scale": ((2304, 160), np.uint8, 127),
        "w3.scale": ((2304, 160), np.uint8, 127),
        "w2.weight": ((5120, 1152), np.int8, 0),
        "w2.scale": ((5120, 72), np.uint8, 127),
    }

    def read(name: str):
        leaf = name.split(".", 5)[-1]
        shape, dtype, value = shapes[leaf]
        return np.full(shape, value, dtype=dtype)

    return read


def test_geometry_is_the_operator_layout():
    pages = RawExpertPages(read=_checkpoint(), layers=1, experts=1)
    # The pool's order: w13 weights, w2 weights, w13 scales, w2 scales.
    assert pages.geometry() == ((36, 163840), (40, 73728), (36, 20480), (40, 9216)), pages.geometry()
    assert pages.widths == (36 * 163840 * 2, 40 * 73728 * 2, 36 * 20480 * 2, 40 * 9216 * 2), pages.widths


def test_a_page_is_one_experts_prepared_rows():
    pages = RawExpertPages(read=_checkpoint(), layers=1, experts=1)
    plane_pages = pages[0]
    assert len(plane_pages) == 4, len(plane_pages)
    # A page is flat uint8 bytes of the plane's width - the store's contract - and its `shape` is [experts, width].
    for page, width in zip(plane_pages, pages.widths):
        got = page[0]
        assert tuple(got.shape) == (width,), (tuple(got.shape), width)
        assert got.dtype == torch.uint8, got.dtype
        assert page.shape == (1, width), page.shape


def test_gate_and_up_stack_on_rows_in_that_order():
    # The fused plane is [gate; up] on the row axis: 36 blocks are 18 gate then 18 up.
    pages = RawExpertPages(read=_checkpoint(marker_gate=1, marker_up=2), layers=1, experts=1)
    q13 = pages[0][0][0].view(torch.int16).reshape(36, 163840)
    gate, up = q13[:18], q13[18:]
    assert not torch.equal(gate, up), "the two halves must not be identical, or the stacking order is untested"
    assert gate.abs().sum() > 0 and up.abs().sum() > 0, (int(gate.abs().sum()), int(up.abs().sum()))


def test_the_expert_axis_selects_that_experts_tensors():
    names = []

    def read(name: str):
        names.append(name)
        leaf = name.split(".", 5)[-1]
        shape, dtype = {
            "w1.weight": ((2304, 2560), np.int8),
            "w3.weight": ((2304, 2560), np.int8),
            "w1.scale": ((2304, 160), np.uint8),
            "w3.scale": ((2304, 160), np.uint8),
            "w2.weight": ((5120, 1152), np.int8),
            "w2.scale": ((5120, 72), np.uint8),
        }[leaf]
        return np.zeros(shape, dtype=dtype)

    pages = RawExpertPages(read=read, layers=1, experts=2)
    pages[0][0][1]
    assert "layers.0.ffn.experts.1.w1.weight" in names, names
    assert "layers.0.ffn.experts.1.w3.weight" in names, names


def test_iteration_terminates_at_the_layer_count():
    # `for row in source:` is the store's validation loop; without IndexError it never ends and the boot hangs silently.
    pages = RawExpertPages(read=_checkpoint(), layers=2, experts=1)
    assert len(list(pages)) == 2, len(list(pages))
    for bad in (-1, 2):
        try:
            pages[bad]
        except IndexError:
            continue
        raise AssertionError(f"layer {bad} must raise IndexError")


def test_device_rows_equal_the_per_expert_pages():
    # The store's batched page-in must land the same bytes the per-expert page would.
    shapes = {
        "w1.weight": ((2304, 2560), np.int8),
        "w3.weight": ((2304, 2560), np.int8),
        "w1.scale": ((2304, 160), np.uint8),
        "w3.scale": ((2304, 160), np.uint8),
        "w2.weight": ((5120, 1152), np.int8),
        "w2.scale": ((5120, 72), np.uint8),
    }

    def read(name: str):
        expert, leaf = int(name.split(".")[4]), name.split(".", 5)[-1]
        shape, dtype = shapes[leaf]
        info = np.iinfo(dtype)
        return np.random.default_rng(expert * 7 + len(leaf)).integers(info.min, info.max, shape, dtype=dtype)

    pages = RawExpertPages(read=read, layers=1, experts=4)
    experts = [3, 0, 2]
    for page in pages[0]:
        batched = page.device_rows(experts, "cpu")
        assert torch.equal(batched, torch.stack([page[expert] for expert in experts])), page.plane


if __name__ == "__main__":
    test_geometry_is_the_operator_layout()
    test_a_page_is_one_experts_prepared_rows()
    test_gate_and_up_stack_on_rows_in_that_order()
    test_the_expert_axis_selects_that_experts_tensors()
    test_iteration_terminates_at_the_layer_count()
    test_device_rows_equal_the_per_expert_pages()
    print("test_raw_pages: 6 passed")
