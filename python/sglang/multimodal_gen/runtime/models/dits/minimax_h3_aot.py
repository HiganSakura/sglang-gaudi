# SPDX-License-Identifier: Apache-2.0
"""MiniMax-H3's DiT blocks on Gaudi from recipes compiled ahead of time with no card (``rust/sglang-hpu-moe``,
``src/bin/h3_aot.rs``, devtools/hpu/minimax_h3_aot.sh): read back at the first forward, bound by name to the live
module's (rank-sharded) block parameters and launched from Rust as one program a packed-row bucket.

At TP1 a block is one recipe. At TP > 1 a block runs over this rank's shards as sglang shards them: the AdaLN
projection's columns (all 50 blocks first, then one all-gather), attention to the row-parallel out projection's
partial sum, the gated residual and the MLP to fc2's partial sum a row half at a time, and the last gated residual.
HCCL all-reduces the partial sums in row halves on a second stream: the attention's second half and the first MLP
half's while an MLP half computes. Embedding, token refiner and final layer stay eager. A packed
length with no compiled bucket, or a parameter that does not match its recipe, is an error.
"""

from __future__ import annotations

import glob
import importlib.util
import json
import math
import os
import sys

import msgspec
import torch

from sglang.multimodal_gen import envs
from sglang.multimodal_gen.runtime.distributed.parallel_state import get_tp_group
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

logger = init_logger(__name__)

_NATIVE_MOE = "sglang.srt.hardware_backend.hpu._native_moe"
# Launch tensors bound per block: the block's parameters by their path under it.
_LAYER_PREFIX = "layer."
# The manifest's `arch` keys against `MiniMaxH3DiTArchConfig`; rope_dim is 6 x rope_inv_freq_len.
_ARCH_INTEGERS = ("hidden_size", "num_attention_heads", "attention_head_dim", "ffn_hidden_size", "time_embed_dim")
_ARCH_EPSILONS = ("norm_eps", "qk_norm_eps")
# attention_flash's ring buffers, bound in the card's SRAM.
_SRAM_RINGS = ("sram_s0", "sram_s1", "sram_p0", "sram_p1")
_SRAM_SHIM = "libsram_launch_shim.so"


class _Program(msgspec.Struct):
    program: object  # _native_moe.AotProgram
    hidden_in: torch.Tensor
    hidden_out: torch.Tensor


def _load_runtime_ops() -> None:
    """``torch.ops.custom_op.hpu_fixed_address`` (csrc/hpu/runtime), which gives a launch its card addresses, and the
    AOT launcher ``_native_moe`` (rust/sglang-hpu-moe), both from SGLANG_DIFFUSION_HPU_NATIVE_DIR: H3 runs its own
    build of the launcher, not the copy in the source tree another server may have mapped."""
    directory = envs.SGLANG_DIFFUSION_HPU_NATIVE_DIR
    if directory is None:
        raise RuntimeError("SGLANG_DIFFUSION_HPU_NATIVE_DIR must name the built csrc/hpu libraries for AOT blocks")
    modules = glob.glob(os.path.join(directory, "hpu_runtime_pt2*.so"))
    if len(modules) != 1:
        raise RuntimeError(f"expected one hpu_runtime_pt2 module in {directory}, found {modules}")
    torch.ops.load_library(modules[0])
    launcher = os.path.join(directory, "_native_moe.so")
    loaded = sys.modules.get(_NATIVE_MOE)
    if loaded is not None:
        if os.path.realpath(loaded.__file__) != os.path.realpath(launcher):
            raise RuntimeError(f"{_NATIVE_MOE} was imported from {loaded.__file__} before the AOT blocks loaded {launcher}")
        return
    if not os.path.isfile(launcher):
        raise RuntimeError(f"no _native_moe.so in {directory}: devtools/hpu/minimax_h3_aot.sh --native builds it")
    spec = importlib.util.spec_from_file_location(_NATIVE_MOE, launcher)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    sys.modules[_NATIVE_MOE] = module


def sram_layout(sizes: dict) -> dict:
    """SRAM addresses for buffers of ``sizes`` (name: bytes) from 1 MB above the card's SRAM base, which holds HCL's
    reduction area (graph compiler GCFG_SRAM_SIZE_RESERVED_FOR_HCL, 320 KB), each followed by a 64 KB guard (the exp2
    row kernel's loads ahead read past a tensor's end, and past the top of SRAM they fault: RAZWI)."""
    import ctypes

    from sglang.srt.hardware_backend.hpu.aot_model import _loaded_synapse

    synapse = ctypes.CDLL(_loaded_synapse())
    # synapse_api_types.h synDeviceAttribute: SRAM_BASE_ADDRESS = 0, SRAM_SIZE = 2.
    attributes = (ctypes.c_int * 2)(0, 2)
    values = (ctypes.c_uint64 * 2)()
    status = synapse.synDeviceGetAttribute(values, attributes, 2, 0)
    if status != 0:
        raise RuntimeError(f"synDeviceGetAttribute failed with synStatus {status}")
    base, size = values[0], values[1]
    placed, at = {}, base + (1 << 20)
    for name, nbytes in sizes.items():
        nbytes = (nbytes + 4095) // 4096 * 4096
        if at + nbytes + (64 << 10) > base + size:
            raise RuntimeError(f"{name} ({nbytes >> 20} MB) does not fit the {size >> 20} MB SRAM")
        placed[name] = at
        at += nbytes + (64 << 10)
    return placed


def _check_sram_shim() -> None:
    """A launch binding SRAM needs csrc/hpu/sram_launch's shim preloaded; without it synLaunch refuses the addresses."""
    with open("/proc/self/maps") as f:
        if _SRAM_SHIM not in f.read():
            raise RuntimeError(
                f"flash-tile AOT recipes bind SRAM: start the server with LD_PRELOAD=<native dir>/{_SRAM_SHIM}"
            )


def _communicator() -> int:
    """The TP group's HCCL communicator: from an all-reduce the bridge's recorder sees, once per process."""
    from sglang.srt.hardware_backend.hpu._native_moe import RecipeReplay, StepProgram

    probe = torch.zeros(8, dtype=torch.float32, device="hpu")
    torch.hpu.synchronize()
    RecipeReplay.arm("")
    # No host scalar: the recorder refuses a step that copies host data.
    probe = probe + probe
    get_tp_group().all_reduce(probe)
    RecipeReplay.disarm()
    comm = StepProgram.take(0).handles()[1]
    torch.hpu.synchronize()
    if comm == 0:
        raise RuntimeError("the TP all-reduce probe recorded no HCCL communicator")
    return comm


def _check_arch(manifest_arch: dict, arch, directory: str) -> None:
    """The recipes were compiled for this module's shapes, or are refused."""
    stale = [k for k in _ARCH_INTEGERS if manifest_arch[k] != getattr(arch, k)]
    if manifest_arch["rope_dim"] != 6 * arch.rope_inv_freq_len:
        stale.append("rope_dim")
    # The compiler stores F32 epsilons.
    stale += [k for k in _ARCH_EPSILONS if not math.isclose(manifest_arch[k], getattr(arch, k), rel_tol=1e-6)]
    if stale:
        raise RuntimeError(f"the AOT recipes in {directory} were compiled for another {', '.join(stale)}; recompile")


def _check_blocks(blocks) -> None:
    """The recipes implement the dense block: no VSA gate, no hybrid attention, AdaLN projected in each block."""
    from sglang.multimodal_gen.runtime.models.dits.minimax_h3 import MiniMaxH3DiTBlock

    for index, block in enumerate(blocks):
        if type(block) is not MiniMaxH3DiTBlock:
            raise RuntimeError(f"AOT blocks implement MiniMaxH3DiTBlock; block {index} is {type(block).__name__}")
        if block.adaln_proj is None or block.attn.to_gate_compress is not None or block.attn.hybrid is not None:
            raise RuntimeError(f"AOT blocks implement the dense block with its own AdaLN; block {index} is not one")


class MiniMaxH3AotBlocks:
    """The block stack of ``MiniMaxH3DiTModel`` from the recipes in ``directory``."""

    def __init__(self, directory: str):
        from sglang.multimodal_gen.runtime.platforms import current_platform

        if not current_platform.is_hpu():
            raise RuntimeError("MiniMax-H3 AOT blocks run on Gaudi only")
        with open(os.path.join(directory, "manifest.json")) as f:
            self.manifest = json.load(f)
        if self.manifest["model"] != "minimax_h3":
            raise ValueError(f"{directory} holds recipes for {self.manifest['model']!r}, not minimax_h3")
        self.directory = directory
        self.tp = self.manifest["tp"]
        self.embeddings = self.manifest["embeddings"]
        self.key_tail = self.manifest["key_tail"]
        self.files = {(e["kind"], e["precision"], e["rows"]): e["file"] for e in self.manifest["recipes"]}
        # attention_sparse recipes' window (aot::h3::FlashWindow), None when none were compiled.
        self.sparse_window = self.manifest.get("sparse_window")
        # attention_seed / attention_shift recipes (aot::h3::RowShift): the softmax shift carried between forwards.
        self.row_shift = bool(self.manifest.get("row_shift"))
        # attention_qkv / attention_flash / attention_out recipes in place of attention (aot::h3::FlashTileSpec).
        self.flash_tiles = self.manifest.get("flash_tiles")
        # attention_flash's rings: name -> SRAM address, set at binding.
        self.sram: dict = {}
        # (bucket, index of the row_max buffer holding the last dense forward's maxima), None until a seed forward.
        self.shift_state: tuple[int, int] | None = None
        # The recipe kind every bucket has.
        if self.tp == 1:
            self.row_kind = "block"
        else:
            self.row_kind = "attention" if self.flash_tiles is None else "attention_qkv"
        self.recipes: dict = {}
        self.programs: dict = {}
        # Bound at the first forward, once the weights are loaded (and FP8-quantized).
        self.blocks = None
        self.weights: list[dict] = []
        self.precision = ""
        self.arena: dict = {}
        # Every tensor a program binds, by id: (name, tensor, the address it was bound at).
        self.bound: dict = {}
        self.workspace_address = 0
        self.stream = 0
        self.comm = 0

    # ---------------- binding ----------------

    def _recipe(self, kind: str, rows: int):
        from sglang.srt.hardware_backend.hpu._native_moe import AotRecipe

        key = (kind, self.precision, rows)
        if key not in self.recipes:
            file = self.files.get(key)
            if file is None:
                raise RuntimeError(f"no AOT recipe {kind} {self.precision} x {rows} rows in {self.directory}")
            self.recipes[key] = AotRecipe.load(os.path.join(self.directory, file))
        return self.recipes[key]

    def _bind(self, blocks, arch) -> None:
        """Identity checks, the program's shared buffers at the largest bucket and one workspace."""
        from sglang.multimodal_gen.runtime.distributed import get_tp_world_size
        from sglang.srt.hardware_backend.hpu.aot_model import _compute_stream, _loaded_synapse, _sha256

        identity = self.manifest["identity"]
        actual = {
            "kernel_library_sha256": _sha256(os.environ["GC_KERNEL_PATH"]),
            "synapse_sha256": _sha256(_loaded_synapse()),
        }
        stale = [key for key, value in actual.items() if identity[key] != value]
        if stale:
            raise RuntimeError(f"the AOT recipes in {self.directory} were compiled for another {', '.join(stale)}")
        _check_arch(self.manifest["arch"], arch, self.directory)
        if get_tp_world_size() != self.tp:
            raise RuntimeError(f"the AOT recipes in {self.directory} are for TP{self.tp}, not TP{get_tp_world_size()}")
        _check_blocks(blocks)
        _load_runtime_ops()
        self.precision = "fp8" if blocks[0].attn.qkv_proj.weight.dtype == torch.float8_e4m3fn else "bf16"
        self.blocks = blocks
        self.weights = [dict(block.named_parameters()) for block in blocks]
        self.stream = _compute_stream()
        if self.tp > 1:
            self.comm = _communicator()
        self._allocate(arch)

    def _allocate(self, arch) -> None:
        from sglang.srt.hardware_backend.hpu.aot_model import _address

        rows = max(r for kind, precision, r in self.files if kind == self.row_kind and precision == self.precision)
        hidden = arch.hidden_size
        adaln_block = self.embeddings * 18 * hidden // self.tp
        names = ("h0", "h1") if self.tp == 1 else ("h0", "h1", "mid", "attn_partial", "mlp_partial")
        capacity = {name: (torch.bfloat16, rows * hidden) for name in names}
        capacity.update(
            combined_indices=(torch.int32, rows),
            rope_cache=(torch.bfloat16, rows * 6 * arch.rope_inv_freq_len),
            live_rows=(torch.int32, 1),
            adaln_input=(torch.bfloat16, self.embeddings * arch.time_embed_dim),
        )
        if self.tp > 1:
            capacity["adaln_local"] = (torch.bfloat16, len(self.blocks) * adaln_block)
            capacity["adaln_all"] = (torch.bfloat16, self.tp * len(self.blocks) * adaln_block)
        if self.flash_tiles is not None:
            # This rank's q, k, v and outputs [1, heads, rows, d] (a launch takes no overlapping sections, so the
            # outputs cannot overwrite q).
            self.flash_heads = arch.num_attention_heads // self.tp
            self.flash_head_dim = arch.attention_head_dim
            for name in ("q_heads", "k_heads", "v_heads", "o_heads"):
                capacity[name] = (torch.bfloat16, self.flash_heads * rows * arch.attention_head_dim)
            _check_sram_shim()
            self.sram = sram_layout(self._ring_bytes(rows))
        if self.row_shift:
            # Two sets of every block's row maxima [blocks, heads, rows]: a shift forward reads one, writes the other.
            self.shift_heads = self._row_max_heads(rows)
            for name in ("row_max_0", "row_max_1"):
                capacity[name] = (torch.float32, len(self.blocks) * self.shift_heads * rows)
        self.arena = {name: torch.zeros(size, dtype=dtype, device="hpu") for name, (dtype, size) in capacity.items()}
        kinds = (
            ("block",) if self.tp == 1
            else (
                "adaln", "attention", "attention_sparse", "attention_seed", "attention_shift", "attention_qkv",
                "attention_flash", "attention_out", "mlp", "finish",
            )
        )
        workspace = max(
            self._recipe(kind, r).workspace_size()
            for kind, precision, r in self.files
            if kind in kinds and precision == self.precision
        )
        self.workspace = torch.empty(max(workspace, 1), dtype=torch.uint8, device="hpu")
        torch.hpu.synchronize()
        self.workspace_address = _address(self.workspace)
        logger.info(
            "MiniMax-H3 AOT blocks (%s, TP%d): buckets %s rows; workspace %d MB, buffers %d MB",
            self.precision, self.tp, self.buckets(), workspace >> 20,
            sum(t.numel() * t.element_size() for t in self.arena.values()) >> 20,
        )

    def _ring_bytes(self, rows: int) -> dict:
        """The attention_flash recipe's SRAM rings (the same shapes in every bucket): name -> bytes."""
        from sglang.srt.hardware_backend.hpu.aot_model import _SYN_DTYPES

        sizes = {}
        for name, syn_dtype, dims, _ in self._recipe("attention_flash", rows).tensors():
            if name in _SRAM_RINGS:
                sizes[name] = math.prod(dims) * torch.empty((), dtype=_SYN_DTYPES[syn_dtype]).element_size()
        if sorted(sizes) != sorted(_SRAM_RINGS):
            raise RuntimeError(f"the attention_flash recipe binds rings {sorted(sizes)}, not {list(_SRAM_RINGS)}")
        return sizes

    def _row_max_heads(self, rows: int) -> int:
        """This rank's heads, from the attention_seed recipe's row_max_out [1, heads, rows, 1]."""
        for name, _, sizes, _ in self._recipe("attention_seed", rows).tensors():
            if name == "row_max_out":
                return list(reversed(sizes))[1]
        raise RuntimeError(f"the attention_seed recipe in {self.directory} binds no row_max_out")

    def buckets(self) -> list[int]:
        return sorted(r for kind, precision, r in self.files if kind == self.row_kind and precision == self.precision)

    def _view(self, name: str, shape: tuple) -> torch.Tensor:
        flat = self.arena[name]
        return flat[: torch.Size(shape).numel()].view(shape)

    def _addresses(self, recipe, buffers: dict, block: int | None = None) -> dict:
        """The address of every tensor ``recipe`` binds, checked against the recipe's dtype and shape."""
        from sglang.srt.hardware_backend.hpu.aot_model import _SYN_DTYPES, _address

        addresses, mismatches = {}, []
        for name, syn_dtype, sizes, _ in recipe.tensors():
            # A ring or one of its written copies ("sram_s0#3"): the ring's SRAM address.
            ring = name.split("#")[0]
            if ring in self.sram:
                addresses[name] = self.sram[ring]
                continue
            if name.startswith(_LAYER_PREFIX):
                tensor = self.weights[block].get(name[len(_LAYER_PREFIX) :])
            else:
                tensor = buffers.get(name)
            if tensor is None:
                mismatches.append(f"{name}: not bound")
                continue
            dtype, shape = _SYN_DTYPES[syn_dtype], list(reversed(sizes))
            if tensor.dtype != dtype or list(tensor.shape) != shape or not tensor.is_contiguous():
                mismatches.append(f"{name}: recipe {dtype} {shape}, bound {tensor.dtype} {list(tensor.shape)}")
                continue
            addresses[name] = _address(tensor)
            self.bound[id(tensor)] = (name if block is None else f"block {block} {name}", tensor, addresses[name])
        if mismatches:
            raise RuntimeError("an AOT block recipe does not match the model:\n  " + "\n  ".join(mismatches))
        return addresses

    def _build(self, rows: int, arch, sparse: bool, shift: tuple | None = None) -> _Program:
        """All blocks over ``rows`` packed rows, activations ping-ponged between h0 and h1; ``sparse`` attention from
        the attention_sparse recipes; ``shift`` (read buffer or None for a seed, written buffer) from the
        attention_shift / attention_seed recipes."""
        from sglang.srt.hardware_backend.hpu._native_moe import AotProgram

        hidden = arch.hidden_size
        h = (self._view("h0", (rows, hidden)), self._view("h1", (rows, hidden)))
        common = {
            "combined_indices": self._view("combined_indices", (rows,)),
            "rope_cache": self._view("rope_cache", (rows, 6 * arch.rope_inv_freq_len)),
            "live_rows": self._view("live_rows", (1,)),
            "adaln_input": self._view("adaln_input", (self.embeddings, arch.time_embed_dim)),
        }
        program = AotProgram()
        # `_address` marks allocations fixed in the bridge's table, which takes no lock: only with the card idle.
        torch.hpu.synchronize()
        if self.tp == 1:
            if sparse:
                raise RuntimeError("MiniMax-H3 sparse attention has TP recipes only")
            recipe = self._recipe("block", rows)
            for index in range(len(self.blocks)):
                io = {"hidden_in": h[index % 2], "hidden_out": h[(index + 1) % 2]}
                program.push(recipe, self._addresses(recipe, dict(common, **io), index))
        else:
            self._push_tp_blocks(program, rows=rows, hidden=hidden, h=h, common=common, sparse=sparse, shift=shift)
        logger.info(
            "MiniMax-H3 AOT program %s x %d rows%s: %d items bound",
            self.precision, rows, f", sparse attention {self.sparse_window}" if sparse else "", len(program),
        )
        return _Program(program=program, hidden_in=h[0], hidden_out=h[len(self.blocks) % 2])

    def _push_tp_blocks(
        self, program, *, rows: int, hidden: int, h: tuple, common: dict, sparse: bool, shift: tuple | None = None
    ) -> None:
        from sglang.srt.hardware_backend.hpu.aot_model import _address

        count = len(self.blocks)
        local = 18 * hidden // self.tp
        adaln_local = self._view("adaln_local", (count, self.embeddings, local))
        adaln_all = self._view("adaln_all", (self.tp, count, self.embeddings, local))
        adaln = self._recipe("adaln", 0)
        for index in range(count):
            program.push(adaln, self._addresses(adaln, dict(common, adaln_local=adaln_local[index]), index))
        program.push_all_gather(_address(adaln_local), _address(adaln_all), adaln_local.numel(), self.comm)
        if shift is not None:
            read, write = shift
            attention = self._recipe("attention_seed" if read is None else "attention_shift", rows)
            maxima = {
                name: self._view(f"row_max_{index}", (count, self.shift_heads, rows))
                for name, index in (("row_max_out", write), ("row_shift", read)) if index is not None
            }
        elif self.flash_tiles is not None and not sparse:
            attention = None
            maxima = {}
        else:
            attention = self._recipe("attention_sparse" if sparse else "attention", rows)
            maxima = {}
        finish = self._recipe("finish", rows)
        half = rows // 2
        mlp = self._recipe("mlp", half)
        partial = {name: self._view(name, (rows, hidden)) for name in ("mid", "attn_partial", "mlp_partial")}
        halves = (slice(0, half), slice(half, rows))
        half_elements = half * hidden
        for index in range(count):
            tables = {f"adaln_{rank}": adaln_all[rank, index] for rank in range(self.tp)}
            io = dict(common, **tables, hidden_in=h[index % 2], attn_partial=partial["attn_partial"])
            io.update({name: buf[index].view(1, self.shift_heads, rows, 1) for name, buf in maxima.items()})
            if attention is None:
                self._push_flash_attention(program, rows=rows, io=io, index=index)
            else:
                program.push(attention, self._addresses(attention, io, index))
            attn_done = [
                program.push_all_reduce_async(_address(partial["attn_partial"][rows_half]), half_elements, self.comm)
                for rows_half in halves
            ]
            mlp_done = []
            for rows_half, token in zip(halves, attn_done):
                program.push_join(token)
                io = dict(
                    tables,
                    combined_indices=common["combined_indices"][rows_half],
                    hidden_in=h[index % 2][rows_half],
                    attn_out=partial["attn_partial"][rows_half],
                    hidden_mid=partial["mid"][rows_half],
                    mlp_partial=partial["mlp_partial"][rows_half],
                )
                program.push(mlp, self._addresses(mlp, io, index))
                mlp_done.append(
                    program.push_all_reduce_async(_address(partial["mlp_partial"][rows_half]), half_elements, self.comm)
                )
            for token in mlp_done:
                program.push_join(token)
            io = dict(common, **tables, hidden_mid=partial["mid"], mlp_out=partial["mlp_partial"],
                      hidden_out=h[(index + 1) % 2])
            program.push(finish, self._addresses(finish, io, index))

    def _push_flash_attention(self, program, *, rows: int, io: dict, index: int) -> None:
        """attention_qkv, attention_flash once a head, attention_out."""
        qkv, flash, out = (self._recipe(kind, rows) for kind in ("attention_qkv", "attention_flash", "attention_out"))
        heads = {
            name: self._view(name, (1, self.flash_heads, rows, self.flash_head_dim))
            for name in ("q_heads", "k_heads", "v_heads", "o_heads")
        }
        program.push(qkv, self._addresses(qkv, dict(io, **heads), index))
        for head in range(self.flash_heads):
            one = {name[0] + "_head": t[:, head : head + 1] for name, t in heads.items()}
            one["live_rows"] = io["live_rows"]
            program.push(flash, self._addresses(flash, one, index))
        program.push(out, self._addresses(out, dict(io, o_heads=heads["o_heads"]), index))

    def _drop_moved_programs(self) -> None:
        """Drops every program when a tensor it binds moved: the bridge relocates allocations between requests
        (measured: all 500 block weights after a request's VAE decode), and a launch reads its bound addresses."""
        from sglang.srt.hardware_backend.hpu.aot_model import _address

        torch.hpu.synchronize()
        moved = sum(_address(t) != old for _, t, old in self.bound.values())
        if not moved and _address(self.workspace) == self.workspace_address:
            return
        logger.info("MiniMax-H3 AOT: %d bound tensors moved; rebinding the programs", moved)
        self.programs.clear()
        self.bound.clear()
        self.workspace_address = _address(self.workspace)

    # ---------------- forward ----------------

    def forward(
        self,
        blocks,
        arch,
        *,
        hidden: torch.Tensor,
        adaln_input: torch.Tensor,
        combined_indices: torch.Tensor,
        rope_cache: torch.Tensor,
        live_rows: int,
        sparse: bool = False,
        first_step: bool = False,
    ) -> torch.Tensor:
        """``hidden`` [rows, H] through every block, with block-sparse attention when ``sparse``. The result is a
        view of the program's buffer, valid until the next call."""
        if sparse and self.sparse_window is None:
            raise RuntimeError(f"sparse attention was requested; the AOT recipes in {self.directory} have none")
        if self.blocks is None:
            self._bind(blocks, arch)
        elif blocks is not self.blocks:
            raise RuntimeError("AOT blocks are bound to another module")
        rows = hidden.shape[0]
        # A bucket's attention masks only its last key_tail keys against the live length.
        bucket = next((b for b in self.buckets() if b >= rows and live_rows > b - self.key_tail), None)
        if bucket is None:
            raise RuntimeError(
                f"no AOT block bucket holds {rows} packed rows, {live_rows} live (compiled: {self.buckets()}, each "
                f"taking more than its size - {self.key_tail} live rows, in {self.directory}); compile one with "
                "devtools/hpu/minimax_h3_aot.sh"
            )
        if adaln_input.shape[0] > self.embeddings:
            raise RuntimeError(f"{adaln_input.shape[0]} timestep embeddings; the AOT blocks take {self.embeddings}")
        self._drop_moved_programs()
        shift = None
        if self.row_shift and not sparse:
            # A request's first forward seeds the maxima (two-pass); later dense forwards shift by the last ones.
            if first_step or self.shift_state is None or self.shift_state[0] != bucket:
                shift = (None, 0)
            else:
                shift = (self.shift_state[1], 1 - self.shift_state[1])
        key = (bucket, sparse, shift)
        if key not in self.programs:
            self.programs[key] = self._build(bucket, arch, sparse, shift)
        program = self.programs[key]
        program.hidden_in[:rows].copy_(hidden)
        # The stack ends in hidden_in (50 blocks ping-pong back to h0): without this, padding rows would carry the
        # earlier forwards' padding output into this one.
        program.hidden_in[rows:].zero_()
        indices = self._view("combined_indices", (bucket,))
        indices[:rows].copy_(combined_indices)
        # Rows past the sequence are padding the recipes compute and nobody reads; their indices stay in range.
        indices[rows:].zero_()
        self._view("rope_cache", (bucket, rope_cache.shape[1]))[:rows].copy_(rope_cache)
        embeddings = self._view("adaln_input", (self.embeddings, adaln_input.shape[1]))
        embeddings.zero_()
        embeddings[: adaln_input.shape[0]].copy_(adaln_input)
        self.arena["live_rows"].fill_(live_rows)
        program.program.launch(self.stream, self.workspace_address)
        if shift is not None:
            self._check_shift_drift(bucket, live_rows, shift)
            self.shift_state = (bucket, shift[1])
        return program.hidden_out[:rows]

    # Largest |row maximum - shift| (log2 units) a shift forward accepts: FP16 holds score - shift to 2^-7 there, about
    # the BF16 rounding of the probabilities; past it the request fails rather than return degraded attention.
    _MAX_SHIFT_DRIFT = 16.0

    def _check_shift_drift(self, bucket: int, live_rows: int, shift: tuple) -> None:
        read, write = shift
        if read is None:
            return
        count = len(self.blocks)
        old = self._view(f"row_max_{read}", (count, self.shift_heads, bucket))[:, :, :live_rows]
        new = self._view(f"row_max_{write}", (count, self.shift_heads, bucket))[:, :, :live_rows]
        drift = float((new - old).abs().amax())
        if not drift <= self._MAX_SHIFT_DRIFT:
            self.shift_state = None
            raise RuntimeError(
                f"MiniMax-H3 attention shift drifted {drift:.1f} (log2 units) from the previous forward's row maxima, "
                f"past {self._MAX_SHIFT_DRIFT}: the forward's attention is not exact"
            )
