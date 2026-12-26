"""Qwen3.8 decode and prefill on Gaudi from recipes compiled ahead of time with no card (``rust/sglang-hpu-moe``,
``src/bin/qwen_aot.rs``): read back at boot, bound by name to the model's weights, KV buffers and GDN pools, and
launched from Rust. Nothing on the hot path is traced or compiled while serving; a shape outside the compiled
buckets, or a tensor that does not match its recipe, is an error.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import logging
import os
from typing import Optional

import msgspec
import numpy as np
import torch

from sglang.srt.hardware_backend.hpu import gdn_native
from sglang.srt.layers.rotary_embedding.dual_range import DualRangeMRotaryEmbedding

logger = logging.getLogger(__name__)

# synDataType codes (synapse_common_types.h) of the dtypes a recipe binds.
_SYN_DTYPES = {
    2: torch.bfloat16,
    256: torch.float16,
    4: torch.float32,
    16: torch.int32,
    32768: torch.int64,
    8192: torch.float8_e4m3fn,
    1: torch.int8,
}
# Launch tensors bound per layer: the layer's weights (``layer.<path>``), KV buffers and GDN pool layer.
_LAYER_PREFIX = "layer."


def _sha256(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def _loaded_synapse() -> str:
    """The libSynapse this process mapped."""
    with open("/proc/self/maps") as f:
        for line in f:
            path = line.split()[-1]
            if os.path.basename(path).startswith("libSynapse.so"):
                return os.path.realpath(path)
    raise RuntimeError("libSynapse is not loaded")


def _check_identity(identity: dict, model_path: str, directory: str) -> None:
    """The recipes were compiled for this checkpoint config, kernel library and Synapse, or are refused."""
    actual = {
        "config_sha256": _sha256(os.path.join(model_path, "config.json")),
        "kernel_library_sha256": _sha256(os.environ["GC_KERNEL_PATH"]),
        "synapse_sha256": _sha256(_loaded_synapse()),
    }
    stale = [key for key, value in actual.items() if identity.get(key) != value]
    if stale:
        raise RuntimeError(f"the AOT recipes in {directory} were compiled for another {', '.join(stale)}; recompile")


def _address(tensor: torch.Tensor) -> int:
    # Marks the allocation fixed in the bridge's handle table, which takes no lock while the eager pipeline threads
    # allocate into it: call only with the device synchronized (a race corrupts the allocator's view of the pool).
    return torch.ops.custom_op.hpu_fixed_address(tensor)


def _compute_stream() -> int:
    """The bridge's compute stream: the one a recorded launch went to."""
    from sglang.srt.hardware_backend.hpu._native_moe import RecipeReplay, StepProgram

    probe = torch.zeros(8, device="hpu")
    torch.hpu.synchronize()
    RecipeReplay.arm("")
    probe = probe + probe
    RecipeReplay.disarm()
    stream = StepProgram.take(0).handles()[0]
    torch.hpu.synchronize()
    return stream


def _kv_buffers(kv_pool, layer_id: int) -> dict:
    """A full-attention layer's KV buffers as the recipes bind them: an FP8 cache by its bytes as BF16 [rows, KV
    heads, D / 2] (``aot.qwen.KvBuffer``), BF16 as it is."""
    buffers = {"k_cache": kv_pool.get_key_buffer(layer_id), "v_cache": kv_pool.get_value_buffer(layer_id)}
    return {name: t.view(torch.bfloat16) if t.dtype == torch.float8_e4m3fn else t for name, t in buffers.items()}


def _mrope_select(rotary, device: str = "hpu") -> torch.Tensor:
    """For frequency j, the column of the [B, rotary_dim / 2, 3] axis-interleaved cos/sin M-RoPE takes it from
    (``mrope.apply_interleaved_rope``): 3 j + axis(j)."""
    half = rotary.rotary_dim // 2
    sections = rotary.mrope_section
    if not rotary.mrope_interleaved:
        raise NotImplementedError("the AOT decode step implements interleaved M-RoPE only")
    axis = [0] * half
    for j in range(half):
        if j % 3 == 1 and j < 3 * sections[1]:
            axis[j] = 1
        elif j % 3 == 2 and j < 3 * sections[2]:
            axis[j] = 2
    return torch.tensor([3 * j + a for j, a in enumerate(axis)], dtype=torch.int64, device=device)


def _add_derived_weights(tensors: dict) -> None:
    """The weight forms the recipes bind besides the model's own (a decoder layer's, the target's or an MTP head's)."""
    # The fused norm-quant kernel multiplies by a plain weight: each layer norm's Gemma 1 + w, made once here.
    for name in [n for n in tensors if n.endswith(("input_layernorm.weight", "post_attention_layernorm.weight"))]:
        tensors[name + "_plus_one"] = (tensors[name].float() + 1.0).to(torch.bfloat16)
    # Prefill runs the gate and up halves of each MLP projection as two GEMMs (SiLU(gate) overlaps the second): the
    # contiguous halves of the weight and of its per-channel scale, views of the same storage.
    for name in [n for n in tensors if n.endswith("mlp.gate_up_proj.weight")]:
        weight, scale = tensors[name], tensors[name + "_scale"].reshape(-1)
        half = weight.shape[0] // 2
        tensors[name + "_gate"], tensors[name + "_up"] = weight[:half], weight[half:]
        tensors[name + "_scale_gate"], tensors[name + "_scale_up"] = scale[:half], scale[half:]


class _Program(msgspec.Struct):
    program: object  # _native_moe.AotProgram
    buffers: dict  # name -> the view of the shared arena a step fills or reads



def _fill_kv_index(kv_index: torch.Tensor, req_to_token: torch.Tensor, requests: torch.Tensor) -> None:
    """``kv_index`` [rows, KV bucket] <- the KV rows of ``requests`` (a req_to_token row each). The top bucket can
    pass req_to_token's width (context length + 4; 1,048,576 against 1,000,004 at 1M): columns past it take KV row 0,
    which kv_len masks, as the paged backend pads its plan."""
    width = min(kv_index.shape[1], req_to_token.shape[1])
    kv_index[:, :width].copy_(req_to_token.index_select(0, requests)[:, :width])
    if width < kv_index.shape[1]:
        kv_index[:, width:].zero_()


def takes_image_features(forward_batch) -> bool:
    """Whether general_mm_embed_routine merges image features into this batch's input_embeds (its own condition),
    which the compiled programs cannot take: such a batch runs the model's PyTorch layers."""
    return (
        not forward_batch.forward_mode.is_decode()
        and not forward_batch.forward_mode.is_target_verify()
        and forward_batch.contains_mm_inputs()
    )

class AotModel:
    """The text model's (``Qwen3_5ForCausalLM.model``) decode step, per-sequence prefill chunks and LM head from the
    recipes in ``directory``: one recipe a layer kind and shape, launched once a layer with that layer's bindings."""

    # The process's target runtime, whose recipes, arena and workspace an MTP draft's runtime shares.
    primary: Optional["AotModel"] = None

    def __init__(self, model: torch.nn.Module, directory: str):
        from sglang.srt.runtime_context import get_server_args

        gdn_native.load()
        with open(os.path.join(directory, "manifest.json")) as f:
            self.manifest = json.load(f)
        if self.manifest.get("model") != "qwen3_5":
            raise ValueError(f"{directory} holds recipes for {self.manifest.get('model')!r}, not qwen3_5")
        self.directory = directory
        self.model = model
        # The checkpoint the model was built from (its config.json is part of the recipes' identity).
        self.model_path = get_server_args().model_path
        self.files = {(e["kind"], *e["sizes"]): e["file"] for e in self.manifest["recipes"]}
        sizes = lambda kind, i: sorted({key[i] for key in self.files if key[0] == kind})
        self.decode_batches = sizes("decode_gdn", 1)
        self.prefill_tokens = sizes("prefill_gdn", 1)
        self.prefill_prefixes = sizes("prefill_attention", 2)
        self.logits_rows = sizes("logits", 1)
        self.verify_batches = sizes("verify_gdn", 1)
        self.verify_steps = max(sizes("verify_gdn", 2), default=0)
        # Requests -> [0, 1, .., steps - 1] repeated, each verify token's offset past its committed length.
        self.step_offsets: dict = {}
        # The last verify carried no drafts and ran as a decode step, which advanced the pools itself: no commit.
        self.verified_in_place = False
        self.recipes: dict = {}
        self.programs: dict = {}
        self.lm_head: Optional[torch.nn.Module] = None
        self.static: Optional[dict] = None
        self.stream: Optional[int] = None
        # Everything the launches bind besides the model's tensors - one workspace, the activations between layers
        # and the per-step inputs - is allocated once, at its largest bucket, at the first step: programs bind views
        # of it, and nothing they bind is freed or grown while serving (a bound tensor cannot be moved, so later
        # growth fragments the pool until an allocation fails).
        self.arena: dict = {}
        self.workspace: Optional[torch.Tensor] = None
        self.workspace_address = 0
        AotModel.primary = self

    # ---------------- binding ----------------

    def _recipe(self, kind: str, first: int, second: int = 0):
        from sglang.srt.hardware_backend.hpu._native_moe import AotRecipe

        key = (kind, first, second)
        if key not in self.recipes:
            file = self.files.get(key)
            if file is None:
                raise RuntimeError(f"no AOT recipe {kind} {first} x {second} in {self.directory}")
            self.recipes[key] = AotRecipe.load(os.path.join(self.directory, file))
        return self.recipes[key]

    def _load_static(self) -> None:
        """Everything a launch binds that is neither per step nor per layer, by its launch name; and each layer's."""
        from sglang.srt.model_executor.forward_context import get_attn_backend
        from sglang.srt.models.qwen3_5 import Qwen3_5AttentionDecoderLayer

        _check_identity(self.manifest["identity"], self.model_path, self.directory)
        model = self.model
        tensors = dict(model.named_parameters())
        tensors.update(model.named_buffers())
        _add_derived_weights(tensors)
        # The decode conv kernel reads one tap per contiguous row: [W, taps] (or [W, 1, taps]) as [taps, W].
        for name in [n for n in tensors if n.endswith("linear_attn.conv1d.weight")]:
            weight = tensors[name]
            tensors[name + "_taps"] = weight.reshape(weight.shape[0], -1).t().contiguous()
        backend = get_attn_backend()
        cache = backend.linear_attn_backend.req_to_token_pool.mamba_pool.mamba_cache
        tensors["conv_pool"] = cache.conv[0]
        tensors["ssm_pool"] = cache.temporal
        if self.verify_batches:
            # Speculative verify keeps the window and state after each step in that step's own buffers, a row per layer
            # and request ([layers * spec_slots, ...]); `verify_commit` copies the accepted step back to the pools.
            spec_slots = self.manifest["spec_slots"]
            layers = cache.temporal.shape[0]
            for t in range(self.verify_steps):
                for name, pool in (("conv", cache.conv[0]), ("ssm", cache.temporal)):
                    shape = (layers * spec_slots, *pool.shape[2:])
                    tensors[f"step{t}_{name}_pool"] = torch.zeros(shape, dtype=pool.dtype, device="hpu")
            from sglang.srt.hardware_backend.hpu import spec_state

            spec_state.set_aot_commit(self.commit)
        kv_pool = backend.full_attn_backend.token_to_kv_pool
        # Decode, verify and prefill take their attention inputs from the programs' own buffers; a batch with image
        # features runs the PyTorch layers instead (Qwen3_5Model.forward), which need the backend's own plan.
        backend.full_attn_backend.planned_elsewhere = lambda forward_batch: not (
            forward_batch.forward_mode.is_idle() or takes_image_features(forward_batch)
        )
        slots = self.manifest["slots"]
        # GDN slot 0 (the padding rows' target) in every layer, as rows of the pools viewed [layers * slots, ...].
        self.padding_slot_rows = torch.arange(cache.temporal.shape[0], dtype=torch.int64, device="hpu") * slots
        # Per layer: its weights under layers.<i>, and its KV buffers or its GDN pool layer.
        self.layers = []
        gdn_index = 0
        for index, layer in enumerate(model.layers):
            prefix = f"{self.manifest['layers_prefix']}.{index}."
            if isinstance(layer, Qwen3_5AttentionDecoderLayer):
                extra = _kv_buffers(kv_pool, layer.attn.layer_id)
                self.layers.append(("attention", prefix, extra))
            else:
                extra = {"pool_offset": torch.tensor([gdn_index * slots], dtype=torch.int32, device="hpu")}
                if self.verify_batches:
                    # The verify binds this layer's rows of each step buffer (the commit reads them whole).
                    rows = slice(gdn_index * spec_slots, (gdn_index + 1) * spec_slots)
                    for t in range(self.verify_steps):
                        for name in ("conv", "ssm"):
                            extra[f"step{t}_{name}_pool"] = tensors[f"step{t}_{name}_pool"][rows]
                self.layers.append(("gdn", prefix, extra))
                gdn_index += 1
        rotary = next(layer for layer in model.layers if isinstance(layer, Qwen3_5AttentionDecoderLayer)).rotary_emb
        # A copy at the compiled length: the model's cache grows (and moves) when it meets a longer position.
        rows = self.manifest["max_positions"]
        if rotary.cos_sin_cache.shape[0] < rows:
            raise RuntimeError(f"the rotary cache has {rotary.cos_sin_cache.shape[0]} positions; the recipes take {rows}")
        if isinstance(rotary, DualRangeMRotaryEmbedding) and rows < rotary.table_rows:
            raise RuntimeError(
                f"{self.directory} was compiled for {rows} rope rows; the native + YaRN table has {rotary.table_rows} "
                "(QWEN38_AOT_MAX_POSITIONS)"
            )
        tensors["cos_sin_cache"] = rotary.cos_sin_cache[:rows].clone()
        tensors["mrope_select"] = _mrope_select(rotary)
        self.rope_half = rotary.rotary_dim // 2
        longest = max(max(key[1], key[2]) for key in self.files if key[0] != "logits")
        tensors["key_positions"] = torch.arange(longest, dtype=torch.int32, device="hpu")
        if self.lm_head is not None:
            tensors["lm_head.weight"] = self.lm_head.weight
        self.static = tensors
        self.stream = _compute_stream()
        self._allocate()

    def _allocate(self) -> None:
        """The shared arena at every input's largest bucket, and the workspace at the largest recipe's need (every
        recipe is read back now)."""
        config = self.model.config
        largest = lambda kind, i: max((key[i] for key in self.files if key[0] == kind), default=0)
        batch, kv_len = largest("decode_attention", 1), largest("decode_attention", 2)
        verify_batch = largest("verify_gdn", 1)
        tokens, prefix = largest("prefill_attention", 1), largest("prefill_attention", 2)
        rows, logits_rows = max(batch, tokens), largest("logits", 1)
        capacity = {
            "act": (torch.bfloat16, rows * config.hidden_size),
            "input_ids": (torch.int64, rows),
            "positions": (torch.int64, 3 * rows),
            # The step's rotary cos/sin: the embed launch writes them, every attention layer reads them.
            "rope_cos": (torch.bfloat16, rows * self.rope_half),
            "rope_sin": (torch.bfloat16, rows * self.rope_half),
            "out_cache_loc": (torch.int64, rows),
            "cache_indices": (torch.int32, max(batch, 1)),
            "kv_index": (torch.int64, max((k[1] * k[2] for k in self.files if k[0] == "decode_attention"), default=0)),
            "kv_len": (torch.int32, batch),
            "q_pos": (torch.int32, batch),
            "step_rows": (torch.int32, verify_batch),
            # An MTP draft extend's target hidden states: a row per verify token, or per prompt-chunk token.
            "target_hidden": (torch.bfloat16, (max(verify_batch * self.verify_steps, tokens) if verify_batch else 0) * config.hidden_size),
            "seq_len": (torch.int32, 1),
            "prefix_len": (torch.int32, 1),
            "has_state": (torch.bfloat16, 1),
            "conv_tail": (torch.int64, config.linear_conv_kernel_dim - 1),
            "prefix_index": (torch.int64, max(prefix, 1)),
            "hidden_in": (torch.bfloat16, max(logits_rows, 1) * config.hidden_size),
            "logits": (torch.bfloat16, max(logits_rows, 1) * config.vocab_size),
        }
        for name in ("h0", "h1", "r0", "r1", "zero", "hidden_out"):
            capacity[name] = capacity["act"]
        del capacity["act"]
        self.arena = {name: torch.zeros(size, dtype=dtype, device="hpu") for name, (dtype, size) in capacity.items()}
        # Request b's verify-buffer row within a layer's, for every batch bucket: written once.
        self.arena["step_rows"].copy_(torch.arange(verify_batch, dtype=torch.int32, device="hpu"))
        self.conv_offsets = torch.arange(config.linear_conv_kernel_dim - 1, dtype=torch.int64, device="hpu")
        workspace = max(self._recipe(*key).workspace_size() for key in self.files)
        self.workspace = torch.empty(max(workspace, 1), dtype=torch.uint8, device="hpu")
        torch.hpu.synchronize()
        self.workspace_address = _address(self.workspace)
        logger.info(
            "Gaudi AOT: %d recipes read back; workspace %d MB, buffers %d MB; device memory in use %.2f GB",
            len(self.files), workspace >> 20,
            sum(t.numel() * t.element_size() for t in self.arena.values()) >> 20, torch.hpu.memory_allocated() / 2**30,
        )

    def _shared(self, name: str, shape: tuple) -> torch.Tensor:
        """A view of the shared ``name`` buffer with ``shape``, from its start."""
        flat = self.arena[name]
        numel = torch.Size(shape).numel()
        if numel > flat.numel():
            raise RuntimeError(f"AOT buffer {name} holds {flat.numel()} elements; {shape} needs {numel}")
        return flat[:numel].view(shape)

    def _addresses(self, recipe, buffers: dict, layer: Optional[tuple] = None) -> dict:
        """The address of every tensor ``recipe`` binds, checked against the recipe's dtype and size."""
        addresses, mismatches = {}, []
        # Once a program, at its first step: `_address` needs the pipeline threads idle.
        torch.hpu.synchronize()
        for name, syn_dtype, sizes, _ in recipe.tensors():
            if name in buffers:
                tensor = buffers[name]
            elif layer is not None and name in layer[2]:
                tensor = layer[2][name]
            elif layer is not None and name.startswith(_LAYER_PREFIX):
                tensor = self.static.get(layer[1] + name[len(_LAYER_PREFIX):])
            else:
                tensor = self.static.get(name)
            if tensor is None:
                mismatches.append(f"{name}: not in the model")
                continue
            dtype = _SYN_DTYPES.get(syn_dtype)
            shape = list(reversed(sizes))
            expected = torch.Size(shape).numel() * torch.empty((), dtype=dtype).element_size()
            actual = tensor.numel() * tensor.element_size()
            # Exact sizes: the pools are addressed as layer * slots + slot. Only the key-position table is shared,
            # each recipe reading a prefix of it.
            fits = actual >= expected if name == "key_positions" else actual == expected
            if tensor.dtype != dtype or not fits or not tensor.is_contiguous():
                contiguous = "" if tensor.is_contiguous() else " (not contiguous)"
                mismatches.append(f"{name}: recipe {dtype} {shape}, model {tensor.dtype} {list(tensor.shape)}{contiguous}")
                continue
            addresses[name] = _address(tensor)
        if mismatches:
            raise RuntimeError("an AOT recipe does not match the model:\n  " + "\n  ".join(mismatches))
        return addresses

    def _build(self, key: tuple, buffers: dict, embed_rows: int, layer_recipe, head=None) -> _Program:
        """embed -> ``head`` (a recipe from the embeddings to the first layer's input, if any) -> every layer
        (``layer_recipe(kind)`` for its shape) -> final norm, activations ping-ponged."""
        from sglang.srt.hardware_backend.hpu._native_moe import AotProgram

        shape = (embed_rows, self.model.config.hidden_size)
        h = (self._shared("h0", shape), self._shared("h1", shape))
        r = (self._shared("r0", shape), self._shared("r1", shape))
        zero = self._shared("zero", shape)
        rope = (embed_rows, 1, self.rope_half)
        buffers = dict(
            buffers,
            hidden_out=self._shared("hidden_out", shape),
            rope_cos=self._shared("rope_cos", rope),
            rope_sin=self._shared("rope_sin", rope),
        )
        program = AotProgram()
        embed = self._recipe("embed", embed_rows)
        program.push(embed, self._addresses(embed, dict(buffers, hidden_out=h[0])))
        start = 0
        if head is not None:
            program.push(head, self._addresses(head, dict(buffers, hidden_in=h[0], hidden_out=h[1])))
            start = 1
        for index, layer in enumerate(self.layers):
            at = index + start
            recipe = layer_recipe(layer[0])
            io = {
                "hidden_in": h[at % 2], "hidden_out": h[(at + 1) % 2],
                "residual_in": zero if index == 0 else r[at % 2], "residual_out": r[(at + 1) % 2],
            }
            program.push(recipe, self._addresses(recipe, dict(buffers, **io), layer))
        last = len(self.layers) + start
        final = self._recipe("final", embed_rows)
        program.push(final, self._addresses(final, dict(buffers, hidden_in=h[last % 2], residual_in=r[last % 2])))
        logger.info("Gaudi AOT %s %s x %s: %d launches bound", *key, len(program))
        return _Program(program=program, buffers=buffers)

    def _launch(self, program: _Program) -> None:
        program.program.launch(self.stream, self.workspace_address)

    def _clear_padding_slot(self) -> None:
        """Zero GDN slot 0 before a launch with padding rows. Every padding row updates that slot from the same old
        state in one launch, so their updates compound: with 8 padding rows it diverges to NaN within ~100 steps, the
        padding rows then write NaN keys and values to KV row 0, and real rows read them through masked key positions
        (0 x NaN), so every request in the batch samples NaN."""
        for name in ("conv_pool", "ssm_pool"):
            pool = self.static[name]
            pool.view(-1, *pool.shape[2:]).index_fill_(0, self.padding_slot_rows, 0)

    # ---------------- decode ----------------

    def _decode_program(self, batch: int, kv_len: int) -> _Program:
        key = ("decode", batch, kv_len)
        if key not in self.programs:
            if self.static is None:
                self._load_static()
            buffers = {
                "input_ids": self._shared("input_ids", (batch,)),
                "cache_indices": self._shared("cache_indices", (batch,)),
                "kv_index": self._shared("kv_index", (batch, kv_len)),
                "kv_len": self._shared("kv_len", (batch,)),
                "q_pos": self._shared("q_pos", (batch, 1)),
                "out_cache_loc": self._shared("out_cache_loc", (batch,)),
                "positions": self._shared("positions", (3 * batch,)),
            }
            gdn = self._recipe("decode_gdn", batch)
            attention = self._recipe("decode_attention", batch, kv_len)
            self.programs[key] = self._build(key, buffers, batch, lambda kind: gdn if kind == "gdn" else attention)
        return self.programs[key]

    def _decode_groups(self, lengths: np.ndarray) -> list:
        """Rows grouped for decode, longest contexts first: a group takes its longest member's KV bucket and as many
        rows as the largest batch bucket compiled at that bucket (``max_decode_keys`` bounds batch x KV length).
        Returns [(rows, batch bucket, KV bucket)]."""
        from sglang.srt.hardware_backend.hpu.attention.paged_backend import _bucket

        order = np.argsort(-lengths, kind="stable")
        groups, start = [], 0
        while start < len(order):
            kv_len = _bucket(int(lengths[order[start]]))
            fits = [b for b in self.decode_batches if ("decode_attention", b, kv_len) in self.files]
            if not fits:
                raise RuntimeError(f"no AOT decode recipe for a KV bucket of {kv_len} in {self.directory}")
            rows = order[start : start + fits[-1]]
            batch = next(b for b in fits if b >= len(rows))
            groups.append((rows, batch, kv_len))
            start += len(rows)
        return groups

    def step(self, input_ids: torch.Tensor, positions: torch.Tensor, forward_batch) -> torch.Tensor:
        """The final hidden states [rows, hidden] of one decode step, a program launch per length group."""
        from sglang.srt.model_executor.forward_context import get_attn_backend

        backend = get_attn_backend()
        lengths = np.asarray(forward_batch.seq_lens_cpu, dtype=np.int64)
        slots = backend.linear_attn_backend.forward_metadata.mamba_cache_indices
        req_to_token = backend.full_attn_backend.req_to_token_pool.req_to_token
        positions = positions if positions.dim() == 2 else positions.unsqueeze(0).expand(3, -1)
        seq_lens = forward_batch.seq_lens
        groups = self._decode_groups(lengths)
        if len(groups) == 1 and groups[0][1] == len(lengths) and np.array_equal(groups[0][0], np.arange(len(lengths))):
            # The batch fills its bucket in order (always one stream): every buffer is overwritten whole, so no zeroed
            # padding, no row gathers and no scatter back (each eager op costs ~0.1 ms of host dispatch).
            _, batch, kv_len = groups[0]
            program = self._decode_program(batch, kv_len)
            b = program.buffers
            b["input_ids"].copy_(forward_batch.input_ids)
            b["cache_indices"].copy_(slots)
            b["out_cache_loc"].copy_(forward_batch.out_cache_loc)
            b["kv_len"].copy_(seq_lens)
            b["q_pos"].view(batch).copy_(seq_lens - 1)
            b["positions"].view(3, batch).copy_(positions)
            _fill_kv_index(b["kv_index"], req_to_token, forward_batch.req_pool_indices)
            self._launch(program)
            return b["hidden_out"].clone()
        out = torch.empty((len(lengths), self.model.config.hidden_size), dtype=torch.bfloat16, device="hpu")
        for rows, batch, kv_len in groups:
            program = self._decode_program(batch, kv_len)
            b = program.buffers
            n = len(rows)
            # A fresh tensor for the host copy: the DMA stream is not ordered after a launch reading a bound buffer.
            index = torch.from_numpy(rows).to("hpu", non_blocking=True)
            # Padding rows: KV row 0 and GDN slot 0 are the allocators' reserved padding targets, at position 0.
            for name in ("input_ids", "cache_indices", "out_cache_loc", "q_pos", "positions", "kv_index"):
                b[name].zero_()
            b["kv_len"].fill_(1)
            # The multimodal wrapper passes embeddings, not ids: the batch's own ids.
            b["input_ids"][:n].copy_(forward_batch.input_ids.index_select(0, index))
            b["cache_indices"][:n].copy_(slots.index_select(0, index))
            b["out_cache_loc"][:n].copy_(forward_batch.out_cache_loc.index_select(0, index))
            group_lens = seq_lens.index_select(0, index)
            b["kv_len"][:n].copy_(group_lens)
            b["q_pos"][:n, 0].copy_(group_lens - 1)
            b["positions"].view(3, batch)[:, :n].copy_(positions.index_select(1, index))
            requests = forward_batch.req_pool_indices.index_select(0, index)
            _fill_kv_index(b["kv_index"][:n], req_to_token, requests)
            if batch > n:
                self._clear_padding_slot()
            self._launch(program)
            out.index_copy_(0, index, b["hidden_out"][:n])
        return out

    # ---------------- speculative verify ----------------

    def _verify_program(self, batch: int, kv_len: int) -> _Program:
        key = ("verify", batch, kv_len)
        if key not in self.programs:
            if self.static is None:
                self._load_static()
            rows = batch * self.verify_steps
            buffers = {
                "input_ids": self._shared("input_ids", (rows,)),
                "cache_indices": self._shared("cache_indices", (batch,)),
                "step_rows": self._shared("step_rows", (batch,)),
                "kv_index": self._shared("kv_index", (rows, kv_len)),
                "kv_len": self._shared("kv_len", (rows,)),
                "q_pos": self._shared("q_pos", (rows, 1)),
                "out_cache_loc": self._shared("out_cache_loc", (rows,)),
                "positions": self._shared("positions", (3 * rows,)),
            }
            gdn = self._recipe("verify_gdn", batch, self.verify_steps)
            attention = self._recipe("decode_attention", rows, kv_len)
            self.programs[key] = self._build(key, buffers, rows, lambda kind: gdn if kind == "gdn" else attention)
        return self.programs[key]

    def verify(self, positions: torch.Tensor, forward_batch) -> torch.Tensor:
        """The final hidden states [requests * steps, hidden] of a speculative chain verify: request b's tokens are
        rows b * steps + t, each attending over its request's committed keys and the chain up to itself; each step's
        GDN state goes to the verify buffers (row b), the pools stay as they were."""
        from sglang.srt.hardware_backend.hpu.attention.paged_backend import _bucket
        from sglang.srt.model_executor.forward_context import get_attn_backend

        steps = self.verify_steps
        tokens = forward_batch.spec_info.draft_token_num
        self.verified_in_place = tokens == 1
        if tokens == 1:
            # No drafts (adaptive speculation off at this batch size): one token a request is a decode step, at any
            # batch the decode recipes cover; its sequence lengths count the token.
            decode_batch = dataclasses.replace(
                forward_batch, seq_lens=forward_batch.seq_lens + 1, seq_lens_cpu=forward_batch.seq_lens_cpu + 1
            )
            return self.step(forward_batch.input_ids, positions, decode_batch)
        if tokens != steps:
            raise RuntimeError(f"the AOT verify recipes take {steps} tokens a request (or 1), not {tokens}")
        backend = get_attn_backend()
        committed = np.asarray(forward_batch.seq_lens_cpu, dtype=np.int64)
        requests = len(committed)
        kv_len = _bucket(int(committed.max()) + steps)
        fits = [b for b in self.verify_batches if b >= requests and ("decode_attention", b * steps, kv_len) in self.files]
        if not fits:
            raise RuntimeError(f"no AOT verify recipe for {requests} requests over {kv_len} keys in {self.directory}")
        batch = fits[0]
        rows, real = batch * steps, requests * steps
        program = self._verify_program(batch, kv_len)
        b = program.buffers
        slots = backend.linear_attn_backend.forward_metadata.mamba_cache_indices
        req_to_token = backend.full_attn_backend.req_to_token_pool.req_to_token
        positions = positions if positions.dim() == 2 else positions.unsqueeze(0).expand(3, -1)
        # Token t of request b sits at its committed length + t and sees the keys up to itself.
        if requests not in self.step_offsets:
            self.step_offsets[requests] = torch.arange(steps, dtype=torch.int32, device="hpu").repeat(requests)
        q_pos = forward_batch.seq_lens.repeat_interleave(steps) + self.step_offsets[requests]
        if batch != requests:
            # Padding rows: KV row 0 and GDN slot 0 are the allocators' reserved padding targets, at position 0.
            for name in ("input_ids", "cache_indices", "out_cache_loc", "q_pos", "positions", "kv_index"):
                b[name].zero_()
            b["kv_len"].fill_(1)
        b["input_ids"][:real].copy_(forward_batch.input_ids)
        b["cache_indices"][:requests].copy_(slots[:requests])
        b["out_cache_loc"][:real].copy_(forward_batch.out_cache_loc)
        b["q_pos"][:real, 0].copy_(q_pos)
        b["kv_len"][:real].copy_(q_pos + 1)
        b["positions"].view(3, rows)[:, :real].copy_(positions)
        _fill_kv_index(b["kv_index"][:real], req_to_token, forward_batch.req_pool_indices.repeat_interleave(steps))
        self._launch(program)
        return b["hidden_out"][:real].clone()

    def commit(self, slots: torch.Tensor, last: torch.Tensor) -> None:
        """After a verify: each request's GDN pool rows (every layer) take the window and state after its last accepted
        token, ``last[b]`` (< 0: none accepted, the rows stay)."""
        if self.verified_in_place:
            return
        requests = last.shape[0]
        batch = next(b for b in self.verify_batches if b >= requests)
        key = ("verify_commit", batch, self.verify_steps)
        if key not in self.programs:
            from sglang.srt.hardware_backend.hpu._native_moe import AotProgram

            layers = self.static["ssm_pool"].shape[0]  # [layers, slots, ...]
            buffers = {
                "commit_pool_rows": torch.zeros(layers * batch, dtype=torch.int64, device="hpu"),
                "commit_step_rows": (
                    torch.arange(layers, device="hpu")[:, None] * self.manifest["spec_slots"]
                    + torch.arange(batch, device="hpu")[None, :]
                ).flatten(),
                "commit_last": torch.full((layers * batch,), -1, dtype=torch.int32, device="hpu"),
                "layer_slots": torch.arange(layers, device="hpu")[:, None] * self.manifest["slots"],
            }
            recipe = self._recipe(*key)
            program = AotProgram()
            program.push(recipe, self._addresses(recipe, buffers))
            self.programs[key] = _Program(program=program, buffers=buffers)
        b = self.programs[key].buffers
        layers = b["layer_slots"].shape[0]
        rows = b["commit_pool_rows"].view(layers, batch)
        steps = b["commit_last"].view(layers, batch)
        if batch != requests:
            rows.zero_()
            steps.fill_(-1)
        rows[:, :requests].copy_(b["layer_slots"] + slots[:requests].long()[None, :])
        steps[:, :requests].copy_(last[None, :].expand(layers, requests))
        self._launch(self.programs[key])

    # ---------------- prefill ----------------

    def _prefill_program(self, tokens: int, prefix: int) -> _Program:
        key = ("prefill", tokens, prefix)
        if key not in self.programs:
            if self.static is None:
                self._load_static()
            taps = self.model.config.linear_conv_kernel_dim
            buffers = {
                "input_ids": self._shared("input_ids", (tokens,)),
                "positions": self._shared("positions", (3 * tokens,)),
                "out_cache_loc": self._shared("out_cache_loc", (tokens,)),
                "seq_len": self._shared("seq_len", (1,)),
                "prefix_len": self._shared("prefix_len", (1,)),
                "cache_indices": self._shared("cache_indices", (1,)),
                "has_state": self._shared("has_state", (1, 1)),
                "conv_tail": self._shared("conv_tail", (taps - 1,)),
            }
            if prefix:
                buffers["prefix_index"] = self._shared("prefix_index", (prefix,))
            gdn = self._recipe("prefill_gdn", tokens)
            attention = self._recipe("prefill_attention", tokens, prefix)
            self.programs[key] = self._build(key, buffers, tokens, lambda kind: gdn if kind == "gdn" else attention)
        return self.programs[key]

    def prefill(self, positions: torch.Tensor, forward_batch) -> torch.Tensor:
        """The final hidden states [tokens, hidden] of an extend batch, one program launch a sequence."""
        from sglang.srt.model_executor.forward_context import get_attn_backend

        # general_mm_embed_routine clears mm_inputs once it has merged the features: mm_input_embeds is what is left.
        if forward_batch.contains_mm_inputs() or forward_batch.mm_input_embeds is not None:
            raise NotImplementedError("the AOT prefill has no multimodal embedding path")
        backend = get_attn_backend()
        lengths = forward_batch.extend_seq_lens_cpu
        prefixes = forward_batch.extend_prefix_lens_cpu
        slots = backend.linear_attn_backend.forward_metadata.mamba_cache_indices
        req_to_token = backend.full_attn_backend.req_to_token_pool.req_to_token
        positions = positions if positions.dim() == 2 else positions.unsqueeze(0).expand(3, -1)
        hidden = torch.empty((int(sum(lengths)), self.model.config.hidden_size), dtype=torch.bfloat16, device="hpu")
        start = 0
        for i, (length, prefix) in enumerate(zip(lengths, prefixes)):
            tokens = next((t for t in self.prefill_tokens if t >= length), None)
            cached = 0 if prefix == 0 else next((p for p in self.prefill_prefixes if p >= prefix), None)
            if tokens is None or cached is None:
                raise RuntimeError(
                    f"no AOT prefill bucket for a {length}-token chunk after {prefix} cached tokens; compiled "
                    f"chunks {self.prefill_tokens}, prefixes {self.prefill_prefixes}"
                )
            program = self._prefill_program(tokens, cached)
            b = program.buffers
            end = start + length
            b["input_ids"].zero_()
            b["input_ids"][:length].copy_(forward_batch.input_ids[start:end])
            b["positions"].zero_()
            b["positions"].view(3, tokens)[:, :length].copy_(positions[:, start:end])
            b["out_cache_loc"].zero_()
            b["out_cache_loc"][:length].copy_(forward_batch.out_cache_loc[start:end])
            b["seq_len"].fill_(length)
            b["prefix_len"].fill_(prefix)
            if cached:
                b["prefix_index"].zero_()
                b["prefix_index"][:prefix].copy_(req_to_token[forward_batch.req_pool_indices[i], :prefix])
            b["cache_indices"].copy_(slots[i : i + 1])
            b["has_state"].fill_(1.0 if prefix else 0.0)
            # Rows n.. of [conv history (taps - 1 rows); tokens]: the window after the last real token. On the device:
            # a host copy runs on the bridge's DMA stream, which is not ordered after the previous launch reading it.
            torch.add(self.conv_offsets, length, out=b["conv_tail"])
            self._launch(program)
            hidden[start:end].copy_(b["hidden_out"][:length])
            start = end
        return hidden

    # ---------------- LM head ----------------

    def install_lm_head(self, lm_head: torch.nn.Module) -> None:
        """Computes ``lm_head``'s logits from the compiled LM-head recipes (its quant method's ``apply``, the hook
        ``LogitsProcessor._compute_lm_head`` takes for a method other than the unquantized ones)."""
        if not self.logits_rows:
            raise RuntimeError(f"{self.directory} has no AOT LM-head recipes")
        self.lm_head = lm_head
        lm_head.quant_method = AotLmHead(self, lm_head.quant_method)

    def logits(self, hidden: torch.Tensor) -> torch.Tensor:
        """``hidden @ lm_head.weight.T`` [rows, vocab] BF16 from the smallest LM-head bucket that holds the rows."""
        from sglang.srt.hardware_backend.hpu._native_moe import AotProgram

        rows = hidden.shape[0]
        bucket = next((r for r in self.logits_rows if r >= rows), None)
        if bucket is None:
            raise RuntimeError(f"no AOT LM-head bucket for {rows} rows; compiled {self.logits_rows}")
        key = ("logits", bucket, 0)
        if key not in self.programs:
            if self.static is None:
                self._load_static()
            buffers = {
                "hidden_in": self._shared("hidden_in", (bucket, self.model.config.hidden_size)),
                "logits": self._shared("logits", (bucket, self.lm_head.weight.shape[0])),
            }
            program = AotProgram()
            recipe = self._recipe("logits", bucket)
            program.push(recipe, self._addresses(recipe, buffers))
            self.programs[key] = _Program(program=program, buffers=buffers)
        program = self.programs[key]
        b = program.buffers
        if bucket > rows:
            b["hidden_in"][rows:].zero_()
        b["hidden_in"][:rows].copy_(hidden)
        self._launch(program)
        # A copy, as the decode step's hidden states: the next launch rewrites the buffer.
        return b["logits"][:rows].clone()


class AotDraft(AotModel):
    """An MTP draft head's (``Qwen3_5ForCausalLMMTP``) extend over a verify's tokens (``DRAFT_EXTEND_V2``) as one
    program: the target's embedding recipe, the MTP input projection (``mtp_head``), its one attention layer (the
    decode recipe, over the draft's KV pool) and final norm; the logits come from the target's LM head. Shares the
    target runtime's recipes, arena, workspace and stream."""

    def __init__(self, mtp: torch.nn.Module, target: AotModel):
        self.target = target
        self.mtp = mtp
        self.manifest, self.directory, self.files = target.manifest, target.directory, target.files
        self.model = mtp.model
        self.recipes = target.recipes
        self.programs: dict = {}
        self.static: Optional[dict] = None
        self.verify_batches, self.verify_steps = target.verify_batches, target.verify_steps
        self.step_offsets: dict = {}

    def _load_static(self) -> None:
        from sglang.srt.model_executor.forward_context import get_attn_backend

        target = self.target
        if target.static is None:
            raise RuntimeError("the MTP draft's AOT program runs after the target's first launch")
        model = self.model
        tensors = dict(model.named_parameters())
        tensors.update(model.named_buffers())
        _add_derived_weights(tensors)
        for name in ("fc.weight", "pre_fc_norm_embedding.weight", "pre_fc_norm_hidden.weight"):
            tensors["mtp." + name] = self.mtp.get_parameter(name)
        kv_pool = get_attn_backend().token_to_kv_pool
        (layer,) = model.layers
        self.layers = [(
            "attention",
            f"{self.manifest['layers_prefix']}.0.",
            _kv_buffers(kv_pool, layer.attn.layer_id),
        )]
        rotary = layer.rotary_emb
        if isinstance(rotary, DualRangeMRotaryEmbedding):
            # The draft programs take q_pos and kv_len from positions[0], which a YaRN request's offset moves.
            raise NotImplementedError("the AOT MTP draft does not take per-request rope ranges")
        rows = self.manifest["max_positions"]
        if rotary.cos_sin_cache.shape[0] < rows:
            raise RuntimeError(f"the rotary cache has {rotary.cos_sin_cache.shape[0]} positions; the recipes take {rows}")
        tensors["cos_sin_cache"] = rotary.cos_sin_cache[:rows].clone()
        tensors["mrope_select"] = _mrope_select(rotary)
        tensors["key_positions"] = target.static["key_positions"]
        self.rope_half = rotary.rotary_dim // 2
        self.static = tensors
        self.stream, self.arena, self.workspace_address = target.stream, target.arena, target.workspace_address

    def _draft_program(self, kind: str, batch: int, rows: int, kv_len: int) -> _Program:
        key = (kind, batch, kv_len)
        if key not in self.programs:
            if self.static is None:
                self._load_static()
            buffers = {
                "input_ids": self._shared("input_ids", (rows,)),
                "target_hidden": self._shared("target_hidden", (rows, self.model.config.hidden_size)),
                "kv_index": self._shared("kv_index", (rows, kv_len)),
                "kv_len": self._shared("kv_len", (rows,)),
                "q_pos": self._shared("q_pos", (rows, 1)),
                "out_cache_loc": self._shared("out_cache_loc", (rows,)),
                "positions": self._shared("positions", (3 * rows,)),
            }
            attention = self._recipe("decode_attention", rows, kv_len)
            self.programs[key] = self._build(key, buffers, rows, lambda kind: attention, head=self._recipe("mtp_head", rows))
        return self.programs[key]

    def _run(self, kind: str, positions: torch.Tensor, forward_batch, per_request: int) -> torch.Tensor:
        """Request b's ``per_request`` tokens are rows b * per_request + t, each attending over its request's draft
        keys up to itself (its own written first); returns their final hidden states."""
        from sglang.srt.hardware_backend.hpu.attention.paged_backend import _bucket
        from sglang.srt.model_executor.forward_context import get_attn_backend

        real = forward_batch.input_ids.shape[0]
        if real % per_request:
            raise RuntimeError(f"an MTP {kind} of {real} tokens is not {per_request} a request")
        requests = real // per_request
        positions = positions if positions.dim() == 2 else positions.unsqueeze(0).expand(3, -1)
        # Positions are on the device: the committed lengths plus the chain bound them.
        kv_len = _bucket(int(max(forward_batch.seq_lens_cpu)) + self.verify_steps)
        fits = [
            b for b in self.verify_batches
            if b >= requests and ("decode_attention", b * per_request, kv_len) in self.files
        ]
        if not fits:
            raise RuntimeError(f"no AOT MTP {kind} recipe for {requests} requests over {kv_len} keys in {self.directory}")
        batch = fits[0]
        rows = batch * per_request
        b = self._draft_program(kind, batch, rows, kv_len).buffers
        if batch != requests:
            for name in ("input_ids", "out_cache_loc", "q_pos", "positions", "kv_index", "target_hidden"):
                b[name].zero_()
            b["kv_len"].fill_(1)
        backend = get_attn_backend()
        # Every draft forward takes its attention inputs from a program: this backend's later forwards plan nothing.
        backend.planned_elsewhere = lambda forward_batch: not forward_batch.forward_mode.is_idle()
        req_to_token = backend.req_to_token_pool.req_to_token
        b["input_ids"][:real].copy_(forward_batch.input_ids)
        b["target_hidden"][:real].copy_(forward_batch.spec_info.hidden_states)
        b["out_cache_loc"][:real].copy_(forward_batch.out_cache_loc)
        b["q_pos"][:real, 0].copy_(positions[0])
        b["kv_len"][:real].copy_(positions[0] + 1)
        b["positions"].view(3, rows)[:, :real].copy_(positions)
        requests_rows = forward_batch.req_pool_indices
        if per_request > 1:
            requests_rows = requests_rows.repeat_interleave(per_request)
        _fill_kv_index(b["kv_index"][:real], req_to_token, requests_rows)
        self._launch(self.programs[(kind, batch, kv_len)])
        return b["hidden_out"][:real].clone()

    def _prefill_program(self, tokens: int, prefix: int) -> _Program:
        key = ("draft_prefill", tokens, prefix)
        if key not in self.programs:
            if self.static is None:
                self._load_static()
            buffers = {
                "input_ids": self._shared("input_ids", (tokens,)),
                "target_hidden": self._shared("target_hidden", (tokens, self.model.config.hidden_size)),
                "positions": self._shared("positions", (3 * tokens,)),
                "out_cache_loc": self._shared("out_cache_loc", (tokens,)),
                "seq_len": self._shared("seq_len", (1,)),
                "prefix_len": self._shared("prefix_len", (1,)),
            }
            if prefix:
                buffers["prefix_index"] = self._shared("prefix_index", (prefix,))
            attention = self._recipe("prefill_attention", tokens, prefix)
            self.programs[key] = self._build(key, buffers, tokens, lambda kind: attention, head=self._recipe("mtp_head", tokens))
        return self.programs[key]

    def prefill(self, positions: torch.Tensor, forward_batch) -> torch.Tensor:
        """The final hidden states [tokens, hidden] of the draft's extend over prompt chunks (each sequence's tokens
        after its cached prefix, attending over its draft keys), one program launch a sequence."""
        from sglang.srt.model_executor.forward_context import get_attn_backend

        # general_mm_embed_routine clears mm_inputs once it has merged the features: mm_input_embeds is what is left.
        if forward_batch.contains_mm_inputs() or forward_batch.mm_input_embeds is not None:
            raise NotImplementedError("the AOT MTP prefill has no multimodal embedding path")
        backend = get_attn_backend()
        backend.planned_elsewhere = lambda forward_batch: not forward_batch.forward_mode.is_idle()
        target = self.target
        lengths = forward_batch.extend_seq_lens_cpu
        prefixes = forward_batch.extend_prefix_lens_cpu
        req_to_token = backend.req_to_token_pool.req_to_token
        positions = positions if positions.dim() == 2 else positions.unsqueeze(0).expand(3, -1)
        hidden_in = forward_batch.spec_info.hidden_states
        hidden = torch.empty((int(sum(lengths)), self.model.config.hidden_size), dtype=torch.bfloat16, device="hpu")
        start = 0
        for i, (length, prefix) in enumerate(zip(lengths, prefixes)):
            tokens = next((t for t in target.prefill_tokens if t >= length), None)
            cached = 0 if prefix == 0 else next((p for p in target.prefill_prefixes if p >= prefix), None)
            if tokens is None or cached is None:
                raise RuntimeError(
                    f"no AOT MTP prefill bucket for a {length}-token chunk after {prefix} cached tokens; compiled "
                    f"chunks {target.prefill_tokens}, prefixes {target.prefill_prefixes}"
                )
            b = self._prefill_program(tokens, cached).buffers
            end = start + length
            for name in ("input_ids", "positions", "out_cache_loc", "target_hidden"):
                b[name].zero_()
            b["input_ids"][:length].copy_(forward_batch.input_ids[start:end])
            b["target_hidden"][:length].copy_(hidden_in[start:end])
            b["positions"].view(3, tokens)[:, :length].copy_(positions[:, start:end])
            b["out_cache_loc"][:length].copy_(forward_batch.out_cache_loc[start:end])
            b["seq_len"].fill_(length)
            b["prefix_len"].fill_(prefix)
            if cached:
                b["prefix_index"].zero_()
                b["prefix_index"][:prefix].copy_(req_to_token[forward_batch.req_pool_indices[i], :prefix])
            self._launch(self.programs[("draft_prefill", tokens, cached)])
            hidden[start:end].copy_(b["hidden_out"][:length])
            start = end
        return hidden

    def decode(self, positions: torch.Tensor, forward_batch) -> torch.Tensor:
        """The final hidden states [requests, hidden] of a draft decode step (the chain's next token a request)."""
        return self._run("draft_decode", positions, forward_batch, 1)

    def extend(self, positions: torch.Tensor, forward_batch) -> torch.Tensor:
        """The final hidden states [requests * tokens, hidden] of a draft extend over a verify's tokens."""
        return self._run("draft_extend", positions, forward_batch, self.verify_steps)


class AotLmHead:
    """The LM head's compute method on an AOT boot: ``LogitsProcessor`` calls ``apply`` for the logits; the weight's
    creation and loading hooks stay the original method's."""

    def __init__(self, aot: AotModel, original):
        self.aot = aot
        self.original = original

    def __getattr__(self, name: str):
        return getattr(self.original, name)

    def apply(self, layer: torch.nn.Module, x: torch.Tensor, bias: Optional[torch.Tensor] = None) -> torch.Tensor:
        if bias is not None:
            raise NotImplementedError("the AOT LM head has no bias")
        return self.aot.logits(x)
