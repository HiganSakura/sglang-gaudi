"""Qwen4-35B-A3B prefill on Gaudi from recipes compiled ahead of time with no card (``rust/sglang-hpu-moe``,
``src/bin/qwen4_aot.rs``, ``src/aot/qwen4.rs``): read back at boot, bound by name to the model's weights, GDN pools
and KV buffers, and launched from Rust. Nothing on the prefill path is traced or compiled while serving; a chunk
outside the compiled buckets is an error.

A launch is one sequence's chunk of ``T`` rows (its real tokens, then zero rows) through one layer; a chunk is the
embed launch, one launch a layer, and the final mix (``Qwen4Aot.prefill``).
"""

from __future__ import annotations

import json
import logging
import os
from typing import Optional

import torch

from sglang.srt.hardware_backend.hpu.aot_model import _SYN_DTYPES, _address, _check_identity, _compute_stream

logger = logging.getLogger(__name__)

_LAYER_PREFIX = "layer."
# The shared 0, 1, 2, ... table (``aot.qwen4.IOTA``).
_IOTA = 1 << 20


class Qwen4Aot:
    """The recipes in ``directory`` for the text model ``model`` (``Qwen4ExpModel``)."""

    def __init__(self, model: torch.nn.Module, directory: str, model_path: str):
        with open(os.path.join(directory, "manifest.json")) as f:
            self.manifest = json.load(f)
        if self.manifest.get("model") != "qwen4_moe_text":
            raise ValueError(f"{directory} holds recipes for {self.manifest.get('model')!r}, not qwen4_moe_text")
        _check_identity(self.manifest["identity"], model_path, directory)
        self.directory = directory
        self.model = model
        self.files = {(e["kind"], *e["sizes"]): e["file"] for e in self.manifest["recipes"]}
        self.recipes: dict = {}
        self.static: Optional[dict] = None
        self.stream: Optional[int] = None
        self.workspace: Optional[torch.Tensor] = None
        self.workspace_address = 0

    # Recipes and the workspace, shared by every user of one recipe directory (the prefill and the decode): a recipe
    # is immutable once read, and launches on one stream use the workspace in turn.
    _SHARED: dict = {}

    def recipe(self, kind: str, first: int, second: int = 0):
        from sglang.srt.hardware_backend.hpu._native_moe import AotRecipe

        key = (kind, first, second)
        self.recipes = Qwen4Aot._SHARED.setdefault(("recipes", self.directory), {})
        if key not in self.recipes:
            file = self.files.get(key)
            if file is None:
                raise RuntimeError(f"no Qwen4 AOT recipe {kind} {first} x {second} in {self.directory}")
            self.recipes[key] = AotRecipe.load(os.path.join(self.directory, file))
        return self.recipes[key]

    def load_static(self) -> None:
        """The tensors a launch binds that are neither per chunk nor per layer, and the workspace."""
        from sglang.srt.model_executor.forward_context import get_attn_backend

        tensors = dict(self.model.named_parameters())
        tensors.update(self.model.named_buffers())
        backend = get_attn_backend()
        cache = backend.linear_attn_backend.req_to_token_pool.mamba_pool.mamba_cache
        slots = self.manifest["slots"]
        if cache.temporal.shape[1] != slots:
            raise RuntimeError(f"the GDN pools hold {cache.temporal.shape[1]} slots a layer; the recipes take {slots}")
        tensors["conv_pool"] = cache.conv[0]
        tensors["ssm_pool"] = cache.temporal
        tensors["iota"] = torch.arange(_IOTA, dtype=torch.int32, device="hpu")
        self.static = tensors
        shared = Qwen4Aot._SHARED.get(("workspace", self.directory))
        if shared is None:
            stream = _compute_stream()
            workspace = max(self.recipe(*key).workspace_size() for key in self.files)
            buffer = torch.empty(max(workspace, 1), dtype=torch.uint8, device="hpu")
            torch.hpu.synchronize()
            shared = Qwen4Aot._SHARED[("workspace", self.directory)] = (stream, buffer, _address(buffer))
            logger.info(
                "Qwen4 AOT: %d recipes; workspace %d MB; device memory in use %.2f GB",
                len(self.files), workspace >> 20, torch.hpu.memory_allocated() / 2**30,
            )
        self.stream, self.workspace, self.workspace_address = shared

    def addresses(self, recipe, buffers: dict, layer_prefix: Optional[str] = None) -> dict:
        """The address of every tensor ``recipe`` binds: ``buffers`` by name, ``layer.<path>`` as the layer's
        ``<layer_prefix><path>``, the rest from the model; each checked against the recipe's type and size."""
        addresses, mismatches = {}, []
        torch.hpu.synchronize()
        for name, syn_dtype, sizes, _ in recipe.tensors():
            if name in buffers:
                tensor = buffers[name]
            elif layer_prefix is not None and name.startswith(_LAYER_PREFIX):
                tensor = self.static.get(layer_prefix + name[len(_LAYER_PREFIX):])
            else:
                tensor = self.static.get(name)
            if tensor is None:
                mismatches.append(f"{name}: not in the model")
                continue
            dtype = _SYN_DTYPES.get(syn_dtype)
            shape = list(reversed(sizes))
            expected = torch.Size(shape).numel() * torch.empty((), dtype=dtype).element_size()
            actual = tensor.numel() * tensor.element_size()
            if tensor.dtype != dtype or actual != expected or not tensor.is_contiguous():
                contiguous = "" if tensor.is_contiguous() else " (not contiguous)"
                mismatches.append(f"{name}: recipe {dtype} {shape}, model {tensor.dtype} {list(tensor.shape)}{contiguous}")
                continue
            addresses[name] = _address(tensor)
        if mismatches:
            raise RuntimeError("a Qwen4 AOT recipe does not match the model:\n  " + "\n  ".join(mismatches))
        return addresses

    def launch(self, recipe, addresses: dict) -> None:
        from sglang.srt.hardware_backend.hpu._native_moe import AotProgram

        program = AotProgram()
        program.push(recipe, addresses)
        program.launch(self.stream, self.workspace_address)


def gdn_track(metadata, taps: int) -> dict:
    """One sequence's prefix-cache tracking (``HybridLinearAttnBackend._forward_metadata``) as the GDN recipe's
    inputs, and the aligned case's final-state copy (source and destination slot, or None) the caller makes after the
    launches. Without tracking: chunk -1 and the reserved slot 0."""
    device = "hpu"
    inputs = {
        "track_chunk": torch.tensor([-1], dtype=torch.int32, device=device),
        "track_slot": torch.zeros(1, dtype=torch.int32, device=device),
        "track_conv_slot": torch.zeros(1, dtype=torch.int32, device=device),
        "track_conv_rows": torch.zeros(taps - 1, dtype=torch.int64, device=device),
    }
    final = None
    if not metadata.has_mamba_track_mask:
        return {"inputs": inputs, "final": final}
    if metadata.track_conv_indices is not None and metadata.track_conv_indices.numel():
        # Rows of [conv history (taps - 1); tokens].
        inputs["track_conv_rows"] = (metadata.track_conv_indices[0].to(torch.int64) + (taps - 1)).contiguous()
        inputs["track_conv_slot"] = metadata.conv_states_mask_indices[:1].to(torch.int32).contiguous()
    if metadata.track_ssm_h_src is not None and metadata.track_ssm_h_src.numel():
        inputs["track_chunk"] = metadata.track_chunk_idx[:1].to(torch.int32).contiguous()
        inputs["track_slot"] = metadata.track_ssm_h_dst[:1].to(torch.int32).contiguous()
    if metadata.track_ssm_final_src is not None and metadata.track_ssm_final_src.numel():
        final = (int(metadata.track_ssm_final_src[0]), int(metadata.track_ssm_final_dst[0]))
    return {"inputs": inputs, "final": final}


# ---------------- layer check (SGLANG_HPU_QWEN4_AOT_CHECK) ----------------

_CHECK: dict = {}


def probe_layer(layer, streams: torch.Tensor, tokens: int) -> None:
    """Component probes (``probe_mix`` / ``probe_moe`` recipes in ``SGLANG_HPU_QWEN4_AOT_PROBE_DIR``) against the
    layer's PyTorch modules on the same input: the attention mix, and the MoE block on the mix's output."""
    directory = os.environ.get("SGLANG_HPU_QWEN4_AOT_PROBE_DIR")
    if not directory:
        return
    probe = _CHECK.get("probe")
    if probe is None:
        from sglang.srt.runtime_context import get_server_args

        probe = _CHECK["probe"] = Qwen4Aot(_CHECK["model"], directory, get_server_args().model_path)
        probe.load_static()
    bucket = -(-max(tokens, 64) // 64) * 64
    if ("probe_mix", bucket, 0) not in probe.files:
        return
    if streams.shape[-1] != layer.hc_count * layer.hidden_size:
        streams = torch.cat([streams] * layer.hc_count, dim=-1)
    x = torch.zeros(bucket, streams.shape[-1], dtype=torch.bfloat16, device="hpu")
    x[:tokens].copy_(streams[:tokens])
    rel = lambda a, b: ((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-12)).item()  # noqa: E731
    with torch.no_grad():
        mixed_t, residual_t = layer.attn_hyper_connection.mix(x)
        mixed = torch.empty(bucket, layer.hidden_size, dtype=torch.bfloat16, device="hpu")
        inject = torch.empty(bucket, layer.hc_count, dtype=torch.bfloat16, device="hpu")
        prefix = f"layers.{layer.layer_id}."
        recipe = probe.recipe("probe_mix", bucket)
        probe.launch(recipe, probe.addresses(recipe, {"streams_in": x, "mixed_out": mixed, "inject_out": inject}, prefix))
        moe_t = layer.mlp(mixed_t)
        moe = torch.empty_like(mixed_t)
        recipe = probe.recipe("probe_moe", bucket)
        probe.launch(recipe, probe.addresses(recipe, {"x_in": mixed_t.contiguous(), "x_out": moe}, prefix))
        torch.hpu.synchronize()
    n = tokens
    logger.info(
        f"Qwen4 AOT probe: layer {layer.layer_id} {n} tokens: mix rel {rel(mixed[:n], mixed_t[:n]):.5f}, inject rel "
        f"{rel(inject[:n], residual_t[2][:n]):.5f}, moe rel {rel(moe[:n], moe_t[:n]):.5f}"
    )


def check_gdn_layer(layer, gdn_index: int, streams: torch.Tensor, forward_batch, rows, run_torch) -> tuple:
    """Runs the GDN layer ``layer`` through PyTorch (``run_torch()``, its output kept) and through its AOT recipe on
    the same streams and pool state, and logs how far apart their outputs and written pool rows are. One sequence
    without prefix-cache tracking only; anything else runs PyTorch alone."""
    from sglang.srt.model_executor.forward_context import get_attn_backend

    aot = _CHECK.get("aot")
    if aot is None:
        from sglang.srt.runtime_context import get_server_args

        aot = _CHECK["aot"] = Qwen4Aot(_CHECK["model"], os.environ["SGLANG_HPU_QWEN4_AOT_DIR"], get_server_args().model_path)
        aot.load_static()
    backend = get_attn_backend().linear_attn_backend
    metadata = backend.forward_metadata
    lengths = forward_batch.extend_seq_lens_cpu
    tokens = rows.tokens
    bucket = -(-max(rows.rows, 64) // 64) * 64
    key = ("prefill_gdn", bucket, 0)
    if len(lengths) != 1 or key not in aot.files:
        return run_torch()
    probe_layer(layer, streams, rows.tokens)
    cache = backend.req_to_token_pool.mamba_pool.mamba_cache
    taps = cache.conv[0].shape[2] + 1
    track = gdn_track(metadata, taps)
    slot = int(metadata.mamba_cache_indices[0])
    # Every slot the layer may write: the sequence's, its tracked ones, the reserved 0.
    written = sorted({slot, 0} | {int(track["inputs"][k][0]) for k in ("track_slot", "track_conv_slot")}
                     | ({track["final"][1]} if track["final"] else set()))
    conv, ssm = cache.conv[0][gdn_index], cache.temporal[gdn_index]
    before = {i: (conv[i].clone(), ssm[i].clone()) for i in written}
    out_torch = run_torch()
    after = {i: (conv[i].clone(), ssm[i].clone()) for i in written}
    out_t = out_torch[0]
    # Same state for the AOT launch.
    for i, (c, t) in before.items():
        conv[i].copy_(c)
        ssm[i].copy_(t)
    if streams.shape[-1] != layer.hc_count * layer.hidden_size:
        streams = torch.cat([streams] * layer.hc_count, dim=-1)
    streams_in = torch.zeros(bucket, streams.shape[-1], dtype=torch.bfloat16, device="hpu")
    streams_in[:tokens].copy_(streams[:tokens])
    streams_out = torch.empty_like(streams_in)
    prefix = int(forward_batch.extend_prefix_lens_cpu[0])
    buffers = {
        "streams_in": streams_in,
        "streams_out": streams_out,
        "seq_len": torch.tensor([tokens], dtype=torch.int32, device="hpu"),
        "has_state": torch.tensor([[1.0 if prefix else 0.0]], dtype=torch.bfloat16, device="hpu"),
        "cache_indices": metadata.mamba_cache_indices[:1].to(torch.int32).contiguous(),
        "conv_tail": torch.arange(taps - 1, dtype=torch.int64, device="hpu") + tokens,
        **track["inputs"],
        "pool_offset": torch.tensor([gdn_index * aot.manifest["slots"]], dtype=torch.int32, device="hpu"),
    }
    recipe = aot.recipe(*key)
    aot.launch(recipe, aot.addresses(recipe, buffers, f"layers.{layer.layer_id}."))
    if track["final"] is not None:
        ssm[track["final"][1]].copy_(ssm[track["final"][0]])
    torch.hpu.synchronize()
    rel = lambda a, b: ((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-12)).item()  # noqa: E731
    out_a = streams_out[:tokens].float()
    ref = out_t[:tokens].float()
    states = "; ".join(
        f"slot {i} conv {rel(conv[i], after[i][0]):.4f} state {rel(ssm[i], after[i][1]):.4f}" for i in written if i
    )
    logger.info(
        f"Qwen4 AOT check: layer {layer.layer_id} (gdn {gdn_index}) {tokens} tokens after {prefix}: output rel "
        f"{rel(out_a, ref):.5f} max {(out_a - ref).abs().max().item():.4f}; {states}; track {track['final']} "
        f"{[int(track['inputs'][k][0]) for k in ('track_chunk', 'track_slot', 'track_conv_slot')]}"
    )
    # PyTorch's results stand.
    for i, (c, t) in after.items():
        conv[i].copy_(c)
        ssm[i].copy_(t)
    return out_torch


# QSA key buckets (``aot.qwen4``): causal at 2048, dense with a selection up to 16384, gathered past it.
CAUSAL_KEYS = 2048


def key_bucket(length: int, buckets) -> int:
    for keys in sorted(buckets):
        if length <= keys and (keys == CAUSAL_KEYS) == (length <= CAUSAL_KEYS):
            return keys
    raise RuntimeError(f"no Qwen4 AOT key bucket holds a request of {length} tokens (buckets {sorted(buckets)})")


def rope_cos_sin(rotary, positions: torch.Tensor) -> tuple:
    """[T, 1, rotary_dim / 2] BF16 cos and sin of M-RoPE ``positions`` [3, T] (``QSAIndexer.apply_rope_from_cache``)."""
    from sglang.srt.layers.rotary_embedding.mrope import apply_interleaved_rope

    cos, sin = rotary.cos_sin_cache[positions.long()].chunk(2, dim=-1)
    if rotary.mrope_interleaved:
        cos = apply_interleaved_rope(cos, rotary.mrope_section)
        sin = apply_interleaved_rope(sin, rotary.mrope_section)
    else:
        sections = rotary.mrope_section
        cos = torch.cat([m[i] for i, m in enumerate(cos.split(sections, dim=-1))], dim=-1)
        sin = torch.cat([m[i] for i, m in enumerate(sin.split(sections, dim=-1))], dim=-1)
    return cos.unsqueeze(1).to(torch.bfloat16).contiguous(), sin.unsqueeze(1).to(torch.bfloat16).contiguous()


def check_qsa_layer(layer, streams: torch.Tensor, positions: torch.Tensor, forward_batch, rows, run_torch) -> tuple:
    """``check_gdn_layer`` for a QSA layer: the K/V rows, pending-ring rows and compressed keys it writes restored
    between the two runs and compared after."""
    from sglang.srt.layers.attention.qsa.glue import get_qsa_indexer_metadata, resolve_qsa_sparse_backend
    from sglang.srt.model_executor.forward_context import get_attn_backend

    aot = _CHECK.get("aot")
    if aot is None:
        from sglang.srt.runtime_context import get_server_args

        aot = _CHECK["aot"] = Qwen4Aot(_CHECK["model"], os.environ["SGLANG_HPU_QWEN4_AOT_DIR"], get_server_args().model_path)
        aot.load_static()
    lengths = forward_batch.extend_seq_lens_cpu
    if len(lengths) != 1:
        return run_torch()
    tokens = rows.tokens
    bucket = -(-max(rows.rows, 64) // 64) * 64
    total = int(forward_batch.seq_lens_cpu[0])
    prefix = int(forward_batch.extend_prefix_lens_cpu[0])
    buckets = sorted({k[2] for k in aot.files if k[0] == "prefill_qsa" and k[1] == bucket})
    if not buckets:
        return run_torch()
    keys = key_bucket(total, buckets)
    backend = get_attn_backend()
    sparse = resolve_qsa_sparse_backend(backend)
    pool = sparse.token_to_kv_pool
    meta = get_qsa_indexer_metadata(backend, layer.layer_id, forward_batch)
    layer_id = layer.attn.layer_id
    k_raw, v_raw = pool.get_key_buffer(layer_id), pool.get_value_buffer(layer_id)
    key_state = pool.get_qsa_key_state_buffer(layer_id)
    compressed = pool.get_qsa_compressed_k_buffer(layer_id)
    rope_ring = pool.qsa_rope_position_buffer
    loc = forward_batch.out_cache_loc[:tokens].long()
    flat_pos = positions if positions.dim() == 1 else positions[0]
    ring = meta.pending_ring_slots
    if ring is None:
        ring = layer.indexer._pending_ring_slots(meta, flat_pos[:tokens], True)
    ring = ring[:tokens].long()
    groups = meta.write_locs.numel()
    write_locs = meta.write_locs.long()
    saved = lambda: (k_raw[loc].clone(), v_raw[loc].clone(), key_state[ring].clone(), rope_ring[ring].clone(),  # noqa: E731
                     compressed[write_locs].clone(), k_raw[0].clone(), v_raw[0].clone(), key_state[:4].clone(),
                     rope_ring[:4].clone(), compressed[0].clone())

    def restore(s):
        k_raw[loc], v_raw[loc], key_state[ring], rope_ring[ring], compressed[write_locs] = s[:5]
        k_raw[0], v_raw[0], key_state[:4], rope_ring[:4], compressed[0] = s[5:]

    before = saved()
    out_torch = run_torch()
    after = saved()
    restore(before)
    pos3 = positions if positions.dim() == 2 else positions.unsqueeze(0).expand(3, -1)
    pos_pad = torch.zeros(3, bucket, dtype=torch.int64, device="hpu")
    pos_pad[:, :tokens] = pos3[:, :tokens]
    cos, sin = rope_cos_sin(layer.rotary_emb, pos_pad)
    pad = lambda x, n, dtype: torch.cat([x.to(dtype), torch.zeros(n - x.shape[0], *x.shape[1:], dtype=dtype, device="hpu")])  # noqa: E731
    g_pad = bucket // 4 + 64
    table = sparse.req_to_token[forward_batch.req_pool_indices[0].long()]
    table = pad(table[: min(keys, table.shape[0])], keys, torch.int32)
    if streams.shape[-1] != layer.hc_count * layer.hidden_size:
        streams = torch.cat([streams] * layer.hc_count, dim=-1)
    streams_in = torch.zeros(bucket, streams.shape[-1], dtype=torch.bfloat16, device="hpu")
    streams_in[:tokens].copy_(streams[:tokens])
    streams_out = torch.empty_like(streams_in)
    kv = {n: t.view(torch.bfloat16) if t.dtype == torch.float8_e4m3fn else t for n, t in (("k_cache", k_raw), ("v_cache", v_raw))}
    buffers = {
        "streams_in": streams_in, "streams_out": streams_out,
        "seq_len": torch.tensor([tokens], dtype=torch.int32, device="hpu"),
        "rope_cos": cos, "rope_sin": sin, "positions": pos_pad,
        "out_cache_loc": pad(loc, bucket, torch.int64),
        "prefix_len": torch.tensor([prefix], dtype=torch.int32, device="hpu"),
        "total_len": torch.tensor([total], dtype=torch.int32, device="hpu"),
        "key_table": table,
        "ring_slots": pad(ring, bucket, torch.int64),
        "ring_rows": (torch.arange(4, device="hpu") + tokens - 4).clamp_min(0),
        "member_rows": pad(meta.compress_member_rows.long(), g_pad, torch.int64),
        "write_locs": pad(write_locs, g_pad, torch.int64),
        "key_state": key_state, "compressed_keys": compressed, "rope_ring": rope_ring.view(torch.int32), **kv,
    }
    recipe = aot.recipe("prefill_qsa", bucket, keys)
    aot.launch(recipe, aot.addresses(recipe, buffers, f"layers.{layer.layer_id}."))
    torch.hpu.synchronize()
    mine = saved()
    rel = lambda a, b: ((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-12)).item()  # noqa: E731
    out_a = streams_out[:tokens].float()
    ref = out_torch[0][:tokens].float()
    names = ("k", "v", "ring k", "ring pos", "compressed")
    parts = ", ".join(f"{n} {rel(mine[i], after[i]):.4f}" for i, n in enumerate(names) if after[i].numel())
    logger.info(
        f"Qwen4 AOT check: layer {layer.layer_id} (qsa, keys {keys}) {tokens} tokens after {prefix}: output rel "
        f"{rel(out_a, ref):.5f} max {(out_a - ref).abs().max().item():.4f}; {parts}; groups {groups}"
    )
    restore(after)
    return out_torch


# ---------------- profiling (SGLANG_HPU_QWEN4_AOT_PROFILE) ----------------

PROFILE = os.environ.get("SGLANG_HPU_QWEN4_AOT_PROFILE") == "1"


class _Timed:
    """The launches of a program one at a time, each synchronized and timed, summed by recipe kind (profiling only:
    the synchronizations serialize the host with the card)."""

    def __init__(self):
        self.parts = []  # (kind, single-launch program)

    def push(self, kind: str, recipe, addresses: dict) -> None:
        from sglang.srt.hardware_backend.hpu._native_moe import AotProgram

        program = AotProgram()
        program.push(recipe, addresses)
        self.parts.append((kind, program))

    def launch(self, stream, workspace, label: str, copies=()) -> None:
        import time

        totals: dict = {}
        torch.hpu.synchronize()
        start = time.perf_counter()
        for i, (kind, program) in enumerate(self.parts):
            t = time.perf_counter()
            if i == 0 and copies:
                program.launch_after(stream, workspace, list(copies))
            else:
                program.launch(stream, workspace)
            torch.hpu.synchronize()
            totals[kind] = totals.get(kind, 0.0) + time.perf_counter() - t
        total = time.perf_counter() - start
        parts = ", ".join(f"{k} {v * 1e3:.2f}" for k, v in sorted(totals.items(), key=lambda kv: -kv[1]))
        logger.info(f"Qwen4 AOT profile {label}: {total * 1e3:.2f} ms ({parts} ms)")


# ---------------- the serving path ----------------


class Qwen4AotPrefill(Qwen4Aot):
    """A prefill forward from the recipes, one program launch a sequence: embed, every layer, the final mix. The
    launches read one arena of per-chunk inputs (sized at the largest bucket, allocated once: a bound tensor cannot
    move) and ping-pong the streams between two of its buffers."""

    def __init__(self, model, directory: str, model_path: str):
        super().__init__(model, directory, model_path)
        sizes = lambda kind, i: sorted({key[i] for key in self.files if key[0] == kind})  # noqa: E731
        self.tokens = sizes("prefill_gdn", 1)
        self.keys = sizes("prefill_qsa", 2)
        self.programs: dict = {}
        self.arena: dict = {}
        self.layers: list = []

    def _setup(self) -> None:
        from sglang.srt.hardware_backend.hpu.aot_model import _mrope_select
        from sglang.srt.model_executor.forward_context import get_attn_backend
        from sglang.srt.layers.attention.qsa.glue import resolve_qsa_sparse_backend
        from sglang.srt.models.qwen4_exp import Qwen4ExpAttentionDecoderLayer

        self.load_static()
        model = self.model
        backend = get_attn_backend()
        linear = backend.linear_attn_backend
        pool = linear.req_to_token_pool
        sparse = resolve_qsa_sparse_backend(backend)
        kv_pool = sparse.token_to_kv_pool
        slots = self.manifest["slots"]
        rotary = next(l for l in model.layers if isinstance(l, Qwen4ExpAttentionDecoderLayer)).rotary_emb
        rows = self.manifest["max_positions"]
        if rotary.cos_sin_cache.shape[0] < rows:
            raise RuntimeError(f"the rotary cache has {rotary.cos_sin_cache.shape[0]} positions; the recipes take {rows}")
        self.static["cos_sin_cache"] = rotary.cos_sin_cache[:rows].to(torch.bfloat16).contiguous()
        self.static["mrope_select"] = _mrope_select(rotary)
        self.static["rope_ring"] = kv_pool.qsa_rope_position_buffer.view(torch.int32)
        self.rotary = rotary
        self.layers = []
        for index, layer in enumerate(model.layers):
            prefix = f"layers.{index}."
            if isinstance(layer, Qwen4ExpAttentionDecoderLayer):
                layer_id = layer.attn.layer_id
                extra = {
                    name: t.view(torch.bfloat16) if t.dtype == torch.float8_e4m3fn else t
                    for name, t in (("k_cache", kv_pool.get_key_buffer(layer_id)), ("v_cache", kv_pool.get_value_buffer(layer_id)))
                }
                extra["key_state"] = kv_pool.get_qsa_key_state_buffer(layer_id)
                extra["compressed_keys"] = kv_pool.get_qsa_compressed_k_buffer(layer_id)
                self.layers.append(("prefill_qsa", prefix, extra))
            else:
                gdn = pool.mamba2_layer_index(layer.linear_attn.attn.layer_id)
                extra = {"pool_offset": torch.tensor([gdn * slots], dtype=torch.int32, device="hpu")}
                kind = "prefill_gdn"
                if layer.ple is not None:
                    kind = "prefill_gdn_ple"
                    extra["ple_conv_pool"] = pool.short_conv_layer_cache(layer.ple.layer_id)
                    self.ple_layer = layer
                self.layers.append((kind, prefix, extra))
        self.gdn_pools = (linear.req_to_token_pool.mamba_pool.mamba_cache.conv[0], linear.req_to_token_pool.mamba_pool.mamba_cache.temporal)
        config = model.config
        tokens, keys = max(self.tokens), max(self.keys)
        wide = config.hc_count * config.hidden_size
        state_len = (config.ple_conv_kernel_size - 1) * config.ngram_size
        groups = tokens // 4 + 64
        capacity = {
            "streams_a": (torch.bfloat16, tokens * wide), "streams_b": (torch.bfloat16, tokens * wide),
            "hidden_out": (torch.bfloat16, tokens * config.hidden_size),
            "input_ids": (torch.int64, tokens), "positions": (torch.int64, 3 * tokens),
            "rope_cos": (torch.bfloat16, tokens * rotary.rotary_dim // 2),
            "rope_sin": (torch.bfloat16, tokens * rotary.rotary_dim // 2),
            "out_cache_loc": (torch.int64, tokens), "seq_len": (torch.int32, 1), "prefix_len": (torch.int32, 1),
            "total_len": (torch.int32, 1), "has_state": (torch.bfloat16, 1), "cache_indices": (torch.int32, 1),
            "conv_tail": (torch.int64, 3), "track_chunk": (torch.int32, 1), "track_slot": (torch.int32, 1),
            "track_conv_slot": (torch.int32, 1), "track_conv_rows": (torch.int64, 3),
            "key_table": (torch.int32, keys), "ring_slots": (torch.int64, tokens), "ring_rows": (torch.int64, 4),
            "member_rows": (torch.int64, groups), "write_locs": (torch.int64, groups),
            "ple_embeddings": (torch.bfloat16, tokens * config.ple_embed_dim), "ple_state_slot": (torch.int32, 1),
            "ple_state_tail": (torch.int64, state_len), "ple_track_slot": (torch.int32, 1),
            "ple_track_rows": (torch.int64, state_len),
            "embeds_override": (torch.bfloat16, tokens * config.hidden_size), "embeds_mask": (torch.int8, tokens),
        }
        self.arena = {name: torch.zeros(size, dtype=dtype, device="hpu") for name, (dtype, size) in capacity.items()}
        torch.hpu.synchronize()

    def _view(self, name: str, shape: tuple) -> torch.Tensor:
        flat = self.arena[name]
        return flat[: torch.Size(shape).numel()].view(shape)

    def _buffers(self, tokens: int, keys: int) -> dict:
        config = self.model.config
        wide = config.hc_count * config.hidden_size
        half = self.rotary.rotary_dim // 2
        state_len = (config.ple_conv_kernel_size - 1) * config.ngram_size
        groups = tokens // 4 + 64
        return {
            "input_ids": self._view("input_ids", (tokens,)), "positions": self._view("positions", (3, tokens)),
            "rope_cos": self._view("rope_cos", (tokens, 1, half)), "rope_sin": self._view("rope_sin", (tokens, 1, half)),
            "out_cache_loc": self._view("out_cache_loc", (tokens,)), "seq_len": self._view("seq_len", (1,)),
            "prefix_len": self._view("prefix_len", (1,)), "total_len": self._view("total_len", (1,)),
            "has_state": self._view("has_state", (1, 1)), "cache_indices": self._view("cache_indices", (1,)),
            "conv_tail": self._view("conv_tail", (3,)), "track_chunk": self._view("track_chunk", (1,)),
            "track_slot": self._view("track_slot", (1,)), "track_conv_slot": self._view("track_conv_slot", (1,)),
            "track_conv_rows": self._view("track_conv_rows", (3,)), "key_table": self._view("key_table", (keys,)),
            "ring_slots": self._view("ring_slots", (tokens,)), "ring_rows": self._view("ring_rows", (4,)),
            "member_rows": self._view("member_rows", (groups,)), "write_locs": self._view("write_locs", (groups,)),
            "ple_embeddings": self._view("ple_embeddings", (tokens, config.ple_embed_dim)),
            "ple_state_slot": self._view("ple_state_slot", (1,)), "ple_state_tail": self._view("ple_state_tail", (state_len,)),
            "ple_track_slot": self._view("ple_track_slot", (1,)), "ple_track_rows": self._view("ple_track_rows", (state_len,)),
            "streams": (self._view("streams_a", (tokens, wide)), self._view("streams_b", (tokens, wide))),
            "hidden_out": self._view("hidden_out", (tokens, config.hidden_size)),
            "embeds_override": self._view("embeds_override", (tokens, config.hidden_size)),
            "embeds_mask": self._view("embeds_mask", (tokens, 1)),
        }

    def _program(self, tokens: int, keys: int):
        from sglang.srt.hardware_backend.hpu._native_moe import AotProgram

        key = (tokens, keys)
        if key in self.programs:
            return self.programs[key]
        buffers = self._buffers(tokens, keys)
        streams = buffers.pop("streams")
        program = AotProgram()
        embed = self.recipe("embed", tokens)
        program.push(embed, self.addresses(embed, dict(buffers, streams_out=streams[0])))
        for index, (kind, prefix, extra) in enumerate(self.layers):
            recipe = self.recipe(kind, tokens, keys if kind == "prefill_qsa" else 0)
            io = {"streams_in": streams[index % 2], "streams_out": streams[(index + 1) % 2]}
            program.push(recipe, self.addresses(recipe, dict(buffers, **io, **extra), prefix))
        final = self.recipe("final", tokens)
        program.push(final, self.addresses(final, dict(buffers, streams_in=streams[len(self.layers) % 2])))
        logger.info("Qwen4 AOT prefill program %d x %d: %d launches bound", tokens, keys, len(program))
        if PROFILE:
            timed = _Timed()
            timed.push("embed", embed, self.addresses(embed, dict(buffers, streams_out=streams[0])))
            for index, (kind, prefix, extra) in enumerate(self.layers):
                recipe = self.recipe(kind, tokens, keys if kind == "prefill_qsa" else 0)
                io = {"streams_in": streams[index % 2], "streams_out": streams[(index + 1) % 2]}
                timed.push(kind, recipe, self.addresses(recipe, dict(buffers, **io, **extra), prefix))
            timed.push("final", final, self.addresses(final, dict(buffers, streams_in=streams[len(self.layers) % 2])))
            program = timed
        self.programs[key] = (program, dict(buffers, streams=streams))
        return self.programs[key]

    def prefill(self, input_ids: torch.Tensor, positions: torch.Tensor, forward_batch, ple_batch,
                inputs_embeds: Optional[torch.Tensor] = None) -> tuple:
        """The hidden states [tokens, H] and the final streams [tokens, hc * H] of an extend batch. ``inputs_embeds``
        [tokens, H] (a batch with image features: the multimodal routine's merged embeddings) replaces the embedding
        lookup of every row."""
        from sglang.srt.layers.attention.qsa.glue import get_qsa_indexer_metadata, resolve_qsa_sparse_backend
        from sglang.srt.model_executor.forward_context import get_attn_backend
        from sglang.srt.models.qwen4_exp import Qwen4ExpAttentionDecoderLayer, _ple_track_targets

        if not self.layers:
            self._setup()
        model = self.model
        config = model.config
        backend = get_attn_backend()
        linear = backend.linear_attn_backend
        metadata = linear.forward_metadata
        sparse = resolve_qsa_sparse_backend(backend)
        attention = next(l for l in model.layers if isinstance(l, Qwen4ExpAttentionDecoderLayer))
        qsa_meta = get_qsa_indexer_metadata(backend, attention.layer_id, forward_batch)
        lengths = [int(n) for n in forward_batch.extend_seq_lens_cpu]
        prefixes = [int(p) for p in forward_batch.extend_prefix_lens_cpu]
        totals = [int(t) for t in forward_batch.seq_lens_cpu]
        positions = positions if positions.dim() == 2 else positions.unsqueeze(0).expand(3, -1)
        flat_pos = positions[0]
        ring = qsa_meta.pending_ring_slots
        if ring is None:
            ring = attention.indexer._pending_ring_slots(qsa_meta, flat_pos, True)
        group_seq = qsa_meta.compress_sequence_ids.cpu().tolist() if qsa_meta.compress_sequence_ids is not None else []
        group_rows = qsa_meta.compress_member_rows.long()
        group_locs = qsa_meta.write_locs.long()
        ple_embeddings = self.ple_layer.ple.ple_embedding(ple_batch, forward_batch)
        ple_track = _ple_track_targets(forward_batch, ple_batch)
        gdn_track = _GdnTracks(forward_batch, metadata, lengths, prefixes)
        cache_slots = metadata.mamba_cache_indices
        req_tables = sparse.req_to_token.index_select(0, forward_batch.req_pool_indices.long())
        state_len = (config.ple_conv_kernel_size - 1) * config.ngram_size
        hidden = torch.empty(sum(lengths), config.hidden_size, dtype=torch.bfloat16, device="hpu")
        streams_out = torch.empty(sum(lengths), config.hc_count * config.hidden_size, dtype=torch.bfloat16, device="hpu")
        start = 0
        for i, (n, prefix, total) in enumerate(zip(lengths, prefixes, totals)):
            tokens = next((t for t in self.tokens if t >= n), None)
            if tokens is None:
                raise RuntimeError(f"no Qwen4 AOT chunk bucket holds {n} tokens (buckets {self.tokens})")
            keys = key_bucket(total, self.keys)
            program, b = self._program(tokens, keys)
            if i:
                torch.hpu.synchronize()  # the previous launch has read the arena
            end = start + n
            fill = lambda name, src: (b[name].zero_(), b[name][: src.shape[0]].copy_(src))  # noqa: E731
            fill("input_ids", input_ids[start:end])
            b["embeds_mask"].zero_()
            if inputs_embeds is not None:
                b["embeds_override"][:n].copy_(inputs_embeds[start:end])
                b["embeds_mask"][:n].fill_(1)
            b["positions"].zero_()
            b["positions"][:, :n].copy_(positions[:, start:end])
            fill("out_cache_loc", forward_batch.out_cache_loc[start:end])
            b["seq_len"].fill_(n)
            b["prefix_len"].fill_(prefix)
            b["total_len"].fill_(total)
            b["has_state"].fill_(1.0 if prefix else 0.0)
            b["cache_indices"].copy_(cache_slots[i : i + 1])
            torch.add(torch.arange(3, device="hpu"), n, out=b["conv_tail"])
            for name, value in gdn_track.inputs(i).items():
                b[name].copy_(value)
            table = req_tables[i][: min(keys, req_tables.shape[1])]
            fill("key_table", table)
            fill("ring_slots", ring[start:end])
            b["ring_rows"].copy_((torch.arange(4, device="hpu") + n - 4).clamp_min(0))
            mine = [g for g, s in enumerate(group_seq) if s == i]
            b["member_rows"].zero_()
            b["write_locs"].zero_()
            if mine:
                index = torch.tensor(mine, device="hpu")
                b["member_rows"][: len(mine)].copy_(group_rows.index_select(0, index) - start)
                b["write_locs"][: len(mine)].copy_(group_locs.index_select(0, index))
            fill("ple_embeddings", ple_embeddings[start:end])
            b["ple_state_slot"].copy_(ple_batch.state_indices[i : i + 1])
            torch.add(torch.arange(state_len, device="hpu"), n, out=b["ple_state_tail"])
            if ple_track is not None:
                dst, offsets = ple_track
                b["ple_track_slot"].copy_(dst[i : i + 1])
                torch.add(torch.arange(state_len, device="hpu"), offsets[i], out=b["ple_track_rows"])
            else:
                b["ple_track_slot"].zero_()
                torch.arange(state_len, device="hpu", out=b["ple_track_rows"])
            if PROFILE:
                program.launch(self.stream, self.workspace_address, f"prefill {n} tokens ({tokens} x {keys}) after {prefix}")
            else:
                program.launch(self.stream, self.workspace_address)
            hidden[start:end].copy_(b["hidden_out"][:n])
            streams_out[start:end].copy_(b["streams"][len(self.layers) % 2][:n])
            start = end
        gdn_track.finish(self.gdn_pools[1])
        return hidden, streams_out


class _GdnTracks:
    """Each sequence's prefix-cache tracking of the GDN state (``HybridLinearAttnBackend._init_track_ssm_indices`` and
    ``_init_track_conv_indices``, on the host): the recipe's inputs a sequence, and the aligned sequences' final-state
    copies made after the launches."""

    def __init__(self, forward_batch, metadata, lengths: list, prefixes: list):
        self.lengths = lengths
        self.tracked: dict = {}
        self.final: list = []
        if not metadata.has_mamba_track_mask:
            return
        chunk = 64
        mask = forward_batch.mamba_track_mask.cpu().tolist()
        dst = forward_batch.mamba_track_indices.cpu().tolist()
        seqlens = forward_batch.mamba_track_seqlens.cpu().tolist()
        aligned = forward_batch.mamba_track_aligned_lens().cpu().tolist()
        slots = metadata.mamba_cache_indices.cpu().tolist()
        for i, tracked in enumerate(mask):
            if not tracked:
                continue
            length = seqlens[i] - prefixes[i]
            entry = {"conv_slot": dst[i], "conv_start": aligned[i] - 3}
            if length % chunk == 0:
                self.final.append((slots[i], dst[i]))
            else:
                entry["chunk"], entry["slot"] = length // chunk, dst[i]
            self.tracked[i] = entry

    def inputs(self, i: int) -> dict:
        entry = self.tracked.get(i)
        dev = "hpu"
        if entry is None:
            return {
                "track_chunk": torch.tensor([-1], dtype=torch.int32, device=dev),
                "track_slot": torch.zeros(1, dtype=torch.int32, device=dev),
                "track_conv_slot": torch.zeros(1, dtype=torch.int32, device=dev),
                "track_conv_rows": torch.zeros(3, dtype=torch.int64, device=dev),
            }
        # Rows of [conv history (3); tokens]: the inputs before the boundary (clamped as the backend clamps).
        rows = [min(max(entry["conv_start"] + j, 0), self.lengths[i] - 1) + 3 for j in range(3)]
        return {
            "track_chunk": torch.tensor([entry.get("chunk", -1)], dtype=torch.int32, device=dev),
            "track_slot": torch.tensor([entry.get("slot", 0)], dtype=torch.int32, device=dev),
            "track_conv_slot": torch.tensor([entry["conv_slot"]], dtype=torch.int32, device=dev),
            "track_conv_rows": torch.tensor(rows, dtype=torch.int64, device=dev),
        }

    def finish(self, ssm_pool: torch.Tensor) -> None:
        for src, dst in self.final:
            ssm_pool[:, dst].copy_(ssm_pool[:, src])


class Qwen4AotDecode(Qwen4Aot):
    """A decode step from the recipes: the head program (the embedding, the step's QSA plan, layer 0) launched while
    the host gathers the n-gram rows, then the rest (the later layers and the final mix) after copying them in on its
    own stream. One program pair a (batch, table width), bound to one arena allocated at the largest bucket."""

    def __init__(self, model, directory: str, model_path: str):
        super().__init__(model, directory, model_path)
        sizes = lambda kind, i: sorted({key[i] for key in self.files if key[0] == kind})  # noqa: E731
        self.batches = sizes("decode_head", 1)
        self.widths = sizes("decode_head", 2)
        self.programs: dict = {}
        self.layers: list = []

    def available(self) -> bool:
        return bool(self.batches)

    def _setup(self) -> None:
        from sglang.srt.hardware_backend.hpu.aot_model import _mrope_select
        from sglang.srt.layers.attention.qsa.glue import resolve_qsa_sparse_backend
        from sglang.srt.model_executor.forward_context import get_attn_backend
        from sglang.srt.models.qwen4_exp import Qwen4ExpAttentionDecoderLayer

        self.load_static()
        model = self.model
        backend = get_attn_backend()
        pool = backend.linear_attn_backend.req_to_token_pool
        sparse = resolve_qsa_sparse_backend(backend)
        kv_pool = sparse.token_to_kv_pool
        slots = self.manifest["slots"]
        rotary = next(l for l in model.layers if isinstance(l, Qwen4ExpAttentionDecoderLayer)).rotary_emb
        rows = self.manifest["max_positions"]
        self.static["cos_sin_cache"] = rotary.cos_sin_cache[:rows].to(torch.bfloat16).contiguous()
        self.static["mrope_select"] = _mrope_select(rotary)
        self.static["rope_ring"] = kv_pool.qsa_rope_position_buffer.view(torch.int32)
        self.static["req_to_token"] = sparse.req_to_token
        self.mamba_mapping = pool.req_index_to_mamba_index_mapping
        self.layers = []
        for index, layer in enumerate(model.layers):
            prefix = f"layers.{index}."
            if isinstance(layer, Qwen4ExpAttentionDecoderLayer):
                layer_id = layer.attn.layer_id
                extra = {
                    name: t.view(torch.bfloat16) if t.dtype == torch.float8_e4m3fn else t
                    for name, t in (("k_cache", kv_pool.get_key_buffer(layer_id)), ("v_cache", kv_pool.get_value_buffer(layer_id)))
                }
                extra["key_state"] = kv_pool.get_qsa_key_state_buffer(layer_id)
                extra["compressed_keys"] = kv_pool.get_qsa_compressed_k_buffer(layer_id)
                self.layers.append(("decode_qsa", prefix, extra))
            else:
                gdn = pool.mamba2_layer_index(layer.linear_attn.attn.layer_id)
                extra = {"pool_offset": torch.tensor([gdn * slots], dtype=torch.int32, device="hpu")}
                # The fused decode kernels' constants (``bind_hpu_gdn``): layer attributes, not parameters.
                for name in ("_hpu_conv_taps", "_hpu_neg_exp_a", "_hpu_dt_bias"):
                    self.static[prefix + name] = getattr(layer, name)
                kind = "decode_gdn"
                if layer.ple is not None:
                    kind = "decode_gdn_ple"
                    extra["ple_conv_pool"] = pool.short_conv_layer_cache(layer.ple.layer_id)
                    self.ple_index, self.ple_layer = index, layer
                self.layers.append((kind, prefix, extra))
        if self.layers[0][0] != "decode_gdn":
            raise RuntimeError("the Qwen4 AOT decode head is layer 0, a GDN layer without the n-gram block")
        config = model.config
        batch, width = max(self.batches), max(self.widths)
        wide = config.hc_count * config.hidden_size
        half = rotary.rotary_dim // 2
        capacity = {
            "streams_a": (torch.bfloat16, batch * wide), "streams_b": (torch.bfloat16, batch * wide),
            "hidden_out": (torch.bfloat16, batch * config.hidden_size),
            "input_ids": (torch.int64, batch), "positions": (torch.int64, 3 * batch), "seq_lens": (torch.int32, batch),
            "req_pool_indices": (torch.int64, batch), "cache_indices": (torch.int32, batch),
            "out_cache_loc": (torch.int64, batch), "ple_rows": (torch.bfloat16, batch * config.ple_embed_dim),
            "ple_state_slots": (torch.int32, batch),
            "slot_table": (torch.int32, batch * width), "page_table": (torch.int32, batch * width // 64),
            "compressed_lengths": (torch.int32, batch), "last_positions": (torch.int32, batch),
            "sequence_lengths": (torch.int32, batch), "ring_slots": (torch.int64, batch),
            "write_locs": (torch.int64, batch), "group_ring": (torch.int64, batch * 4),
            "rope_cos": (torch.bfloat16, batch * half), "rope_sin": (torch.bfloat16, batch * half),
        }
        self.arena = {name: torch.zeros(size, dtype=dtype, device="hpu") for name, (dtype, size) in capacity.items()}
        torch.hpu.synchronize()

    def _view(self, name: str, shape: tuple) -> torch.Tensor:
        return self.arena[name][: torch.Size(shape).numel()].view(shape)

    def _program(self, batch: int, width: int):
        from sglang.srt.hardware_backend.hpu._native_moe import AotProgram

        key = (batch, width)
        if key in self.programs:
            return self.programs[key]
        config = self.model.config
        wide = config.hc_count * config.hidden_size
        half = self.static["mrope_select"].shape[0]
        b = {
            "input_ids": self._view("input_ids", (batch,)), "positions": self._view("positions", (3, batch)),
            "seq_lens": self._view("seq_lens", (batch,)), "req_pool_indices": self._view("req_pool_indices", (batch,)),
            "cache_indices": self._view("cache_indices", (batch,)), "out_cache_loc": self._view("out_cache_loc", (batch,)),
            "ple_rows": self._view("ple_rows", (batch, config.ple_embed_dim)),
            "ple_state_slots": self._view("ple_state_slots", (batch,)),
            "slot_table": self._view("slot_table", (batch, width)), "page_table": self._view("page_table", (batch, width // 64)),
            "compressed_lengths": self._view("compressed_lengths", (batch,)),
            "last_positions": self._view("last_positions", (batch,)),
            "sequence_lengths": self._view("sequence_lengths", (batch,)), "ring_slots": self._view("ring_slots", (batch,)),
            "write_locs": self._view("write_locs", (batch,)), "group_ring": self._view("group_ring", (batch, 4)),
            "rope_cos": self._view("rope_cos", (batch, 1, half)), "rope_sin": self._view("rope_sin", (batch, 1, half)),
            "hidden_out": self._view("hidden_out", (batch, config.hidden_size)),
        }
        streams = (self._view("streams_a", (batch, wide)), self._view("streams_b", (batch, wide)))
        head = AotProgram()
        kind, prefix, extra = self.layers[0]
        recipe = self.recipe("decode_head", batch, width)
        head.push(recipe, self.addresses(recipe, dict(b, streams_out=streams[1], **extra), prefix))
        rest = AotProgram()
        for index in range(1, len(self.layers)):
            kind, prefix, extra = self.layers[index]
            recipe = self.recipe(kind, batch, width if kind == "decode_qsa" else 0)
            io = {"streams_in": streams[index % 2], "streams_out": streams[(index + 1) % 2]}
            rest.push(recipe, self.addresses(recipe, dict(b, **io, **extra), prefix))
        final = self.recipe("final", batch)
        last = streams[len(self.layers) % 2]
        rest.push(final, self.addresses(final, dict(b, streams_in=last)))
        logger.info("Qwen4 AOT decode program %d x %d: %d + %d launches bound", batch, width, len(head), len(rest))
        if PROFILE:
            timed = _Timed()
            kind, prefix, extra = self.layers[0]
            recipe = self.recipe("decode_head", batch, width)
            timed.push("head", recipe, self.addresses(recipe, dict(b, streams_out=streams[1], **extra), prefix))
            head = timed
            timed = _Timed()
            for index in range(1, len(self.layers)):
                kind, prefix, extra = self.layers[index]
                recipe = self.recipe(kind, batch, width if kind == "decode_qsa" else 0)
                io = {"streams_in": streams[index % 2], "streams_out": streams[(index + 1) % 2]}
                timed.push(kind, recipe, self.addresses(recipe, dict(b, **io, **extra), prefix))
            timed.push("final", final, self.addresses(final, dict(b, streams_in=last)))
            rest = timed
        torch.hpu.synchronize()
        self.programs[key] = (head, rest, b, last, _address(b["ple_rows"]))
        return self.programs[key]

    def decode(self, input_ids: torch.Tensor, positions: torch.Tensor, forward_batch, seq_lens, seq_lens_cpu):
        """(hidden [B, H], streams [B, hc * H]) of a decode step."""
        from sglang.srt.layers.attention.qsa.glue import resolve_qsa_sparse_backend
        from sglang.srt.model_executor.forward_context import get_attn_backend
        from sglang.srt.models.qwen4_exp import (
            _finish_ple_decode_read,
            _ple_decode_state_indices,
            _start_ple_decode_read,
        )

        if not self.layers:
            self._setup()
        model = self.model
        backend = get_attn_backend()
        sparse = resolve_qsa_sparse_backend(backend)
        batch = int(input_ids.shape[0])
        if batch not in self.batches:
            raise RuntimeError(f"no Qwen4 AOT decode bucket for {batch} requests (buckets {self.batches})")
        # The narrowest compiled table holding the longest request. The backend's full width is the request table's,
        # the context plus a few columns no request reaches, so the recipes' widest table is the context itself.
        longest = int(seq_lens_cpu.max())
        width = next((w for w in self.widths if w >= longest), None)
        if width is None:
            raise RuntimeError(f"no Qwen4 AOT decode table holds a request of {longest} tokens (widths {self.widths})")
        head, rest, b, last, rows_address = self._program(batch, width)
        b["input_ids"].copy_(input_ids)
        b["positions"].copy_(positions if positions.dim() == 2 else positions.unsqueeze(0).expand(3, -1))
        b["seq_lens"].copy_(seq_lens)
        b["req_pool_indices"].copy_(forward_batch.req_pool_indices)
        b["cache_indices"].copy_(backend.linear_attn_backend.forward_metadata.mamba_cache_indices)
        b["out_cache_loc"].copy_(forward_batch.out_cache_loc)
        b["ple_state_slots"].copy_(
            _ple_decode_state_indices(forward_batch.req_pool_indices, forward_batch.out_cache_loc, self.mamba_mapping)
        )
        # The step's tokens leave for the host behind the previous step; the head runs while the host hashes them.
        ple_read = _start_ple_decode_read(input_ids, forward_batch)
        if PROFILE:
            head.launch(self.stream, self.workspace_address, f"decode head {batch} x {width}")
        else:
            head.launch(self.stream, self.workspace_address)
        ple_batch = _finish_ple_decode_read(
            ple_read, ngram_size=model.ple_ngram_size, ngram_eos_token_id=model.ple_ngram_eos_token_id
        )
        rows = self.ple_layer.ple.ple_embedding.decode_rows(ple_batch, b["ple_rows"])
        copies = [(rows.data_ptr(), rows_address, rows.numel() * rows.element_size())]
        if PROFILE:
            rest.launch(self.stream, self.workspace_address, f"decode rest {batch} x {width}", copies)
        else:
            rest.launch_after(self.stream, self.workspace_address, copies)
        return ple_batch, b["hidden_out"].clone(), last.clone()
