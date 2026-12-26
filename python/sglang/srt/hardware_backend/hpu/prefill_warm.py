"""Compile every graph a Gaudi Qwen4 prefill can need before the server takes traffic.

A prefill's graphs come from a fixed set (``prefill_buckets``): per bucket of rows, the layers' token-wise parts
(``hpu_prefill_project`` / ``hpu_prefill_output``, the indexer's ``hpu_prefill_compressed``, ``hpu_final_mix``) and the
GDN core (``gdn.prefill``, one sequence); the QSA attention's dense form per bucket of rows and keys, its selection per
block of rows and power of two of compressed keys up to the context, and its gather block. :func:`warm` calls each once
on zero tensors of those shapes (the pools are read, never written), so the first request of a shape pays nothing;
with the profile's recipe cache on disk a later boot reloads the compiled recipes instead of compiling them again.

A forward of several sequences compiles its GDN core on first use (its layout depends on the count), as does a forward
past the largest bucket.
"""

from __future__ import annotations

import logging
import time

import torch

logger = logging.getLogger(__name__)


def warm(model, model_runner) -> None:
    from sglang.srt.hardware_backend.hpu import gdn
    from sglang.srt.hardware_backend.hpu.attention import qsa_backend
    from sglang.srt.hardware_backend.hpu.prefill_buckets import warm_buckets
    from sglang.srt.layers.attention.qsa.glue import resolve_qsa_sparse_backend
    from sglang.srt.models.qwen4_exp import Qwen4ExpAttentionDecoderLayer, Qwen4ExpLinearDecoderLayer

    from sglang.srt.hardware_backend.hpu.dsv4.capture import resolve_fused_dispatch

    started = time.time()
    # Every fused op's dispatch resolved now: one resolved inside a traced part is a graph break there, and its later
    # resolution (the decode program's, ``resolve_fused_dispatch``) fails the part's guards - a recompile per bucket.
    resolve_fused_dispatch(model)
    server_args = model_runner.server_args
    max_rows = max(server_args.chunked_prefill_size or 0, 1)
    buckets = warm_buckets(max_rows)
    device = next(model.parameters()).device
    layers = [layer for layer in model.layers if hasattr(layer, "hpu_prefill_project")]
    linear = [layer for layer in layers if isinstance(layer, Qwen4ExpLinearDecoderLayer)]
    attention = next(layer for layer in layers if isinstance(layer, Qwen4ExpAttentionDecoderLayer))
    wide = model.hc_count * model.hidden_size
    # The first layer's input is the embedding, the others' the streams: two shapes of the same graph.
    gdn_inputs = [linear[0], next(layer for layer in linear if layer is not layers[0])]
    sparse = resolve_qsa_sparse_backend(model_runner.attn_backend)
    pool = sparse.token_to_kv_pool
    k_cache = pool.get_key_buffer(attention.attn.layer_id)
    v_cache = pool.get_value_buffer(attention.attn.layer_id)
    compressed = pool.get_qsa_compressed_k_buffer(attention.layer_id)
    scales = qsa_backend._kv_scales(attention.attn)
    scaling = attention.attn.scaling * scales["k_scale"]
    linear_attn = linear[0].linear_attn.attn
    width = int(sparse.req_to_token.shape[1])
    table = torch.zeros(width, dtype=torch.int32, device=device)
    # The forward's positions as the model receives them: [3, T] for multimodal RoPE.
    mrope = bool(getattr(attention.rotary_emb, "mrope_section", None))
    graphs = 0
    with torch.no_grad():
        for rows in buckets:
            zeros = lambda *shape, dtype=torch.bfloat16: torch.zeros(*shape, dtype=dtype, device=device)  # noqa: E731
            positions = zeros(3, rows, dtype=torch.long) if mrope else zeros(rows, dtype=torch.long)
            row_positions = zeros(rows, dtype=torch.long)
            for layer in gdn_inputs:
                hyper = zeros(rows, model.hidden_size if layer is layers[0] else wide)
                mixed_qkv, z, b, a, residual = layer.hpu_prefill_project(hyper)
                core = zeros(rows, *z.shape[1:])
            layer.hpu_prefill_output(core, z, residual)
            # The GDN core of one sequence of each bucket's rows, with and without the prefix cache's snapshot
            # (``track_chunk_idx``, int32 a sequence, -1: none).
            for track in (None, torch.full((1,), -1, dtype=torch.int32, device=device)):
                gdn.prefill(
                    mixed_qkv, a, b, conv_weights=linear_attn.conv_weights, conv_bias=linear_attn.bias,
                    activation=linear_attn.activation, A_log=linear_attn.A_log, dt_bias=linear_attn.dt_bias,
                    conv_states=zeros(1, linear_attn.conv_weights.shape[1] - 1, mixed_qkv.shape[1]),
                    ssm_states=zeros(1, *z.shape[1:], linear_attn.head_k_dim, dtype=torch.float32),
                    cache_indices=zeros(1, dtype=torch.int32), seq_lens_cpu=[rows],
                    has_initial_state=zeros(1, dtype=torch.bool), split=(linear_attn.q_dim, linear_attn.k_dim,
                    linear_attn.v_dim), heads=(linear_attn.num_q_heads, linear_attn.num_k_heads,
                    linear_attn.num_v_heads), track_chunks=track,
                )
            q, k, v, gate, index_q, token_k, residual = attention.hpu_prefill_project(positions, zeros(rows, wide))
            attention.indexer.hpu_prefill_compressed(
                token_k, zeros(rows, 3, dtype=torch.long),
                zeros(rows // attention.indexer.compress_ratio + 64, dtype=torch.long),
            )
            attention.hpu_prefill_output(zeros(rows, q.shape[-1]), gate, residual)
            model.hpu_final_mix(zeros(rows, wide))
            graphs += 10
            # Attention: dense causal (contexts the selection covers whole), dense with a selection, the selection.
            q = q.reshape(rows, attention.attn.tp_q_head_num, -1)
            for keys in qsa_backend._DENSE_KEY_BUCKETS:
                for selected in (None, zeros(rows, 4 * attention.indexer.block_topk + 3, dtype=torch.int32)):
                    if selected is None and keys > 4096:
                        continue
                    qsa_backend._compiled_dense()(
                        q, k_cache, v_cache, table[:keys].long(), row_positions, torch.tensor(keys, device=device),
                        selected, scaling=scaling, v_scale=scales["v_scale"],
                    )
                    graphs += 1
            graphs += _warm_selection(sparse, index_q, compressed, table, row_positions, width, rows)
        q = zeros(qsa_backend._ROW_BLOCK, attention.attn.tp_q_head_num, attention.attn.qk_head_dim)
        qsa_backend._compiled_sparse()(
            q, k_cache, v_cache, zeros(qsa_backend._ROW_BLOCK, 4 * attention.indexer.block_topk + 3, dtype=torch.int32),
            kv_heads=attention.attn.tp_k_head_num, scaling=scaling, v_scale=scales["v_scale"],
        )
    torch.hpu.synchronize()
    logger.info(
        f"Qwen4 prefill warm-up: {graphs + 1} graphs for rows {buckets} in {time.time() - started:.0f} s"
    )


def _warm_selection(sparse, index_q, compressed, table, positions, width: int, rows: int) -> int:
    """The selection's graphs for a request's rows in this bucket (``HPUQwenSparseAttnBackend._select_rows``): each
    power of two of compressed keys a request up to the table's width scores against, in the row blocks
    ``_select_blocks`` cuts; with the identity table while the context can be dense (at most DENSE_MAX_CONTEXT
    tokens) and the request's cache rows once it can be past it."""
    from sglang.srt.hardware_backend.hpu.attention import qsa_backend

    count = 0
    block_topk = sparse.token_to_kv_pool.qsa_block_topk
    largest = qsa_backend._select_keys(width // 4)
    dense_largest = qsa_backend._select_keys(qsa_backend.DENSE_MAX_CONTEXT // 4)
    keys = qsa_backend._MIN_SCORE_KEYS
    while keys <= largest:
        tables = []
        if keys <= dense_largest:
            tables.append(qsa_backend._identity_table(index_q.device))
        if keys >= dense_largest:
            tables.append(table.view(1, -1))
        for block in sorted(set(qsa_backend._select_blocks(rows, keys, index_q.shape[1]))):
            for slot_table in tables:
                qsa_backend._compiled_select()(
                    index_q[:block], compressed, table, torch.tensor(1, device=index_q.device), positions[:block],
                    slot_table, keys=keys, block_topk=block_topk,
                )
                count += 1
        keys *= 2
    return count
