"""Expert-grouped prefill MoE on N256 planes: 1Cat's bucketed BF16 path (Gaudi DSV4.1, opt-in).

The served prefill runs the token-major ``expert_n256_moe_fp8`` operator over 16-row tiles, and every tile decodes
the weights of every expert it touches, so the cost grows with the rows (~440 us per row, SERVING_PERFORMANCE.md
345).  1Cat groups a prompt's routes by expert instead (``deepseek_v41_prefill_buckets.run_bucketed_prefill`` with
its column-interleaved bodies, ``deepseek_v41_prefill_columns``): each active expert's weights are decoded once to
BF16 and multiplied against all of its routes in one batched GEMM.  Measured alone (420) that is 12.7 ms a layer at
512 rows against 32.9 ms for the tiles, and no gain at 128.

``SGLANG_HPU_DSV41_PREFILL_GROUPED_ROWS=R`` takes this path for a prefill of at least ``R`` rows:

- the routes are bucketed by expert occupancy on the device (``prefill_buckets.device_bucketed_route_blocks``); the
  number of occupied blocks per bucket is read back once per layer, as 1Cat does, so only occupied groups run;
- each group of up to 24 experts runs one compiled body: gather its rows, decode W13 to BF16 in interleaved column
  order (``prefill_permuted_bf16``), batched GEMM, restore the columns, SwiGLU with the route weights, the BF16
  boundary of the C1 operator, W2, and a sparse write of each route's row (``prefill_route_write``);
- the six routes of each token are summed in their original order, and the W2 columns restored.

It is a Dynamo boundary: the enclosing prefill program breaks here and the bodies are their own compiled programs,
one per (rows, bucket) shape.  1Cat additionally replays the bodies as a native prepared plan; here they are called.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from sglang.srt.hardware_backend.hpu.dsv4.prefill_buckets import (
    _ROW_BUCKETS,
    device_bucketed_route_blocks,
    expert_bucket_width,
)

_QUANTUM = 64
_BODIES: dict = {}
_ROUTES: dict = {}
_REDUCES: dict = {}
_INDICES: dict = {}


def min_rows() -> int:
    from sglang.srt.environ import envs

    return envs.SGLANG_HPU_DSV41_PREFILL_GROUPED_ROWS.get()


def _restore_columns(value: torch.Tensor) -> torch.Tensor:
    """Undo the decoder's even/odd column separation within every 256-column tile."""
    return value.reshape(-1, 2, 128).transpose(1, 2).reshape(value.shape)


def _body(value, routing, slots, expert_ids, q13, q2, s13, s2, lookup, routed, indices):
    ops = torch.ops.custom_op
    local_slots = slots.index_select(0, indices.long())
    local_experts = expert_ids.index_select(1, indices.long())
    groups, rows = local_slots.shape
    safe = local_slots.clamp(min=0)
    selected = value.index_select(0, (safe // 6).reshape(-1)).reshape(groups, rows, value.shape[-1])
    weight13 = ops.custom_deepseek_v41_prefill_permuted_bf16_gaudi2(local_experts, q13, s13, lookup)
    projected = _restore_columns(torch.bmm(selected, weight13))
    width = projected.shape[-1] // 2
    gate = projected[..., :width].float().clamp(max=10.0)
    up = projected[..., width:].float().clamp(-10.0, 10.0)
    route = routing.reshape(-1).index_select(0, safe.reshape(-1)).reshape(groups, rows)
    route = route.masked_fill(local_slots < 0, 0)
    middle = (F.silu(gate) * up * route.unsqueeze(-1)).to(torch.bfloat16)
    middle = ops.custom_deepseek_v41_bf16_identity_gaudi2(middle.reshape(1, -1)).reshape(groups, rows, width)
    weight2 = ops.custom_deepseek_v41_prefill_permuted_bf16_gaudi2(local_experts, q2, s2, lookup)
    output = torch.bmm(middle, weight2).reshape(-1, value.shape[-1])
    # Columns stay interleaved in the route workspace until the six routes are reduced.
    return ops.custom_deepseek_v41_prefill_route_write_gaudi2(routed, output, local_slots.flatten().int())


def _reduce(value: torch.Tensor) -> torch.Tensor:
    total = value[:, 0].float()
    for index in range(1, value.shape[1]):
        total = total + value[:, index].float()
    return _restore_columns(total.to(torch.bfloat16))


def _compiled(cache: dict, key, function):
    program = cache.get(key)
    if program is None:
        program = cache[key] = torch.compile(function, backend="hpu_backend", fullgraph=True, dynamic=False)
    return program


def _group_indices(start: int, width: int, device) -> torch.Tensor:
    key = (start, width, device)
    indices = _INDICES.get(key)
    if indices is None:
        indices = _INDICES[key] = torch.arange(start, start + width, dtype=torch.int32, device=device)
    return indices


def paged_bucket(expert_ids, slots, pool, layer):
    """Admit this bucket's experts and return ``(slot ids, masked slots)``.

    The grouped path hands the operator **plane rows**, which in a pool are slot ids: with a 20-slot plane a global id up to
    383 reads past it (SERVING_PERFORMANCE.md 543-545).  So each bucket admits its own experts first - the bucket is a set of
    rows, so this is one page-in per expert rather than one per token tile - and an expert that still has no slot is masked out
    of the reduction by setting its ``slots`` entry negative, which is the mechanism ``_body`` already honours
    (``route.masked_fill(local_slots < 0, 0)``).
    """
    table = pool.slot_of[layer]
    pool.fetch(layer, expert_ids.reshape(-1).unique().tolist())
    remapped = table.index_select(0, expert_ids.reshape(-1).long()).reshape(expert_ids.shape)
    missing = remapped < 0
    masked = slots if not bool(missing.any()) else slots.masked_fill(missing, -1)
    return remapped.clamp(min=0).to(expert_ids.dtype), masked


@torch.compiler.disable
def grouped_moe(value: torch.Tensor, topk_ids: torch.Tensor, topk_weights: torch.Tensor, weights) -> torch.Tensor:
    """The routed-expert output for ``value`` [T, hidden] with top-6 ``topk_ids`` / ``topk_weights``."""
    from sglang.srt.hardware_backend.hpu.lazy import dynamo_tracing

    tokens, hidden = value.shape
    # With a pool the plane holds *slots*, so the routing must be bucketed over the checkpoint's experts, not the plane's
    # rows, and remapped per bucket (SERVING_PERFORMANCE.md 598).
    pool = getattr(weights, "pool", None)
    layer = getattr(weights, "pool_layer", None)
    experts = int(getattr(pool, "experts_per_layer", 0) or 0) or int(weights.q13.shape[0])
    ids = topk_ids.to(torch.int32).contiguous()
    routing = topk_weights.to(torch.float32).contiguous()
    value = value.contiguous()
    with dynamo_tracing():
        descriptors = _compiled(_ROUTES, (tokens, experts), device_bucketed_route_blocks)(ids, experts, _QUANTUM)
        active = [int(count) for count in descriptors[-1].cpu().tolist()]
        # One row per route plus the sentinel the sparse write sends padding to.
        routed = value.new_empty((ids.numel() + 1, hidden))
        for index, rows in enumerate(_ROW_BUCKETS):
            if not active[index]:
                continue
            width = expert_bucket_width(rows, _QUANTUM)
            expert_ids, slots = descriptors[index * 2 : index * 2 + 2]
            if pool is not None and layer is not None:
                expert_ids, slots = paged_bucket(expert_ids, slots, pool, layer)
            body = _compiled(_BODIES, (tokens, rows), _body)
            for start in range(0, active[index], width):
                body(
                    value, routing, slots, expert_ids,
                    weights.q13, weights.q2, weights.s13, weights.s2, weights.lookup,
                    routed, _group_indices(start, width, value.device),
                )
        return _compiled(_REDUCES, tokens, _reduce)(routed[:-1].reshape(tokens, ids.shape[1], hidden))
