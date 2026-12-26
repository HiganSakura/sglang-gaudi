"""Gated DeltaNet on HPU: gating, causal conv1d (prefill and decode), the chunked prefill rule and the recurrent decode step.

Plain PyTorch, so the matrix work lands on the MME; the semantics are the Triton kernels' (``fla`` / ``causal_conv1d_triton``):
the state pool is ``[slots, HV, V, K]`` FP32 (VK), the conv state ``[slots, dim, W - 1]`` with the newest column last, Q/K
are L2-normalised (eps 1e-6) and Q is scaled by ``K ** -0.5``. The chunked rule follows 1Cat's Gaudi port
(1Cat-vLLM-Gaudi ``vllm_gaudi/ops/hpu_gdn_pytorch.py``): the WY form with a matmul-only unit-lower inverse, every chunk of
every sequence at once, then the chunks in order with all sequences together. Sequences are laid out ``[B, chunks, C]``;
padding tokens carry zero k, v, beta and gate, so they leave the state as it was.
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F

CHUNK = 64
# Diagonal blocks of the unit-lower inverse at or below this size use the nilpotent-series refinement (exact after
# log2(n) steps); larger ones split in two. From 1Cat's tactic for Qwen3.8 (recursive solver base 16).
_INVERSE_BASE = 16


def gdn_gating(
    A_log: torch.Tensor, a: torch.Tensor, b: torch.Tensor, dt_bias: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """``g = -exp(A_log) * softplus(a + dt_bias)`` (threshold 20) as ``[1, T, HV]`` FP32, ``beta = sigmoid(b)`` in b's dtype."""
    x = a.float() + dt_bias.float()
    g = -torch.exp(A_log.float()) * F.softplus(x, beta=1.0, threshold=20.0)
    return g.unsqueeze(0), torch.sigmoid(b.float()).to(b.dtype).unsqueeze(0)


def _activate(out: torch.Tensor, activation: Optional[str]) -> torch.Tensor:
    if activation in ("silu", "swish"):
        return F.silu(out)
    if activation is not None:
        raise NotImplementedError(f"causal conv1d activation {activation!r}")
    return out


def causal_conv1d_update(
    x: torch.Tensor,
    conv_state: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    activation: Optional[str] = None,
    conv_state_indices: Optional[torch.Tensor] = None,
    **kwargs,
) -> torch.Tensor:
    """One token a sequence: ``x`` [B, dim]; ``conv_state`` [slots, W - 1, dim] (taps-major) is read and shifted at
    ``conv_state_indices``; ``weight`` [dim, W]. Speculative verify: ``x`` [B, dim, n] and the window after each of
    the n tokens stored to ``intermediate_conv_window[intermediate_state_indices[b], t]``."""
    if x.dim() == 3:
        return _conv_verify(x, conv_state, weight, bias, activation, conv_state_indices, **kwargs)
    if x.dim() != 2:
        raise NotImplementedError("HPU causal conv1d update takes [B, dim], or [B, dim, n] for verify")
    unused = [name for name, value in kwargs.items() if value is not None]
    if unused:
        raise NotImplementedError(f"HPU causal conv1d update does not support {unused}")
    index = conv_state_indices.long()
    window = torch.cat([conv_state.index_select(0, index), x.unsqueeze(1).to(conv_state.dtype)], dim=1)
    out = (window.float() * weight.float().t()).sum(1)
    if bias is not None:
        out = out + bias.float()
    conv_state.index_copy_(0, index, window[:, 1:])
    return _activate(out, activation).to(x.dtype)


def _conv_verify(x, conv_state, weight, bias, activation, conv_state_indices, *, intermediate_conv_window=None,
                 intermediate_state_indices=None, retrieve_next_token=None, retrieve_next_sibling=None,
                 retrieve_parent_token=None) -> torch.Tensor:
    """Chain verify: n tokens a sequence through the conv, each step's window kept (the pool slot advances by all n,
    as the CUDA kernel does; the commit after acceptance rolls it back to the accepted step's window)."""
    if retrieve_parent_token is not None or intermediate_conv_window is None:
        raise NotImplementedError("HPU conv verify runs chains with per-step windows")
    index = conv_state_indices.long()
    rows = intermediate_state_indices.long()
    steps = x.shape[2]
    history = conv_state.index_select(0, index)  # [B, W - 1, dim]
    flat = intermediate_conv_window.view(-1, *intermediate_conv_window.shape[2:])  # [spec * n, W - 1, dim]
    outs = []
    for t in range(steps):
        window = torch.cat([history, x[:, :, t].unsqueeze(1).to(conv_state.dtype)], dim=1)
        out = (window.float() * weight.float().t()).sum(1)
        if bias is not None:
            out = out + bias.float()
        outs.append(_activate(out, activation).to(x.dtype))
        history = window[:, 1:]
        flat.index_copy_(0, rows * steps + t, history)
    conv_state.index_copy_(0, index, history)
    return torch.stack(outs, dim=2)


def verify_steps(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    *,
    ssm_states: torch.Tensor,
    cache_indices: torch.Tensor,
    intermediate_states: torch.Tensor,
    intermediate_indices: torch.Tensor,
    steps: int,
    scale: float,
) -> torch.Tensor:
    """Chain verify of the gated delta rule: ``steps`` tokens a sequence from its pool state, the state after each
    token stored to ``intermediate_states[intermediate_indices[b], t]``; the pool is left as it was (the commit after
    acceptance writes the accepted step). q/k [B * steps, H, K], v [B * steps, HV, V], g/beta [B * steps, HV]."""
    batch = cache_indices.numel()
    repeat = v.shape[1] // q.shape[1]
    view = lambda x: x.reshape(batch, steps, *x.shape[1:])
    q, k, v, g, beta = view(q), view(k), view(v), view(g), view(beta)
    rows = intermediate_indices.long()
    flat = intermediate_states.view(-1, *intermediate_states.shape[2:])  # [spec * steps, HV, V, K]
    state = ssm_states.index_select(0, cache_indices.long()).float()  # [B, HV, V, K]
    outs = []
    for t in range(steps):
        qt = _l2norm(q[:, t].float()).repeat_interleave(repeat, dim=1) * scale
        kt = _l2norm(k[:, t].float()).repeat_interleave(repeat, dim=1)
        state = state * torch.exp(g[:, t].float())[..., None, None]
        delta = (v[:, t].float() - _bmm(state, kt.unsqueeze(-1)).squeeze(-1)) * beta[:, t].float().unsqueeze(-1)
        state = state + delta.unsqueeze(-1) * kt.unsqueeze(-2)
        flat.index_copy_(0, rows * steps + t, state.to(intermediate_states.dtype))
        outs.append(_bmm(state, qt.unsqueeze(-1)).squeeze(-1).to(v.dtype))
    return torch.stack(outs, dim=1).reshape(batch * steps, *v.shape[2:])


def _conv_prefill_layout(lengths: np.ndarray, width: int, rows: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Rows of ``cat(history [B * (W - 1)], tokens [rows])`` each tap reads ([rows, W]; the token rows past the real T
    are padding, whose taps read row 0) and each sequence's new state holds."""
    history = width - 1
    batch = lengths.shape[0]
    starts = np.concatenate([[0], np.cumsum(lengths)[:-1]])
    seq = np.repeat(np.arange(batch), lengths)
    position = np.arange(int(lengths.sum())) - np.repeat(starts, lengths)
    source = position[:, None] - (history - np.arange(width))[None, :]
    taps = np.where(
        source >= 0,
        batch * history + np.repeat(starts, lengths)[:, None] + source,
        seq[:, None] * history + history + source,
    )
    tail = lengths[:, None] - history + np.arange(history)[None, :]
    state = np.where(
        tail >= 0,
        batch * history + starts[:, None] + tail,
        np.arange(batch)[:, None] * history + history + tail,
    )
    if rows > taps.shape[0]:
        taps = np.concatenate([taps, np.zeros((rows - taps.shape[0], width), dtype=taps.dtype)])
    return taps, state


# The last layout built of each kind: every GDN layer of one forward has the same sequence lengths, so a forward
# builds and copies it once instead of once a layer.
_LAYOUTS: dict = {}


def _device_layout(kind: str, seq_lens_cpu: Sequence[int], size: int, device: torch.device) -> tuple:
    """The forward's layout of ``kind``, for its token count padded to a bucket (``prefill_buckets.bucket_rows``):
    the compiled cores see one shape a bucket, not one a token count."""
    key = (tuple(int(n) for n in seq_lens_cpu), size, device)
    cached = _LAYOUTS.get(kind)
    if cached is not None and cached[0] == key:
        return cached[1]
    from sglang.srt.hardware_backend.hpu.prefill_buckets import bucket_rows

    lengths = np.asarray(key[0], dtype=np.int64)
    rows = bucket_rows(int(lengths.sum()))
    if kind == "conv":
        built = tuple(
            torch.from_numpy(a).to(device, non_blocking=True) for a in _conv_prefill_layout(lengths, size, rows)
        ) + (rows,)
    else:
        gather, scatter, padded = _chunk_layout(lengths, size, rows)
        built = (torch.from_numpy(gather).to(device, non_blocking=True),
                 torch.from_numpy(scatter).to(device, non_blocking=True), padded)
    _LAYOUTS[kind] = (key, built)
    return built


def causal_conv1d_fn(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    conv_states: torch.Tensor,
    query_start_loc: torch.Tensor,
    seq_lens_cpu: Sequence[int],
    cache_indices: torch.Tensor,
    has_initial_state: torch.Tensor,
    activation: Optional[str] = "silu",
    **kwargs,
) -> torch.Tensor:
    """Varlen prefill: ``x`` [dim, T]; returns [dim, T] and writes each sequence's last W - 1 inputs to its conv state."""
    unused = [name for name, value in kwargs.items() if value is not None]
    if unused:
        raise NotImplementedError(f"HPU causal conv1d prefill does not support {unused}")
    index = cache_indices.long()
    taps, state, rows = _device_layout("conv", seq_lens_cpu, weight.shape[1], x.device)
    tokens = x.shape[1]
    out, new_state = _conv_core(
        F.pad(x, (0, rows - tokens)), conv_states.index_select(0, index), has_initial_state, weight, bias, taps, state,
        activation=activation,
    )
    # Eager: written inside the graph through the pool's view, the write measured slower (prefill 1734 vs 2448 tok/s).
    conv_states.index_copy_(0, index, new_state)
    return out[:, :tokens]


def _conv_core_eager(x, history, has_initial_state, weight, bias, taps, state, *, activation):
    """The conv prefill's math: returns ([dim, T] output, [B, W - 1, dim] new states)."""
    width = weight.shape[1]
    history = history * has_initial_state.to(history.dtype)[:, None, None]
    rows = torch.cat([history.reshape(-1, x.shape[0]), x.transpose(0, 1).to(history.dtype)], dim=0)
    w = weight.float()
    out = rows.index_select(0, taps[:, 0]).float() * w[:, 0]
    for tap in range(1, width):
        out = out + rows.index_select(0, taps[:, tap]).float() * w[:, tap]
    if bias is not None:
        out = out + bias.float()
    new_state = rows.index_select(0, state.reshape(-1)).view(history.shape[0], width - 1, -1)
    return _activate(out, activation).to(x.dtype).transpose(0, 1), new_state


def _l2norm(x: torch.Tensor) -> torch.Tensor:
    return x * torch.rsqrt((x * x).sum(-1, keepdim=True) + 1e-6)


def _bmm(lhs: torch.Tensor, rhs: torch.Tensor) -> torch.Tensor:
    return torch.matmul(lhs, rhs)


def unit_lower_inverse(lower: torch.Tensor) -> torch.Tensor:
    """``(I + L)^-1`` for ``lower = I + L`` with L strictly lower ([N, n, n], n a power-of-two multiple of 16)."""
    n = lower.shape[-1]
    if n <= _INVERSE_BASE:
        eye = torch.eye(n, dtype=lower.dtype, device=lower.device)
        strict = torch.tril(torch.ones(n, n, dtype=lower.dtype, device=lower.device), diagonal=-1)
        inverse = 2 * eye - lower
        for _ in range((n - 1).bit_length() - 1):
            inverse = inverse - _bmm(inverse, _bmm(lower, inverse) * strict)
        return inverse
    half = n // 2
    batch = lower.shape[0]
    diagonal = unit_lower_inverse(torch.cat([lower[:, :half, :half], lower[:, half:, half:]], dim=0))
    top, bottom = diagonal[:batch], diagonal[batch:]
    corner = -_bmm(_bmm(bottom, lower[:, half:, :half]), top)
    upper = torch.cat([top, torch.zeros_like(top)], dim=-1)
    return torch.cat([upper, torch.cat([corner, bottom], dim=-1)], dim=-2)


def _chunk_layout(lengths: np.ndarray, chunk: int, rows: int = 0) -> tuple[np.ndarray, np.ndarray, int]:
    """Token row for every ``[B, padded]`` position (``rows``, the zero row past the forward's ``rows`` token rows,
    past a sequence's end) and every token row's padded position (the padding rows past the real T: position 0, their
    outputs dropped). ``padded`` is the longest sequence rounded up to a bucket of whole chunks: zero chunks leave a
    state as it was, and the chunk loop then has one length a bucket."""
    from sglang.srt.hardware_backend.hpu.prefill_buckets import bucket_rows

    total = int(lengths.sum())
    rows = max(rows, total)
    longest = max(chunk, int(lengths.max(initial=0)))
    padded = -(-bucket_rows(longest) // chunk) * chunk
    starts = np.concatenate([[0], np.cumsum(lengths)[:-1]])
    position = np.arange(padded)[None, :]
    gather = np.where(position < lengths[:, None], starts[:, None] + position, rows)
    scatter = (np.repeat(np.arange(lengths.shape[0]), lengths) * padded + np.arange(total) - np.repeat(starts, lengths))
    scatter = np.concatenate([scatter, np.zeros(rows - total, dtype=scatter.dtype)])
    return gather.reshape(-1), scatter, padded


def chunk_gated_delta_rule(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    *,
    ssm_states: torch.Tensor,
    cache_indices: torch.Tensor,
    seq_lens_cpu: Sequence[int],
    has_initial_state: torch.Tensor,
    scale: Optional[float] = None,
    track_chunks: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """Varlen prefill over ``q``/``k`` [1, T, H, K], ``v`` [1, T, HV, V], ``g``/``beta`` [1, T, HV].

    Starts a sequence from its slot of ``ssm_states`` where ``has_initial_state`` [B] is set, else from zero (a new
    request's slot is not cleared on HPU), and writes the final state back. Returns ([1, T, HV, V] output, None, and
    with ``track_chunks`` [B] the state of each sequence at the start of its chunk ``track_chunks[b]`` (after that many
    ``CHUNK``-token chunks of this forward; -1: none, zeros) as [B, HV, V, K] FP32, the prefix cache's snapshot).
    """
    _, total, heads, dim_k = q.shape
    value_heads, dim_v = v.shape[2], v.shape[3]
    if value_heads % heads:
        raise ValueError(f"{value_heads} value heads do not group {heads} query/key heads")
    if scale is None:
        scale = dim_k**-0.5
    gather, scatter, padded = _device_layout("chunk", seq_lens_cpu, CHUNK, q.device)
    index = cache_indices.long()
    initial = ssm_states.index_select(0, index) * has_initial_state.to(ssm_states.dtype)[:, None, None, None]
    # The token rows padded to the layout's bucket (zero q/k/v/g/beta; their outputs are dropped).
    pad = scatter.shape[0] - total
    q, k, v, g, beta = (F.pad(t, (0, 0) * (t.dim() - 2) + (0, pad)) for t in (q, k, v, g, beta))
    out, state, snapshot = _chunk_core(
        q, k, v, g, beta, gather, scatter, initial, track_chunks,
        batch=len(seq_lens_cpu), chunks=padded // CHUNK, scale=scale,
    )
    out = out[:, :total]
    # Eager: written inside the graph through the pool's view, the write measured slower (see causal_conv1d_fn).
    ssm_states.index_copy_(0, index, state.to(ssm_states.dtype))
    return out, None, snapshot


def _chunk_core_eager(
    q, k, v, g, beta, gather, scatter, initial_state, track_chunks, *, batch: int, chunks: int, scale: float
):
    """The chunked rule's math over the padded layout: returns ([1, T, HV, V] output, [B, HV, V, K] final states,
    [B, HV, V, K] states at the start of chunk ``track_chunks[b]`` or None without ``track_chunks``)."""
    value_heads, dim_v = v.shape[2], v.shape[3]
    heads = q.shape[2]
    padded = chunks * CHUNK

    def blocks(x: torch.Tensor) -> torch.Tensor:
        """[1, T, heads, ...] -> [B, heads, chunks, C, ...] FP32, zero past each sequence."""
        x = x[0].float()
        x = torch.cat([x, x.new_zeros((1,) + x.shape[1:])], dim=0).index_select(0, gather)
        x = x.view((batch, chunks, CHUNK) + x.shape[1:])
        return x.permute((0, 3, 1, 2) + tuple(range(4, x.dim())))

    repeat = value_heads // heads
    qc = blocks(_l2norm(q.float())).repeat_interleave(repeat, dim=1) * scale
    kc = blocks(_l2norm(k.float())).repeat_interleave(repeat, dim=1)
    vc = blocks(v)
    gc = torch.cumsum(blocks(g), dim=-1)
    bc = blocks(beta)

    lower_incl = torch.tril(torch.ones(CHUNK, CHUNK, dtype=torch.bool, device=q.device))
    decay = torch.exp(torch.where(lower_incl, gc.unsqueeze(-1) - gc.unsqueeze(-2), -torch.inf))
    strict = decay * torch.tril(torch.ones(CHUNK, CHUNK, dtype=decay.dtype, device=q.device), diagonal=-1)
    kb = kc * bc.unsqueeze(-1)
    lower = torch.eye(CHUNK, dtype=decay.dtype, device=q.device) + _bmm(kb, kc.transpose(-1, -2)) * strict
    inverse = unit_lower_inverse(lower.reshape(-1, CHUNK, CHUNK)).view(lower.shape)
    u = _bmm(inverse, vc * bc.unsqueeze(-1))
    w = _bmm(inverse, kb * torch.exp(gc).unsqueeze(-1))
    local = _bmm(qc, kc.transpose(-1, -2)) * decay
    q_decayed = qc * torch.exp(gc).unsqueeze(-1)
    k_decayed = (kc * torch.exp(gc[..., -1:] - gc).unsqueeze(-1)).transpose(-1, -2)
    chunk_decay = torch.exp(gc[..., -1]).unsqueeze(-1).unsqueeze(-1)

    state = initial_state.float().transpose(-1, -2)  # [B, HV, K, V]
    snapshot = None if track_chunks is None else torch.zeros_like(state)
    outputs = []
    for c in range(chunks):
        if snapshot is not None:
            snapshot = torch.where((track_chunks == c).view(-1, 1, 1, 1), state, snapshot)
        v_new = u[:, :, c] - _bmm(w[:, :, c], state)
        outputs.append(_bmm(q_decayed[:, :, c], state) + _bmm(local[:, :, c], v_new))
        state = state * chunk_decay[:, :, c] + _bmm(k_decayed[:, :, c], v_new)

    out = torch.stack(outputs, dim=2).reshape(batch, value_heads, padded, dim_v).transpose(1, 2)
    out = out.reshape(batch * padded, value_heads, dim_v).index_select(0, scatter)
    if snapshot is not None:
        snapshot = snapshot.transpose(-1, -2)
    return out.to(q.dtype).unsqueeze(0), state.transpose(-1, -2), snapshot


def prefill(
    mixed_qkv: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    conv_weights: torch.Tensor,
    conv_bias: Optional[torch.Tensor],
    activation: Optional[str],
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    conv_states: torch.Tensor,
    ssm_states: torch.Tensor,
    cache_indices: torch.Tensor,
    seq_lens_cpu: Sequence[int],
    has_initial_state: torch.Tensor,
    split: tuple[int, int, int],
    heads: tuple[int, int, int],
    track_chunks: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    """A varlen prefill's whole GDN core as one compiled graph a bucket of rows (``prefill_buckets``): the causal
    conv (``causal_conv1d_fn``), the q/k/v split, the gating (``gdn_gating``) and the chunked rule
    (``chunk_gated_delta_rule``), with only the pools' reads and writes outside it. ``mixed_qkv`` [T, q + k + v dims]
    (``split``), ``a``/``b`` [T, HV]; ``heads`` (q, k, v heads). Returns ([1, T, HV, V], the ``track_chunks``
    snapshots or None) and writes each sequence's conv window and state back.

    Several sequences run one at a time, each its own bucket of rows: a forward's graphs then depend on its
    sequences' lengths alone, never on how many share it (``prefill_warm`` compiles every one)."""
    if len(seq_lens_cpu) > 1:
        outputs, snapshots, first = [], [], 0
        for sequence, length in enumerate(seq_lens_cpu):
            length = int(length)
            one = slice(sequence, sequence + 1)
            out, snapshot = prefill(
                mixed_qkv[first : first + length], a[first : first + length], b[first : first + length],
                conv_weights=conv_weights, conv_bias=conv_bias, activation=activation, A_log=A_log, dt_bias=dt_bias,
                conv_states=conv_states, ssm_states=ssm_states, cache_indices=cache_indices[one],
                seq_lens_cpu=[length], has_initial_state=has_initial_state[one], split=split, heads=heads,
                track_chunks=None if track_chunks is None else track_chunks[one],
            )
            outputs.append(out)
            snapshots.append(snapshot)
            first += length
        out = torch.cat(outputs, dim=1)
        return out, None if track_chunks is None else torch.cat(snapshots)
    tokens = mixed_qkv.shape[0]
    index = cache_indices.long()
    taps, state, rows = _device_layout("conv", seq_lens_cpu, conv_weights.shape[1], mixed_qkv.device)
    gather, scatter, padded = _device_layout("chunk", seq_lens_cpu, CHUNK, mixed_qkv.device)
    initial = ssm_states.index_select(0, index)
    out, new_conv, new_state, snapshot = _prefill_core(
        F.pad(mixed_qkv, (0, 0, 0, rows - tokens)), F.pad(a, (0, 0, 0, rows - tokens)),
        F.pad(b, (0, 0, 0, rows - tokens)), conv_states.index_select(0, index), initial, has_initial_state,
        conv_weights, conv_bias, A_log, dt_bias, taps, state, gather, scatter, track_chunks,
        activation=activation, split=split, heads=heads, batch=len(seq_lens_cpu), chunks=padded // CHUNK,
    )
    # Eager: written inside the graph through the pool's view, the write measured slower (see causal_conv1d_fn).
    conv_states.index_copy_(0, index, new_conv)
    ssm_states.index_copy_(0, index, new_state.to(ssm_states.dtype))
    return out[:, :tokens], snapshot


def _prefill_core_eager(
    mixed_qkv, a, b, conv_history, initial_state, has_initial_state, conv_weights, conv_bias, A_log, dt_bias, taps,
    state, gather, scatter, track_chunks, *, activation, split, heads, batch: int, chunks: int,
):
    rows = mixed_qkv.shape[0]
    conv_out, new_conv = _conv_core_eager(
        mixed_qkv.transpose(0, 1), conv_history, has_initial_state, conv_weights, conv_bias, taps, state,
        activation=activation,
    )
    query, key, value = torch.split(conv_out.transpose(0, 1), list(split), dim=-1)
    q_heads, k_heads, v_heads = heads
    query = query.reshape(1, rows, q_heads, -1)
    key = key.reshape(1, rows, k_heads, -1)
    value = value.reshape(1, rows, v_heads, -1)
    g, beta = gdn_gating(A_log, a, b, dt_bias)
    initial = initial_state * has_initial_state.to(initial_state.dtype)[:, None, None, None]
    out, new_state, snapshot = _chunk_core_eager(
        query, key, value, g, beta, gather, scatter, initial, track_chunks,
        batch=batch, chunks=chunks, scale=query.shape[-1] ** -0.5,
    )
    return out, new_conv, new_state, snapshot


def _compiled(fn):
    """``fn`` compiled for tensors on a Gaudi card (static shapes; the eager frontend only), else ``fn`` itself."""
    from sglang.srt.utils import is_hpu

    if is_hpu():
        from sglang.srt.hardware_backend.hpu.regional_compile import compiles

        if compiles():
            compiled = torch.compile(fn, backend="hpu_backend", dynamic=False)

            def on_device(x, *args, **kwargs):
                # Host tensors on a Gaudi host (a CPU reference run of the same model) take the plain function.
                return (compiled if x.device.type == "hpu" else fn)(x, *args, **kwargs)

            return on_device
    return fn


_conv_core = _compiled(_conv_core_eager)
_chunk_core = _compiled(_chunk_core_eager)
_prefill_core = _compiled(_prefill_core_eager)


def recurrent_step(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    *,
    ssm_states: torch.Tensor,
    cache_indices: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    """One token a sequence: ``q``/``k`` [B, H, K], ``v`` [B, HV, V], ``g``/``beta`` [B, HV]; returns [B, HV, V]."""
    repeat = v.shape[1] // q.shape[1]
    q = _l2norm(q.float()).repeat_interleave(repeat, dim=1) * scale
    k = _l2norm(k.float()).repeat_interleave(repeat, dim=1)
    index = cache_indices.long()
    state = ssm_states.index_select(0, index).float() * torch.exp(g.float())[..., None, None]  # [B, HV, V, K]
    delta = (v.float() - _bmm(state, k.unsqueeze(-1)).squeeze(-1)) * beta.float().unsqueeze(-1)
    state = state + delta.unsqueeze(-1) * k.unsqueeze(-2)
    ssm_states.index_copy_(0, index, state.to(ssm_states.dtype))
    return _bmm(state, q.unsqueeze(-1)).squeeze(-1).to(v.dtype)
