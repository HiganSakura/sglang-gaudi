from typing import Optional

import torch
import torch.nn.functional as F

from sglang.srt.hardware_backend.hpu import gdn, gdn_native
from sglang.srt.layers.attention.linear.kernels.kernel_backend import (
    LinearAttnKernelBase,
)


class HPUGDNKernel(LinearAttnKernelBase):
    """GDN on Gaudi: decode through ``decode_step`` (one compiled graph a layer with the native recurrent kernel;
    the GDN backend calls it directly), prefill through ``hpu.gdn``."""

    supports_packed_decode: bool = False
    # Prefix caching (extra_buffer): extend returns the state at the start of a row's ``track_chunk_idx`` chunk.
    snapshots_track_state: bool = True

    def __init__(self):
        from sglang.srt.hardware_backend.hpu.regional_compile import compiles

        # The native op module is built on the PT2 (eager/compile) plugin; the lazy frontend, which captures the step
        # in an HPU graph, runs the PyTorch step until the op has a lazy-API build.
        if compiles():
            gdn_native.load()
            self.decode_step = _DecodeStep()
        else:
            self.decode_step = _decode_step_torch

    def decode(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        *,
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
        ssm_states: torch.Tensor,
        cache_indices: torch.Tensor,
        query_start_loc: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        g, beta = gdn.gdn_gating(A_log, a, b, dt_bias)
        out = gdn.recurrent_step(
            q[0],
            k[0],
            v[0],
            g[0],
            beta[0],
            ssm_states=ssm_states,
            cache_indices=cache_indices,
            scale=q.shape[-1] ** -0.5,
        )
        return out.unsqueeze(0)

    def target_verify(
        self,
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        *,
        ssm_states: torch.Tensor,
        cache_indices: torch.Tensor,
        query_start_loc: torch.Tensor,
        intermediate_states_buffer: torch.Tensor,
        intermediate_state_indices: torch.Tensor,
        cache_steps: int,
        retrieve_parent_token,
        **kwargs,
    ) -> torch.Tensor:
        """Speculative verify of a chain: ``cache_steps`` tokens a request, each step's state kept for the commit."""
        if retrieve_parent_token is not None:
            raise NotImplementedError("HPU GDN verify runs chains (--speculative-eagle-topk 1)")
        batch = cache_indices.numel()
        g, beta = gdn.gdn_gating(A_log, a, b, dt_bias)
        out = gdn.verify_steps(
            q.squeeze(0),
            k.squeeze(0),
            v.squeeze(0),
            g.squeeze(0),
            beta.squeeze(0),
            ssm_states=ssm_states,
            cache_indices=cache_indices,
            intermediate_states=intermediate_states_buffer,
            intermediate_indices=intermediate_state_indices[:batch],
            steps=cache_steps,
            scale=q.shape[-1] ** -0.5,
        )
        return out.unsqueeze(0)

    def extend(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        *,
        ssm_states: torch.Tensor,
        cache_indices: torch.Tensor,
        query_start_loc: torch.Tensor,
        seq_lens_cpu,
        has_initial_state: torch.Tensor,
        inplace_update: bool = True,
        track_chunk_idx: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> tuple:
        """Returns (output, None, the ``track_chunk_idx`` snapshots [B, HV, V, K] FP32 or None)."""
        if not inplace_update:
            raise NotImplementedError("GDN multi-item scoring is not supported on HPU")
        return gdn.chunk_gated_delta_rule(
            q,
            k,
            v,
            g,
            beta,
            ssm_states=ssm_states,
            cache_indices=cache_indices,
            seq_lens_cpu=seq_lens_cpu,
            has_initial_state=has_initial_state,
            track_chunks=track_chunk_idx,
        )




def decode_step(
    mixed_qkv: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    conv_states: torch.Tensor,
    conv_weights: torch.Tensor,
    conv_bias,
    activation: str,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    ssm_pool: torch.Tensor,
    cache_indices: torch.Tensor,
    state_offset: torch.Tensor,
) -> torch.Tensor:
    """The decode step for a caller's own compiled graph (a whole layer): ``state_offset`` is the layer's first row
    of the stacked pool as a 0-d tensor, so layers that differ only in it share the graph."""
    if activation not in ("silu", "swish"):
        raise NotImplementedError(f"HPU GDN decode supports the SiLU conv activation only, got {activation}")
    if ssm_pool.dtype == torch.bfloat16:
        raise NotImplementedError("the in-graph HPU GDN decode step takes an FP32 state pool")
    return _decode_step_graph(
        mixed_qkv, a, b, conv_states, conv_weights, conv_bias, A_log, dt_bias, ssm_pool, cache_indices, state_offset
    )


def _decode_step_graph(
    mixed_qkv: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    conv_states: torch.Tensor,
    conv_weights: torch.Tensor,
    conv_bias,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    ssm_pool: torch.Tensor,
    cache_indices: torch.Tensor,
    layer_offset,
) -> torch.Tensor:
    """One decode token a request as one graph: conv over [old window, x] with SiLU, the shifted window written back,
    gating, and the native recurrent update of the stacked SSM pool in place. ``layer_offset``: the layer's first
    row of the pool, an int (a graph constant) or a 0-d tensor."""
    index = cache_indices.long()
    window = torch.cat([conv_states.index_select(0, index), mixed_qkv.unsqueeze(1).to(conv_states.dtype)], dim=1)
    conv_states.index_copy_(0, index, window[:, 1:])
    out = (window.float() * conv_weights.float().t()).sum(1)
    if conv_bias is not None:
        out = out + conv_bias.float()
    g, beta = gdn.gdn_gating(A_log, a, b, dt_bias)
    core = gdn_native.decode_in_place(
        F.silu(out).to(mixed_qkv.dtype),
        torch.exp(g[0]),
        beta[0].to(torch.bfloat16),
        ssm_pool=ssm_pool,
        indices=(cache_indices + layer_offset).to(torch.int32),
    )
    return core.unsqueeze(0)


def _decode_step_graph_mme(
    mixed_qkv: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    conv_states: torch.Tensor,
    conv_weights: torch.Tensor,
    conv_bias,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    ssm_pool: torch.Tensor,
    cache_indices: torch.Tensor,
    pool_layer: int,
) -> torch.Tensor:
    """The same step for a BF16 state pool: the dot products S.[k q] as one batched MME matmul, then the native
    rank-1 update in place (the TPC decode kernel is bound by its per-row reductions, 1.10 ms a layer at 128 rows
    on BF16 state, TP1 shapes)."""
    index = cache_indices.long()
    window = torch.cat([conv_states.index_select(0, index), mixed_qkv.unsqueeze(1).to(conv_states.dtype)], dim=1)
    conv_states.index_copy_(0, index, window[:, 1:])
    conv = (window.float() * conv_weights.float().t()).sum(1)
    if conv_bias is not None:
        conv = conv + conv_bias.float()
    mixed = F.silu(conv)
    batch, value_heads = a.shape
    heads = (mixed.shape[-1] - value_heads * 128) // 256
    q, k, v = mixed.split([heads * 128, heads * 128, value_heads * 128], dim=-1)
    repeat = value_heads // heads
    q = gdn._l2norm(q.view(batch, heads, 128)).repeat_interleave(repeat, 1) * 128**-0.5
    k = gdn._l2norm(k.view(batch, heads, 128)).repeat_interleave(repeat, 1)
    g, beta = gdn.gdn_gating(A_log, a, b, dt_bias)
    decay = torch.exp(g[0])[..., None]  # [B, HV, 1]
    state = ssm_pool[pool_layer].index_select(0, index)  # [B, HV, V, K]
    key = k.to(state.dtype)
    dots = torch.matmul(state, torch.stack([key, q.to(state.dtype)], dim=-1)).float()  # [B, HV, V, 2]
    delta = (v.view(batch, value_heads, 128) - decay * dots[..., 0]) * beta[0].float()[..., None]
    core = decay * dots[..., 1] + delta * (q * k).sum(-1, keepdim=True)
    indices = (cache_indices + pool_layer * ssm_pool.shape[1]).to(torch.int32)
    core = gdn_native.state_update_in_place(key, delta, decay[..., 0], core, ssm_pool=ssm_pool, indices=indices)
    return core.to(mixed_qkv.dtype).unsqueeze(0)


def verify_chain(
    mixed_qkv: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    window: torch.Tensor,
    state: torch.Tensor,
    conv_weights: torch.Tensor,
    conv_bias,
    activation: str,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
) -> tuple:
    """A speculative chain through :func:`_decode_step_graph`'s math, carried in values (no pool is read or written):
    ``mixed_qkv`` [B, n, dim] (before the conv), ``a``/``b`` [B, n, HV], ``window`` [B, W - 1, dim] and ``state``
    [B, HV, V, K] each request's conv window and recurrent state before the chain. Returns the outputs [B, n, HV, V]
    in mixed_qkv's dtype, and the state [B, n, HV, V, K] (FP32) and window [B, n, W - 1, dim] after each token."""
    if activation not in ("silu", "swish"):
        raise NotImplementedError(f"HPU GDN verify supports the SiLU conv activation only, got {activation}")
    requests, steps = mixed_qkv.shape[:2]
    value_heads = a.shape[-1]
    heads = (mixed_qkv.shape[-1] - value_heads * 128) // 256
    repeat = value_heads // heads
    g, beta = gdn.gdn_gating(A_log, a.reshape(-1, value_heads), b.reshape(-1, value_heads), dt_bias)
    decay = torch.exp(g[0]).view(requests, steps, value_heads)
    beta = beta[0].float().view(requests, steps, value_heads)
    weights = conv_weights.float().t()
    state = state.float()
    states, windows, outputs = [], [], []
    for step in range(steps):
        full = torch.cat([window, mixed_qkv[:, step].unsqueeze(1).to(window.dtype)], dim=1)
        window = full[:, 1:]
        conv = (full.float() * weights).sum(1)
        if conv_bias is not None:
            conv = conv + conv_bias.float()
        # The kernel's input: the activation in mixed_qkv's dtype.
        q, k, v = F.silu(conv).to(mixed_qkv.dtype).float().split(
            [heads * 128, heads * 128, value_heads * 128], dim=-1
        )
        q = gdn._l2norm(q.view(requests, heads, 128)).repeat_interleave(repeat, 1) * 128**-0.5
        k = gdn._l2norm(k.view(requests, heads, 128)).repeat_interleave(repeat, 1)
        # Dot products as multiply-and-sum in FP32, as the kernel does them.
        state = state * decay[:, step, :, None, None]
        delta = (v.view(requests, value_heads, 128) - (state * k.unsqueeze(-2)).sum(-1)) * beta[:, step, :, None]
        state = state + delta.unsqueeze(-1) * k.unsqueeze(-2)
        outputs.append((state * q.unsqueeze(-2)).sum(-1).to(mixed_qkv.dtype))
        states.append(state)
        windows.append(window)
    return torch.stack(outputs, dim=1), torch.stack(states, dim=1), torch.stack(windows, dim=1)


class _DecodeStep:
    """One decode token a request, one compiled graph a layer (the layer's offset into the stacked pool is a graph
    constant). Every launch is part of that graph, so a recorded step replays it exactly."""

    def __init__(self):
        self.graph = torch.compile(_decode_step_graph, backend="hpu_backend", dynamic=False)
        self.graph_mme = torch.compile(_decode_step_graph_mme, backend="hpu_backend", dynamic=False)

    def __call__(
        self,
        mixed_qkv: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        *,
        conv_states: torch.Tensor,
        conv_weights: torch.Tensor,
        conv_bias,
        activation: str,
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
        ssm_pool: torch.Tensor,
        pool_layer: int,
        cache_indices: torch.Tensor,
    ) -> torch.Tensor:
        if activation not in ("silu", "swish"):
            raise NotImplementedError(f"HPU GDN decode supports the SiLU conv activation only, got {activation}")
        if ssm_pool.dtype == torch.bfloat16:
            return self.graph_mme(
                mixed_qkv, a, b, conv_states, conv_weights, conv_bias, A_log, dt_bias, ssm_pool, cache_indices,
                pool_layer,
            )
        return self.graph(
            mixed_qkv, a, b, conv_states, conv_weights, conv_bias, A_log, dt_bias, ssm_pool, cache_indices,
            pool_layer * ssm_pool.shape[1],
        )

def _decode_step_torch(
    mixed_qkv: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    conv_states: torch.Tensor,
    conv_weights: torch.Tensor,
    conv_bias,
    activation: str,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    ssm_pool: torch.Tensor,
    pool_layer: int,
    cache_indices: torch.Tensor,
) -> torch.Tensor:
    """The same step in PyTorch (``hardware_backend.hpu.gdn``), for the lazy frontend."""
    ssm_states = ssm_pool[pool_layer]
    mixed_qkv = gdn.causal_conv1d_update(
        mixed_qkv, conv_states, conv_weights, conv_bias, activation, conv_state_indices=cache_indices
    )
    value_heads = a.shape[-1]
    heads = (mixed_qkv.shape[-1] - value_heads * 128) // 256
    q, k, v = mixed_qkv.split([heads * 128, heads * 128, value_heads * 128], dim=-1)
    g, beta = gdn.gdn_gating(A_log, a, b, dt_bias)
    batch = mixed_qkv.shape[0]
    out = gdn.recurrent_step(
        q.view(batch, heads, 128), k.view(batch, heads, 128), v.view(batch, value_heads, 128), g[0], beta[0],
        ssm_states=ssm_states, cache_indices=cache_indices, scale=128**-0.5,
    )
    return out.unsqueeze(0)
