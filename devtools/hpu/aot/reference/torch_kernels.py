"""The six tilelang kernels from `kernel.py`, in torch.

**Why.** tilelang has no HPU backend -- the installed tree has only `tilelang/cuda`
and `tilelang/src/cuda`, `T.gemm` lowers to tensor-core MMA through cutlass, and the
`pass_configs` exist to *disable* Hopper features. The reference therefore cannot run
on the cards, and replacing these six functions with torch is the only way to get an
independent statement of what the model predicts on this host. See
`ARCHIVE.md` for the prim_func bodies these follow.

**What this is and is not.** These six are *leaves*. `model.py` keeps the composition --
the layer order, the routing, the mHC, the engram, the residual stream -- and that is the
part under test. A torch gemm or quantiser is not a second opinion about the composition.

The two that matter most for fidelity are `sparse_attn` (whose `attn_sink` is
denominator-only, and which this session's earlier oracle got wrong) and
`hc_split_sinkhorn` (read directly from the prim_func).
"""

from __future__ import annotations

import os

import torch

_TRACE = bool(os.environ.get("SHIM_TRACE"))
_TRACE_N = [0]
_IDX_N = [0]


def _trace(name, **tensors):
    """Print the rms of each tensor, so a scale error can be attributed to an op.

    Gated by `SHIM_TRACE` because it runs once per call and the model is forty
    layers deep.
    """
    if not _TRACE:
        return
    import numpy as _np

    parts = []
    for key, value in tensors.items():
        if hasattr(value, "float"):
            arr = value.detach().float().cpu().numpy()
            parts.append(f"{key} rms {_np.sqrt((arr ** 2).mean()):.5g} "
                         f"max {_np.abs(arr).max():.5g}")
    _TRACE_N[0] += 1
    if _TRACE_N[0] < 40:
        print(f"    [shim] {name}: " + "  ".join(parts), flush=True)

FP8 = "float8_e4m3"
FP4 = "float4_e2m1fn"
FE8M0 = "float8_e8m0fnu"
BF16 = "bfloat16"
FP32 = "float32"
INT32 = "int32"

#: E2M1: three exponent bits, one mantissa bit, no infinities or NaN. Index 8 is
#: negative zero, which the arithmetic treats as zero.
E2M1 = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
     -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)


def _round_scale(amax: torch.Tensor, inv: float) -> torch.Tensor:
    """`fast_round_scale`: the next power of two at or above `amax * inv`.

    The kernel does it with IEEE 754 bit manipulation -- `2 ** (exp - 127 +
    (mantissa != 0))` -- and `torch.frexp` gives the same decomposition without the
    reinterprets. `frexp(v) = (m, e)` with `v = m * 2**e` and `m` in `[0.5, 1.0)`, so
    `e - 1 < log2(v) < e`. A power of two has `m == 0.5` exactly and `log2(v) == e - 1`.
    """
    v = amax * inv
    mantissa, exponent = torch.frexp(v)
    is_pow2 = mantissa == 0.5
    ceil_log2 = torch.where(is_pow2, exponent - 1, exponent)
    return torch.ldexp(torch.ones_like(v), ceil_log2)


def _unpack_fp4(packed: torch.Tensor) -> torch.Tensor:
    """`[..., K//2]` of `float4_e2m1fn_x2` to `[..., K]` float32.

    **Low nibble first**, which is the convention `torch.float4_e2m1fn_x2` and the
    checkpoint's mxfp4 weights share -- the same assumption the Gaudi decode kernels
    make, since they are handed the packed tensor untouched.
    """
    raw = packed.contiguous().view(torch.uint8)
    low = (raw & 0x0F).long()
    high = ((raw >> 4) & 0x0F).long()
    out = torch.stack((E2M1[low], E2M1[high]), dim=-1)
    return out.reshape(*packed.shape[:-1], packed.shape[-1] * 2)


def _dequant_fp8(x: torch.Tensor) -> torch.Tensor:
    return x.to(torch.float32)


# --------------------------------------------------------------------------
# quantisers
# --------------------------------------------------------------------------

#: How many 512-wide `act_quant` calls have been seen -- the KV's, one per layer.
_AQ_N = [0]


def act_quant(x, block_size=128, scale_fmt=None, scale_dtype=torch.float32, inplace=False):
    """Block-wise FP8 along the last dim: one scale per `block_size` elements."""
    fp8_min, fp8_max = -448.0, 448.0
    shape = x.shape
    flat = x.reshape(-1, shape[-1]).float()
    blocks = flat.reshape(flat.shape[0], -1, block_size)
    amax = blocks.abs().amax(dim=-1).clamp_min(1e-4)
    if scale_fmt is not None:
        s = _round_scale(amax, 1.0 / fp8_max)
    else:
        s = amax * (1.0 / fp8_max)
    q = (blocks / s.unsqueeze(-1)).clamp(fp8_min, fp8_max)
    _trace("act_quant", x=x, amax=amax, s=s, q=q)
    # **The pre-quantisation input and the scale it chose.** The recipe quantises
    # the KV inside its own paged-write kernel with a UE8M0 scale, and the
    # measured cache rows differ from the reference's by exact powers of two --
    # which is a scale that rounds one exponent differently. Saving `x` and `s`
    # here lets the reference's own quantiser be re-run on the same input, so
    # "which side rounds differently" becomes a comparison rather than an
    # argument.
    import os as _osq

    # **Only the 512-wide calls -- that is the KV.** `act_quant` is also used on
    # the MoE experts' activations (2304 wide) and on the attention output, and a
    # save that overwrites keeps whichever ran last, which is the MoE. The KV's
    # row is 512 wide and so is the compressed latent's `wkv` output; the KV one is
    # the call whose input is `kv_norm(wkv(n1))` after a rope.
    import os as _osq

    _aq_dir = _osq.environ.get("SHIM_ACTQUANT_DIR")
    if _aq_dir and x.shape[-1] == 512 and x.ndim >= 2:
        try:
            import numpy as _nqa

            _AQ_N[0] += 1
            _nqa.savez_compressed(
                _osq.path.join(_aq_dir, f"kv{_AQ_N[0]:03d}.npz"),
                x=_nqa.asarray(x.detach().float().cpu()),
                s=_nqa.asarray(s.detach().float().cpu()),
                q=_nqa.asarray(q.detach().float().cpu()))
        except Exception as _e:
            print(f"    [shim] actquant save failed: {type(_e).__name__}: {_e}", flush=True)
    y = q.reshape(flat.shape).to(torch.float8_e4m3fn).reshape(shape)
    scales = s.reshape(*shape[:-1], shape[-1] // block_size).to(scale_dtype)
    if inplace:
        # Fused quant + dequant back to the input dtype. `s` has one entry per
        # block, so it has to be widened to the block width before it multiplies
        # a full-width `y` -- the same `repeat_interleave` the gemms use.
        wide = s.repeat_interleave(block_size, dim=-1)
        x.copy_((y.float() * wide).reshape(shape).to(x.dtype))
        return x
    return y, scales


def fp4_act_quant(x, block_size=32, inplace=False, scale_dtype=torch.float8_e8m0fnu):
    """FP4 with E8M0 (indexer) or E4M3 (compressed KV) scales, packed along K."""
    fp4_max = 6.0
    shape = x.shape
    flat = x.reshape(-1, shape[-1]).float()
    blocks = flat.reshape(flat.shape[0], -1, block_size)
    amax = blocks.abs().amax(dim=-1)
    if scale_dtype == torch.float8_e4m3fn:
        # The compressed KV keeps even an all-zero group's scale nonzero.
        amax = amax.clamp_min(fp4_max * 2 ** -9)
        s = (amax / fp4_max).to(torch.float8_e4m3fn).float()
    else:
        amax = amax.clamp_min(fp4_max * 2 ** -126)
        s = _round_scale(amax, 1.0 / fp4_max)
    q = (blocks / s.unsqueeze(-1)).clamp(-fp4_max, fp4_max)
    scales = s.reshape(*shape[:-1], shape[-1] // block_size).to(scale_dtype)
    if inplace:
        wide = s.repeat_interleave(block_size, dim=-1)
        x.copy_((q.reshape(flat.shape) * wide).reshape(shape).to(x.dtype))
        return x
    # Pack two E2M1 values per byte, low nibble first.
    nib = (q.reshape(flat.shape[0], -1, block_size, 2) + 0.0)
    codes = _nearest_e2m1(nib)
    packed = (codes[..., 0] | (codes[..., 1] << 4)).to(torch.uint8)
    packed = packed.reshape(*shape[:-1], shape[-1] // 2)
    y = packed.view(torch.float4_e2m1fn_x2) if hasattr(torch, "float4_e2m1fn_x2") else packed
    return y, scales


def _nearest_e2m1(values: torch.Tensor) -> torch.Tensor:
    """Nearest E2M1 code for each value, by minimum distance over the 16 codes."""
    table = E2M1.to(values.device).to(torch.float32)
    distances = (values.unsqueeze(-1) - table).abs()
    return distances.argmin(dim=-1)


# --------------------------------------------------------------------------
# gemms -- both are "dequantise, then matmul", with different scale shapes
# --------------------------------------------------------------------------

def fp8_gemm(a, a_s, b, b_s, scale_dtype=torch.float32, block_size=128):
    """`C[M,N] = A[M,K] @ B[N,K]^T` with per-block FP8 scaling.

    `a_s` is `(M, K//block)` -- per row -- and `b_s` is
    `(ceil(N/block), K//block)`, which is the asymmetry the kernel indexes directly.
    """
    K = a.size(-1)
    M = a.numel() // K
    N = b.size(0)
    bs = block_size
    a_f = a.reshape(M, K).to(torch.float32)
    b_f = b.reshape(N, K).to(torch.float32)
    a_scale = a_s.reshape(M, K // bs).float().repeat_interleave(bs, dim=1)
    b_scale = (
        b_s.float()
        .repeat_interleave(bs, dim=0)[:N]          # per row of B
        .repeat_interleave(bs, dim=1)              # per element along K
    )
    out = (a_f * a_scale) @ (b_f * b_scale).T
    _trace("fp8_gemm", a=a_f, a_scale=a_scale, b=b_f, b_scale=b_scale, out=out)
    return out.reshape(*a.shape[:-1], N).to(torch.get_default_dtype())


def fp4_gemm(a, a_s, b, b_s, scale_dtype=torch.float32, act_block_size=128):
    """`C[M,N] = A_fp8[M,K] @ B_fp4[N,K]^T`.

    `B` is `(N, K//2)` packed along K and `b_s` is `(N, K//32)` -- one scale per weight
    row per 32 along K, not the blocked layout `fp8_gemm` uses.
    """
    K = a.size(-1)
    M = a.numel() // K
    N = b.size(0)
    a_f = a.reshape(M, K).to(torch.float32)
    b_f = _unpack_fp4(b.reshape(N, K // 2))
    a_scale = a_s.reshape(M, K // act_block_size).float().repeat_interleave(
        act_block_size, dim=1)
    b_scale = b_s.float().repeat_interleave(32, dim=1)
    out = (a_f * a_scale) @ (b_f * b_scale).T
    _trace("fp8_gemm", a=a_f, a_scale=a_scale, b=b_f, b_scale=b_scale, out=out)
    return out.reshape(*a.shape[:-1], N).to(torch.get_default_dtype())


# --------------------------------------------------------------------------
# attention -- the sink is denominator-only
# --------------------------------------------------------------------------

def sparse_attn(q, kv, attn_sink, topk_idxs, softmax_scale):
    """Gather-and-softmax attention with `attn_sink` as an extra logit.

    `q` `[b, m, h, d]`, `kv` `[b, n, d]`, `attn_sink` `[h]`, `topk_idxs` `[b, m, topk]`
    with `-1` marking an empty slot.

    **The sink contributes to the denominator and nothing else.** In the kernel it is
    `sum_exp[i] += exp(attn_sink[i] - scores_max[i])` before `acc_o /= sum_exp`, which is
    a softmax over the gathered scores *plus one extra logit* whose value is the sink.
    **Adding the sink to every score instead is a no-op** -- that is the mistake an
    earlier oracle in this session made, and it means the sink went unverified.

    A row with no valid index yields zeros rather than NaN, which is why the kernel
    starts `scores_max` at `-1e30` rather than `-inf`.
    """
    b, s, h, d = q.size()
    pad = h < 16
    if pad:
        q = torch.cat([q, q.new_zeros(b, s, 16 - h, d)], dim=2)
        attn_sink = torch.cat([attn_sink, attn_sink.new_zeros(16 - h)])
    _trace("sparse_attn in", q=q, kv=kv, sink=attn_sink)
    if _TRACE and _IDX_N[0] < 30:
        import numpy as _np

        _IDX_N[0] += 1
        _idx = topk_idxs.detach().cpu().numpy()
        _valid = int((_idx >= 0).sum())
        _u = _np.unique(_idx[_idx >= 0])
        print(f"    [shim]   idx #{_IDX_N[0]} rows {_idx.shape} valid {_valid} "
              f"distinct {len(_u)} max {int(_u.max()) if len(_u) else -1} "
              f"first {_idx[0, 0, :6].tolist()}", flush=True)
    qf = q.float()
    kvf = kv.float()
    idx = topk_idxs.long().clamp_min(0)
    gathered = kvf.gather(1, idx.reshape(b, -1, 1).expand(-1, -1, d))
    gathered = gathered.reshape(b, s, -1, d)                       # [b, m, topk, d]
    scores = torch.einsum("bmhd,bmjd->bmhj", qf, gathered) * softmax_scale
    valid = topk_idxs >= 0
    scores = scores.masked_fill(~valid.unsqueeze(2), float("-inf"))
    m = scores.amax(dim=-1, keepdim=True).clamp_min(-1e30)
    p = torch.exp(scores - m)                                       # invalid -> 0
    denom = p.sum(dim=-1, keepdim=True) + torch.exp(
        attn_sink.float().view(1, 1, -1, 1) - m)
    o = torch.einsum("bmhj,bmjd->bmhd", p, gathered) / denom
    _trace("sparse_attn out", o=o)
    o = o.to(q.dtype)
    if pad:
        o = o.narrow(2, 0, h).contiguous()
    return o


# --------------------------------------------------------------------------
# the mHC's mixes and its Sinkhorn normalisation
# --------------------------------------------------------------------------

def hc_split_sinkhorn(mixes, hc_scale, hc_base, hc_mult=4, sinkhorn_iters=20, eps=1e-6):
    """`pre`, `post` and a doubly-stochastic `comb`, from a 24-wide mix vector.

    Read from the prim_func: `pre` is a sigmoid plus eps, `post` is twice a sigmoid,
    `comb` is a scaled 4x4 that is softmaxed and then alternately row- and
    column-normalised `sinkhorn_iters - 1` times.
    """
    hc = hc_mult
    scale = hc_scale.float()
    base = hc_base.float()
    mixes = mixes.float()
    pre = torch.sigmoid(mixes[..., :hc] * scale[0] + base[:hc]) + eps
    post = 2 * torch.sigmoid(mixes[..., hc:2 * hc] * scale[1] + base[hc:2 * hc])
    comb = mixes[..., 2 * hc:].reshape(*mixes.shape[:-1], hc, hc) * scale[2] \
        + base[2 * hc:].reshape(hc, hc)
    comb_pre = comb.clone()          # before the coupling, for the comparison
    comb = torch.softmax(comb, dim=-1) + eps
    comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)
    for _ in range(sinkhorn_iters - 1):
        comb = comb / (comb.sum(dim=-1, keepdim=True) + eps)
        comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)
    if _TRACE and _TRACE_N[0] < int(
            __import__('os').environ.get('SHIM_TRACE_LIMIT', '12')):
        _TRACE_N[0] += 1
        for _s in range(min(pre.shape[1], 9)):
            print(f"    [shim] sinkhorn #{_TRACE_N[0]} pos {_s}: "
                  f"pre {[round(float(v), 5) for v in pre[0, _s]]} "
                  f"post {[round(float(v), 5) for v in post[0, _s]]}", flush=True)
        import os as _os

        import numpy as _np2

        if _os.environ.get("SHIM_SINKHORN_NPY"):
            _np2.savez(_os.environ["SHIM_SINKHORN_NPY"].replace(
                "#", str(_TRACE_N[0])),
                comb_pre=comb_pre.detach().cpu().float().numpy(),
                pre=pre.detach().cpu().float().numpy(),
                post=post.detach().cpu().float().numpy(),
                comb=comb.detach().cpu().float().numpy())
        p0 = pre[0, 0].tolist()
        q0 = post[0, 0].tolist()
        c0 = comb[0, 0].tolist()
        print(f"    [shim] sinkhorn #{_TRACE_N[0]}: "
              f"pre {[round(v, 5) for v in p0]} "
              f"post {[round(v, 5) for v in q0]}")
        for row in c0:
            print(f"           comb {[round(v, 5) for v in row]} "
                  f"rowsum {sum(row):.5f}")
    return pre, post, comb
