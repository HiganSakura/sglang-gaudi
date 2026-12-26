"""Fixed DeepSeek-V4.1-Flash geometry the Gaudi native kernels are built for.

The ``custom_deepseek_v41_*`` operators are shape-specialized: the MLA head is
512 wide, the RoPE slice 64, the text hidden 5120 with four hyper-connection
copies, and the CSA2 workspaces have fixed row counts and packed widths.  A
checkpoint with a different geometry must fail closed at startup rather than
silently take the torch fallback or run a wrong-shape kernel, so the literals
live here once and :func:`validate_geometry` checks the loaded config against
them.
"""

from __future__ import annotations

# One MLA query/key head.
HEAD_DIM = 512
ROPE_HEAD_DIM = 64

# Text hidden width and the hyper-connection copies of the mHC kernels.
HIDDEN_WIDTH = 5120
HC_MULT = 4

# Width of one CSA2 index head.
INDEX_HEAD_DIM = 128

# CSA2 paging and workspaces.  RING_PAGES is the two-page default 1Cat builds before binding its page pool; the
# compressed caches here are sized to the context instead (state.Dsv41SharedState, SERVING_PERFORMANCE.md 422).
PAGE_TOKENS = 128
RING_PAGES = 2
SWA_ROWS = 256
HISTORY_ROWS = 8
WORK_TOKENS = 8192
NATIVE_WORK_TOKENS = 6
# The decode rows a rank pads to under DP attention (``decode_rows_bucket``); the last is the cap above.
DECODE_ROW_BUCKETS = (1, 2, 4, NATIVE_WORK_TOKENS)
INDEX_MME_HOT_TOKENS = 2560

# Packed per-compressed-row widths of the ratio source caches.
MAIN_ROW_WIDTH = 288
INDEX_ROW_WIDTH = 68

# One 512-wide BF16 SWA row packs into 33/32 of its width.
SWA_ROW_WIDTH = HEAD_DIM * 33 // 32

# The fixed 512-slot CSA2 selection window served by one prewarmed recipe.
SEARCH_MIN_ROWS = 512
# Prefill below this many visible positions runs one CSA2 search geometry and its own row buckets; past it the
# search buckets resume and every chunk pads to the largest row bucket (SERVING_PERFORMANCE.md 432-433).
PREFILL_SEARCH_FLOOR = 2048

# Decoded SWA/main rows reserved per layer in the decoded KV mirror.
DECODED_ROWS = 512

# Prefill sparse-attention tile geometry.
PREFILL_ATTN_TOKENS = 128
PREFILL_INDEX_ROWS = 2048

# Candidate blocks the two-level prefill block top-k keeps.
INDEX_BLOCK_TOPK = 2048

# Compression ratios the native kernels implement.
COMPRESS_RATIOS = (0, 1, 2)


def validate_geometry(hf_config, head_dim: int, config: dict) -> None:
    """Fail closed when a checkpoint is not the shape the kernels expect."""
    if head_dim != HEAD_DIM:
        raise ValueError(
            f"DeepSeek-V4.1 Gaudi attention expects head_dim={HEAD_DIM}, "
            f"got {head_dim}."
        )
    if config["qk_rope_head_dim"] != ROPE_HEAD_DIM:
        raise ValueError(
            "DeepSeek-V4.1 Gaudi attention expects "
            f"qk_rope_head_dim={ROPE_HEAD_DIM}, got {config['qk_rope_head_dim']}."
        )
    hidden_size = hf_config.hidden_size
    if hidden_size != HIDDEN_WIDTH:
        raise ValueError(
            "DeepSeek-V4.1 Gaudi attention expects the native mHC width "
            f"{HIDDEN_WIDTH}, got hidden_size={hidden_size}."
        )
    bad_ratios = sorted(set(config["compress_ratios"]) - set(COMPRESS_RATIOS))
    if bad_ratios:
        raise ValueError(
            "DeepSeek-V4.1 Gaudi attention supports compression ratios "
            f"{COMPRESS_RATIOS}, got {bad_ratios}."
        )


def decode_rows_bucket(rows: int) -> int:
    """The smallest of ``DECODE_ROW_BUCKETS`` that holds ``rows`` decode rows."""
    for bucket in DECODE_ROW_BUCKETS:
        if rows <= bucket:
            return bucket
    raise ValueError(f"{rows} decode rows a rank exceed the cap of {NATIVE_WORK_TOKENS}")
