"""Request validation, output sizes and temporal chunk plans for the SeedVR2 upscale server (pure Python, no torch)."""

from __future__ import annotations

import math
from typing import NamedTuple
from urllib.parse import urlparse

MODEL_ID = "seedvr2-upscale"
# Output short edge per requested resolution. At 4k a chunk is 25 frames for 3840x2160 (7 latent frames of 32,400
# tokens), 29 for H3's 3780x2160, 21 for 5040x2160 (21:9); 16:9 frames decode in 2x2 tiles.
RESOLUTIONS = {"1080p": 1080, "2k": 1440, "4k": 2160}
MAX_INPUT_SECONDS = 16.0
MAX_INPUT_BYTES = 500 << 20
OVERLAP_FRAMES = 8
# DiT tokens (latent frames x (H/16) x (W/16)) per temporal chunk: 121 frames at 1890x1080, 69 at 2520x1440, 49 at
# 3360x1440. With the card's pool capped at 85% (PT_HPU_POOL_MEM_ACQUIRE_PERC=85, 80 GiB) the 7B ran 1890x1080 up to
# 221 frames and 2520x1440 up to 93; 3360x1440 (1568x672 at 2k) ran only on the whole card, its whole-frame VAE
# decode (per 4-frame slice, not per chunk) being the limit: hence decode_tiling. DiT time is linear in tokens:
# larger chunks only save overlap.
CHUNK_TOKEN_BUDGET = 256_000
# Fewer frames than this per chunk would be mostly overlap.
MIN_CHUNK_FRAMES = 2 * OVERLAP_FRAMES + 1
VAE_SCALE = 8  # pixels per latent cell
# Padded outputs above this many pixels decode in tiles: 2520x1440 decoded whole inside the 85% pool, 3360x1440 only
# with under 10% of the card to spare.
DECODE_WHOLE_MAX_PIXELS = 2560 * 1440
# Latent cells: a tile is at most the largest frame decoded whole, DECODE_TILE_MAX along the frame's long edge and
# DECODE_TILE_MAX_SHORT along its short edge; an edge within its bound is not cut. Neighbours (along either axis)
# share OVERLAP cells, of which each tile's outer MARGIN (nearest its cut edge) is dropped and the rest cross-faded.
DECODE_TILE_MAX = 2560 // VAE_SCALE
DECODE_TILE_MAX_SHORT = 1440 // VAE_SCALE
DECODE_TILE_OVERLAP = 32
DECODE_TILE_MARGIN = 8


class RequestError(Exception):
    """A client error, answered as HTTP `status` with {"error": {"message", "code"}}."""

    def __init__(self, message: str, code: str, status: int = 400):
        super().__init__(message)
        self.message = message
        self.code = code
        self.status = status


def parse_request(body: object) -> tuple[str, str]:
    """POST /v1/videos body -> (input_video_url, resolution)."""
    if not isinstance(body, dict):
        raise RequestError("request body must be a JSON object", "invalid_request")
    model = body.get("model")
    if model != MODEL_ID:
        raise RequestError(f"model must be {MODEL_ID!r}, got {model!r}", "invalid_model")
    resolution = body.get("resolution")
    if resolution not in RESOLUTIONS:
        raise RequestError(f"resolution must be one of {sorted(RESOLUTIONS)}, got {resolution!r}",
                           "invalid_resolution")
    url = body.get("input_video_url")
    if not isinstance(url, str) or not url:
        raise RequestError("input_video_url is required", "missing_input_video")
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise RequestError("input_video_url must be an http(s) URL", "invalid_input_video_url")
    return url, resolution


def check_probe(info: dict) -> tuple[int, int, float]:
    """ffprobe JSON (format=duration, streams codec_type/width/height) -> (width, height, duration_s)."""
    video = next((s for s in info.get("streams", []) if s.get("codec_type") == "video"), None)
    if video is None or not video.get("width") or not video.get("height"):
        raise RequestError("input is not a video", "invalid_video")
    try:
        duration = float(info["format"]["duration"])
    except (KeyError, TypeError, ValueError):
        raise RequestError("input video has no duration", "invalid_video") from None
    if not duration > 0:
        raise RequestError("input video is empty", "invalid_video")
    if duration > MAX_INPUT_SECONDS:
        raise RequestError(f"input video is {duration:.3f} s; at most {MAX_INPUT_SECONDS:g} s", "video_too_long")
    return int(video["width"]), int(video["height"]), duration


def output_size(width: int, height: int, short_edge: int) -> tuple[int, int]:
    """(width, height) scaled so the short edge is `short_edge`, aspect kept, both even (x264 4:2:0)."""
    scale = short_edge / min(width, height)
    w, h = round(width * scale), round(height * scale)
    return w + (w % 2), h + (h % 2)


def tokens_per_latent_frame(width: int, height: int) -> int:
    """Frames are reflect-padded to multiples of 16; VAE /8 then DiT patch 2x2."""
    return math.ceil(height / 16) * math.ceil(width / 16)


def max_chunk_frames(width: int, height: int, budget: int = CHUNK_TOKEN_BUDGET) -> int:
    """Largest 4n+1 frame count whose (n+1) latent frames fit `budget` DiT tokens at this output size."""
    latent_frames = budget // tokens_per_latent_frame(width, height)
    frames = 4 * (latent_frames - 1) + 1
    if frames < MIN_CHUNK_FRAMES:
        raise RequestError(f"output {width}x{height} is too large for one card", "output_too_large")
    return frames


def plan_chunks(t: int, chunk: int, overlap: int, parts: int) -> list[tuple[int, int]]:
    """[start, end) frame ranges. chunk 0 and parts 1 = one range; parts > 1 = that many equal overlapping ranges."""
    if parts > 1:
        length = math.ceil((t + (parts - 1) * overlap) / parts)
        length += (-(length - 1)) % 4
        starts = [round(i * (t - length) / (parts - 1)) for i in range(parts)]
        return [(s, min(s + length, t)) for s in starts]
    if chunk <= 0 or chunk >= t:
        return [(0, t)]
    if (chunk - 1) % 4 or overlap >= chunk:
        raise ValueError("--chunk must be 4n+1 and larger than --overlap")
    n = math.ceil((t - overlap) / (chunk - overlap))  # fewest chunks with at least `overlap` frames shared
    starts = [round(i * (t - chunk) / (n - 1)) for i in range(n)]
    return [(s, s + chunk) for s in starts]


def plan_ranges(t: int, width: int, height: int, budget: int = CHUNK_TOKEN_BUDGET,
                overlap: int = OVERLAP_FRAMES) -> list[tuple[int, int]]:
    """Temporal chunks for a t-frame clip at output size width x height: the fewest chunks that fit `budget`,
    each as short as that count allows (less recomputed overlap), all the same 4n+1 length."""
    cap = max_chunk_frames(width, height, budget)
    if t <= cap:
        return [(0, t)]
    n = math.ceil((t - overlap) / (cap - overlap))
    length = math.ceil((t + (n - 1) * overlap) / n)
    length += (-(length - 1)) % 4
    return plan_chunks(t, min(length, cap), overlap, 1)


class DecodeTiling(NamedTuple):
    """VAE decode tiles: [start, end) latent cells per tile row (h) and per tile column (w); the tiles are their
    product. ((0, n),) on an axis = that axis is not cut."""

    h: tuple[tuple[int, int], ...]
    w: tuple[tuple[int, int], ...]
    margin: int = DECODE_TILE_MARGIN

    def tiles(self) -> list[tuple[tuple[int, int], tuple[int, int]]]:
        """(h span, w span) per tile, row by row."""
        return [(hs, ws) for hs in self.h for ws in self.w]


def tile_spans(length: int, max_tile: int = DECODE_TILE_MAX,
               overlap: int = DECODE_TILE_OVERLAP) -> tuple[tuple[int, int], ...]:
    """The fewest equal tiles of at most `max_tile` cells covering `length`, neighbours sharing >= `overlap`."""
    if length <= max_tile:
        return ((0, length),)
    if overlap >= max_tile:
        raise ValueError("tile overlap must be smaller than the tile")
    n = math.ceil((length - overlap) / (max_tile - overlap))
    size = math.ceil((length + (n - 1) * overlap) / n)
    starts = [round(i * (length - size) / (n - 1)) for i in range(n)]
    return tuple((s, s + size) for s in starts)


def tile_weights(spans: tuple[tuple[int, int], ...], margin: int, scale: int = VAE_SCALE) -> list[list[float]]:
    """Per tile, one blend weight per pixel along the tiled axis; the tiles' weights sum to 1 at every pixel.

    In each overlap the `margin` cells next to a tile's cut edge get weight 0 (the other tile's 1), and the cells
    between cross-fade linearly.
    """
    weights = [[1.0] * ((e - s) * scale) for s, e in spans]
    for i, ((s0, e0), (s1, _)) in enumerate(zip(spans, spans[1:])):
        ramp = (e0 - s1 - 2 * margin) * scale
        if ramp <= 0:
            raise ValueError(f"tiles {spans[i]} and {spans[i + 1]} overlap less than two margins")
        if i + 2 < len(spans) and spans[i + 2][0] < e0:
            raise ValueError("more than two tiles overlap")
        for p in range((e0 - s1) * scale):  # pixel p of the overlap, from the right tile's cut edge
            right = min(1.0, max(0.0, (p - margin * scale + 0.5) / ramp))
            weights[i + 1][p] = right
            weights[i][(s1 - s0) * scale + p] = 1.0 - right
    return weights


def decode_tiling(width: int, height: int) -> DecodeTiling | None:
    """How the VAE decodes a width x height output: None = whole frames, else tiles no larger than the largest
    frame decoded whole (DECODE_TILE_MAX along the long edge, DECODE_TILE_MAX_SHORT along the short one): 3360x1440
    cuts its long edge only, 3840x2160 both."""
    w, h = math.ceil(width / 16) * 16, math.ceil(height / 16) * 16  # upscale.pad16
    if w * h <= DECODE_WHOLE_MAX_PIXELS:
        return None
    max_w, max_h = (DECODE_TILE_MAX, DECODE_TILE_MAX_SHORT) if w >= h else (DECODE_TILE_MAX_SHORT, DECODE_TILE_MAX)
    return DecodeTiling(h=tile_spans(h // VAE_SCALE, max_h), w=tile_spans(w // VAE_SCALE, max_w))
