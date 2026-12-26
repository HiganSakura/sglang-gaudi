"""MiniMax H3 live preview: a colour sketch of the clip while it renders.

At every denoise step the loop holds the model's estimate of the clean latent. A
linear map of its 24 channels (plus a bias) to RGB turns each latent pixel into the
colour of the 16x16 output pixels it decodes to, enough to judge layout, colours
and motion long before the VAE decode. The map is fitted by least squares from
finished renders (final latent against decoded frames) and kept under
``<output_path>/.preview/`` so it survives restarts; until a render has finished
there is no map and no preview.
"""

from __future__ import annotations

import io
import json
import os
import time

import torch
from PIL import Image

from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.packed_tokens import (
    minimax_h3_unpatchify_video_tokens,
)
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger
from sglang.multimodal_gen.runtime.utils.request_progress import report_preview

logger = init_logger(__name__)

LATENT_CHANNELS = 24
# The video VAE: one latent pixel per 16x16 output pixels. In time each latent
# frame is matched to its proportional share of the decoded frames, whatever the
# decoder's exact frame count (it trims and pads the ends).
SPATIAL_FACTOR = 16
# Arbitrary: a contact sheet of this many frames, each upscaled from latent size.
PREVIEW_FRAMES = 8
PREVIEW_SCALE = 2
PREVIEW_COLUMNS = 4
PREVIEW_JPEG_QUALITY = 80
# Arbitrary: a new preview at most this often, so it costs well under 1% of a run.
PREVIEW_MIN_INTERVAL_S = 3.0
# Ridge term relative to the mean diagonal of X^T X; keeps the solve well-posed.
_RIDGE = 1e-4


class LatentRgbFit:
    """Least-squares accumulators of [latent channels, 1] -> RGB, persisted as JSON."""

    def __init__(self, path: str | None) -> None:
        self._path = path
        self._xtx = torch.zeros(LATENT_CHANNELS + 1, LATENT_CHANNELS + 1, dtype=torch.float64)
        self._xty = torch.zeros(LATENT_CHANNELS + 1, 3, dtype=torch.float64)
        self._renders = 0
        self._matrix: torch.Tensor | None = None
        if path is not None and os.path.exists(path):
            try:
                with open(path) as f:
                    saved = json.load(f)
                self._xtx = torch.tensor(saved["xtx"], dtype=torch.float64)
                self._xty = torch.tensor(saved["xty"], dtype=torch.float64)
                self._renders = int(saved["renders"])
            except (OSError, ValueError, KeyError):
                logger.warning("Ignoring unreadable live preview fit %s", path, exc_info=True)

    @property
    def renders(self) -> int:
        return self._renders

    def matrix(self) -> torch.Tensor | None:
        """[25, 3] float32: RGB = [channels, 1] @ matrix; None before the first finished render."""
        if self._renders == 0:
            return None
        if self._matrix is None:
            ridge = _RIDGE * float(torch.diagonal(self._xtx).mean())
            eye = torch.eye(LATENT_CHANNELS + 1, dtype=torch.float64)
            self._matrix = torch.linalg.solve(self._xtx + ridge * eye, self._xty).float()
        return self._matrix

    def accumulate(self, *, latent: torch.Tensor, frames: torch.Tensor) -> None:
        """Adds one render: latent [B,24,T,h,w] (model space), frames [B,3,F,16h,16w] in [0, 1]."""
        x, y = latent_rgb_pairs(latent=latent, frames=frames)
        x = torch.cat([x, torch.ones(x.shape[0], 1, dtype=torch.float64)], dim=1)
        self._xtx += x.T @ x
        self._xty += x.T @ y
        self._renders += 1
        self._matrix = None

    def save(self) -> None:
        if self._path is None:
            return
        os.makedirs(os.path.dirname(self._path), exist_ok=True)
        tmp = f"{self._path}.tmp"
        with open(tmp, "w") as f:
            json.dump({"renders": self._renders, "xtx": self._xtx.tolist(), "xty": self._xty.tolist()}, f)
        os.replace(tmp, self._path)


def latent_rgb_pairs(*, latent: torch.Tensor, frames: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per latent pixel of the first sample: its channels [N,24] and the mean RGB [N,3] it decodes to, float64 CPU."""
    if latent.ndim != 5 or int(latent.shape[1]) != LATENT_CHANNELS:
        raise ValueError(f"latent must be [B,{LATENT_CHANNELS},T,h,w], got {tuple(latent.shape)}")
    if frames.ndim != 5 or int(frames.shape[1]) != 3:
        raise ValueError(f"frames must be [B,3,F,H,W], got {tuple(frames.shape)}")
    t, h, w = (int(d) for d in latent.shape[2:])
    f = int(frames.shape[2])
    if f < t:
        raise ValueError(f"{f} frames are fewer than {t} latent frames")
    if int(frames.shape[3]) < SPATIAL_FACTOR * h or int(frames.shape[4]) < SPATIAL_FACTOR * w:
        raise ValueError(f"frames {tuple(frames.shape[3:])} smaller than latent {h}x{w} x {SPATIAL_FACTOR}")
    video = frames[0, :, :, : SPATIAL_FACTOR * h, : SPATIAL_FACTOR * w].float()
    bounds = [round(i * f / t) for i in range(t + 1)]
    per_latent = torch.stack(
        [video[:, bounds[i] : bounds[i + 1]].mean(dim=1) for i in range(t)], dim=1
    )
    pooled = per_latent.reshape(3, t, h, SPATIAL_FACTOR, w, SPATIAL_FACTOR).mean(dim=(3, 5))
    x = latent[0].float().permute(1, 2, 3, 0).reshape(-1, LATENT_CHANNELS)
    y = pooled.permute(1, 2, 3, 0).reshape(-1, 3)
    return x.to("cpu", torch.float64), y.to("cpu", torch.float64)


_FITS: dict[str, LatentRgbFit] = {}


def latent_rgb_fit(output_path: str | None) -> LatentRgbFit | None:
    """The process-wide fit kept under output_path; None when the server saves no outputs."""
    if output_path is None:
        return None
    path = os.path.join(output_path, ".preview", "latent_rgb_fit.json")
    fit = _FITS.get(path)
    if fit is None:
        fit = _FITS[path] = LatentRgbFit(path)
    return fit


def render_preview_jpeg(
    *, latent: torch.Tensor, matrix: torch.Tensor, frames: int = PREVIEW_FRAMES
) -> bytes:
    """A contact sheet of up to ``frames`` evenly spaced frames of latent [24,T,h,w], as JPEG."""
    t, h, w = (int(d) for d in latent.shape[1:])
    count = min(frames, t)
    index = torch.linspace(0, t - 1, count, device=latent.device).round().long()
    picked = latent.index_select(1, index).float().permute(1, 2, 3, 0)
    weights = matrix.to(picked.device)
    rgb = (picked @ weights[:LATENT_CHANNELS] + weights[LATENT_CHANNELS]).clamp_(0, 1)
    pixels = (rgb * 255).round().to(torch.uint8).cpu().numpy()
    columns = min(PREVIEW_COLUMNS, count)
    rows = (count + columns - 1) // columns
    tile_w, tile_h = w * PREVIEW_SCALE, h * PREVIEW_SCALE
    sheet = Image.new("RGB", (columns * tile_w, rows * tile_h))
    for i in range(count):
        tile = Image.fromarray(pixels[i]).resize((tile_w, tile_h), Image.BILINEAR)
        sheet.paste(tile, ((i % columns) * tile_w, (i // columns) * tile_h))
    out = io.BytesIO()
    sheet.save(out, format="JPEG", quality=PREVIEW_JPEG_QUALITY)
    return out.getvalue()


class LivePreview:
    """Sends a preview of the denoised estimate every few seconds of a request's denoise loop."""

    def __init__(
        self,
        *,
        request_id: str,
        matrix: torch.Tensor,
        latent_t: int,
        latent_h: int,
        latent_w: int,
        num_steps: int,
        clock=time.monotonic,
    ) -> None:
        self._request_id = request_id
        self._matrix = matrix
        self._latent_shape = [latent_t, latent_h // 2, latent_w // 2, LATENT_CHANNELS]
        self._num_steps = num_steps
        self._clock = clock
        self._last = clock()

    def on_video_estimate(self, step: int, target_rows: torch.Tensor) -> None:
        """target_rows: the clean-latent estimate of the target video rows, [N, 96]."""
        # The last step's estimate is the output itself, decoded moments later.
        if step + 1 >= self._num_steps or self._clock() - self._last < PREVIEW_MIN_INTERVAL_S:
            return
        self._last = self._clock()
        latent = minimax_h3_unpatchify_video_tokens(
            target_rows, latent_shape=self._latent_shape, patch_size=[1, 2, 2]
        )[0]
        jpeg = render_preview_jpeg(latent=latent, matrix=self._matrix)
        report_preview(self._request_id, "preview", step + 1, self._num_steps, jpeg)
