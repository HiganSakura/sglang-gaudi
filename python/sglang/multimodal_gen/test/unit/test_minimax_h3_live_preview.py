import io

import pytest
import torch
from PIL import Image

from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.live_preview import (
    LatentRgbFit,
    LivePreview,
    latent_rgb_pairs,
    render_preview_jpeg,
)
from sglang.multimodal_gen.runtime.utils.request_cancel import (
    cancel_requested,
    clear_cancel_mark,
    is_marked_cancelled,
    mark_cancelled,
)
from sglang.multimodal_gen.runtime.utils.request_progress import (
    ProgressCalibration,
    ProgressEvent,
    ProgressTracker,
)


def _decode_like(latent: torch.Tensor, weights: torch.Tensor, frames_per_latent: int = 4) -> torch.Tensor:
    """Frames a linear 'VAE' would give: each latent pixel -> a 16x16 block, each latent frame -> N frames."""
    rgb = torch.einsum("bcthw,cd->bdthw", latent, weights[:24]) + weights[24].view(1, 3, 1, 1, 1)
    frames = rgb.repeat_interleave(frames_per_latent, dim=2)
    return frames.repeat_interleave(16, dim=3).repeat_interleave(16, dim=4)


def test_fit_recovers_a_linear_latent_to_rgb_map(tmp_path):
    torch.manual_seed(0)
    weights = torch.randn(25, 3) * 0.1
    latent = torch.randn(1, 24, 3, 6, 10)
    frames = _decode_like(latent, weights)
    assert tuple(frames.shape) == (1, 3, 12, 96, 160)

    path = str(tmp_path / ".preview" / "fit.json")
    fit = LatentRgbFit(path)
    assert fit.matrix() is None, "no preview before a finished render"
    fit.accumulate(latent=latent, frames=frames)
    fit.save()
    reloaded = LatentRgbFit(path)
    assert reloaded.renders == 1
    torch.testing.assert_close(reloaded.matrix(), weights, atol=1e-3, rtol=1e-3)


def test_pairs_reject_fewer_frames_than_latent_frames():
    """A decode of 124 frames for 31 latent frames (not 4*(T-1)+1) broke the first fit in production."""
    latent = torch.randn(1, 24, 31, 2, 2)
    x, y = latent_rgb_pairs(latent=latent, frames=torch.rand(1, 3, 124, 32, 32))
    assert x.shape == (31 * 4, 24) and y.shape == (31 * 4, 3)
    with pytest.raises(ValueError, match="fewer"):
        latent_rgb_pairs(latent=latent, frames=torch.zeros(1, 3, 30, 32, 32))


def test_preview_is_a_contact_sheet_jpeg():
    matrix = torch.zeros(25, 3)
    matrix[24] = torch.tensor([1.0, 0.0, 0.0])  # every pixel red
    jpeg = render_preview_jpeg(latent=torch.zeros(24, 10, 6, 10), matrix=matrix)
    image = Image.open(io.BytesIO(jpeg))
    # 8 frames, 4 columns x 2 rows, each latent 10x6 upscaled x2.
    assert image.size == (4 * 20, 2 * 12)
    r, g, b = image.convert("RGB").getpixel((5, 5))
    assert r > 200 and g < 60 and b < 60


def test_live_preview_sends_at_most_every_few_seconds_and_not_on_the_last_step(monkeypatch):
    sent = []
    monkeypatch.setattr(
        "sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.live_preview.report_preview",
        lambda request_id, stage, step, total, jpeg: sent.append((request_id, step, total)),
    )
    now = [0.0]
    preview = LivePreview(
        request_id="r1", matrix=torch.zeros(25, 3), latent_t=2, latent_h=4, latent_w=4, num_steps=5, clock=lambda: now[0]
    )
    rows = torch.zeros(2 * 2 * 2, 96)
    for step in range(5):
        now[0] += 2.0
        preview.on_video_estimate(step, rows)
    # t=2 (too soon), t=4 sent, t=6 too soon, t=8 sent, t=10 is the last step.
    assert sent == [("r1", 2, 5), ("r1", 4, 5)]


def test_tracker_keeps_the_latest_preview_until_the_request_finishes(tmp_path):
    tracker = ProgressTracker(ProgressCalibration(None))
    tracker.register("r1", "kind")
    assert tracker.on_event(ProgressEvent(request_id="r1", stage="s", step=1, total=5)) is not None
    assert tracker.on_event(ProgressEvent(request_id="r1", stage="preview", step=2, total=5, preview=b"jpg1")) is None
    tracker.on_event(ProgressEvent(request_id="r1", stage="preview", step=3, total=5, preview=b"jpg2"))
    assert tracker.preview("r1") == b"jpg2"
    assert tracker.fields("r1")["progress_stage"] == "s", "a preview is not a progress checkpoint"
    tracker.finish("r1", succeeded=True)
    assert tracker.preview("r1") is None


def test_cancel_marks(tmp_path):
    out = str(tmp_path)
    assert not cancel_requested(output_path=out, request_id="r1")
    mark_cancelled(out, "r1")
    assert is_marked_cancelled(out, "r1")
    assert cancel_requested(output_path=out, request_id="r1")
    clear_cancel_mark(out, "r1")
    assert not cancel_requested(output_path=out, request_id="r1")
    with pytest.raises(ValueError):
        mark_cancelled(out, "../etc")
