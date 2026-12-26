# SPDX-License-Identifier: Apache-2.0
"""H3 Spectrum packing helpers and sampling-param gates."""

from __future__ import annotations

import pytest
import torch

from sglang.multimodal_gen.configs.sample.minimax_h3 import MiniMaxH3SamplingParams
from sglang.multimodal_gen.runtime.cache.spectrum import (
    H3_SPECTRUM_HISTORY_SIZE,
    blend_h3_spectrum_prediction,
    local_target_hidden,
    target_audio_video_span,
)


def test_target_span_uses_contiguous_audio_before_video():
    audio_pos = torch.tensor([4, 5, 6, 7, 8, 9])
    infer_out_pos = torch.tensor([10, 11, 12, 13])
    start, stop, video_stop = target_audio_video_span(audio_pos, infer_out_pos)
    assert (start, stop, video_stop) == (4, 10, 14)


def test_target_span_drops_earlier_ref_audio_gap():
    audio_pos = torch.tensor([1, 2, 8, 9])
    infer_out_pos = torch.tensor([10, 11])
    start, stop, video_stop = target_audio_video_span(audio_pos, infer_out_pos)
    assert (start, stop, video_stop) == (8, 10, 12)


def test_local_target_hidden_is_rank_local_view():
    hidden = torch.arange(20, dtype=torch.float32).unsqueeze(-1).expand(20, 3).clone()
    sliced = local_target_hidden(
        hidden, audio_start=4, video_stop=10, row_start=0, row_stop=20
    )
    assert sliced is not None
    local, start, stop = sliced
    assert start == 4 and stop == 10
    assert local.shape == (6, 3)


def test_blend_holds_audio_and_mixes_video():
    predicted = torch.ones(6, 2)
    last_audio = torch.full((2, 2), 3.0)
    last_video = torch.full((4, 2), 5.0)
    out = blend_h3_spectrum_prediction(
        predicted.clone(),
        n_audio=2,
        last_audio=last_audio,
        last_video=last_video,
        audio_blend=0.0,
        video_blend=0.5,
    )
    assert torch.equal(out[:2], last_audio)
    assert torch.allclose(out[2:], torch.full((4, 2), 3.0))


def test_h3_sampling_params_reject_quality_high_with_spectrum():
    with pytest.raises(ValueError, match="enable_spectrum cannot be combined"):
        MiniMaxH3SamplingParams(
            prompt="cat",
            enable_spectrum=True,
            quality="high",
        )


def test_h3_sampling_params_default_history_is_comfy_window():
    params = MiniMaxH3SamplingParams(prompt="cat", enable_spectrum=True)
    assert params.spectrum_params is not None
    assert params.spectrum_params.history_size == H3_SPECTRUM_HISTORY_SIZE


def test_h3_sampling_params_keep_explicit_history_size():
    params = MiniMaxH3SamplingParams(
        prompt="cat",
        enable_spectrum=True,
        spectrum_params={"history_size": 6},
    )
    assert params.spectrum_params.history_size == 6


def test_h3_video_requests_declare_spectrum_fields():
    fields = MiniMaxH3SamplingParams.video_request_extra_fields()
    assert {"enable_spectrum", "spectrum_params"} <= fields


@pytest.mark.parametrize("storage_dtype", [torch.float32, torch.bfloat16])
def test_forecast_is_the_ridge_fit(storage_dtype):
    """The weighted sum of the stored features equals evaluating the explicit ridge fit, over a wrapped window."""
    from sglang.multimodal_gen.runtime.cache.spectrum import ChebyshevForecaster

    torch.manual_seed(0)
    steps = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 15, 21]
    features = {s: (torch.randn(16, 8) + 0.2 * s).to(storage_dtype) for s in steps}
    forecaster = ChebyshevForecaster(
        M=4, K=8, lam=0.1, num_steps=50, feature_shape=(16, 8), storage_dtype=storage_dtype
    )
    for s in steps:
        forecaster.update(float(s), features[s])
    kept = steps[-8:]
    design = forecaster._build_design(forecaster._taus(torch.tensor(kept, dtype=torch.float64)))
    h = torch.stack([features[s].double().flatten() for s in kept])
    xtx = design.T @ design + 0.1 * torch.eye(design.shape[1], dtype=torch.float64)
    coef = torch.linalg.solve(xtx, design.T @ h)
    x_star = forecaster._build_design(forecaster._taus(torch.tensor([28.0], dtype=torch.float64)))
    expected = (x_star @ coef).reshape(16, 8)
    predicted = forecaster.predict(28.0)
    assert predicted.dtype == storage_dtype
    tolerance = 1e-5 if storage_dtype == torch.float32 else 1e-2
    assert ((predicted.double() - expected).norm() / expected.norm()).item() < tolerance


def test_server_spectrum_default_and_opt_outs(monkeypatch):
    from types import SimpleNamespace

    import sglang.multimodal_gen.runtime.server_args as server_args_mod
    from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.video_adapter import (
        MiniMaxH3VideoModelAdapter,
    )
    from sglang.multimodal_gen.runtime.server_args import ServerArgs

    def lowered(spectrum, **kwargs):
        args = SimpleNamespace(minimax_h3_spectrum=spectrum)
        args.minimax_h3_spectrum_params = lambda: ServerArgs.minimax_h3_spectrum_params(args)
        monkeypatch.setattr(server_args_mod, "get_global_server_args", lambda: args)
        MiniMaxH3VideoModelAdapter._apply_server_spectrum_default(kwargs)
        return kwargs

    on = {"warmup_steps": 11, "window_size": 5.0, "flex_window": 1.0}
    assert lowered("11,5,1.0") == {"enable_spectrum": True, "spectrum_params": on}
    # A request's own params refine the default schedule.
    assert lowered("11,5,1.0", spectrum_params={"warmup_steps": 8})["spectrum_params"]["warmup_steps"] == 8
    # Opt-outs: explicit enable_spectrum, a quality level, Cache-DiT; and no server default.
    assert lowered("11,5,1.0", enable_spectrum=False) == {"enable_spectrum": False}
    assert "enable_spectrum" not in lowered("11,5,1.0", quality="lossless")
    assert "enable_spectrum" not in lowered("11,5,1.0", enable_cache_dit=True)
    assert lowered(None) == {}
    with pytest.raises(ValueError, match="WARMUP,WINDOW,FLEX"):
        lowered("11,5")


def test_sparse_attention_request_field():
    assert "sparse_attention_dense_steps" in MiniMaxH3SamplingParams.video_request_extra_fields()
    assert MiniMaxH3SamplingParams(prompt="cat", sparse_attention_dense_steps=11).sparse_attention_dense_steps == 11
    for bad in (-1, True, 1.5):
        with pytest.raises(ValueError, match="sparse_attention_dense_steps"):
            MiniMaxH3SamplingParams(prompt="cat", sparse_attention_dense_steps=bad)
