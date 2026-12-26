# SPDX-License-Identifier: Apache-2.0
"""MiniMax H3 on /v1/images/generations: OpenAI size -> H3 target, the still request body, and usage."""

import pytest

from sglang.multimodal_gen.configs.sample.minimax_h3 import MiniMaxH3SamplingParams
from sglang.multimodal_gen.configs.sample.sampling_params import SamplingParams
from sglang.multimodal_gen.runtime.entrypoints.openai.protocol import (
    ImageGenerationsRequest,
    ImageResponse,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.image_request import (
    minimax_h3_image_request_video_body,
    minimax_h3_image_usage,
    minimax_h3_target_from_image_size,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.resolved_plan import (
    minimax_h3_resolve_spatial_shape,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.task_profiles import (
    MINIMAX_H3_FINITE_ASPECT_RATIOS,
)


@pytest.mark.parametrize(
    ("size", "target", "canvas"),
    [
        (None, {"short_edge": 768, "aspect_ratio": "16:9"}, (1344, 768)),
        ("auto", {"short_edge": 768, "aspect_ratio": "16:9"}, (1344, 768)),
        ("1344x768", {"short_edge": 768, "aspect_ratio": "16:9"}, (1344, 768)),
        ("1024x1024", {"short_edge": 1024, "aspect_ratio": "1:1"}, (1024, 1024)),
        ("768x1344", {"short_edge": 768, "aspect_ratio": "9:16"}, (768, 1344)),
        ("1024x768", {"short_edge": 768, "aspect_ratio": "4:3"}, (1024, 768)),
        ("1920x1080", {"short_edge": 1080, "aspect_ratio": "16:9"}, (1344, 768)),
    ],
)
def test_size_maps_to_target_and_canvas(size, target, canvas):
    assert minimax_h3_target_from_image_size(size) == target
    ar_w, ar_h = map(int, target["aspect_ratio"].split(":"))
    shape = minimax_h3_resolve_spatial_shape(width=ar_w, height=ar_h, base_short_edge=target["short_edge"])
    assert (shape["width"], shape["height"]) == canvas


def test_every_advertised_canvas_maps_back_to_its_ratio_and_canvas():
    # The 400 lists each ratio's canvas at 768; a client that sends one must get exactly that canvas.
    for ratio in MINIMAX_H3_FINITE_ASPECT_RATIOS:
        ar_w, ar_h = map(int, ratio.split(":"))
        shape = minimax_h3_resolve_spatial_shape(width=ar_w, height=ar_h, base_short_edge=768)
        target = minimax_h3_target_from_image_size(f"{shape['width']}x{shape['height']}")
        assert target["aspect_ratio"] == ratio
        again = minimax_h3_resolve_spatial_shape(width=ar_w, height=ar_h, base_short_edge=target["short_edge"])
        assert (again["width"], again["height"]) == (shape["width"], shape["height"])


def test_size_with_unaccepted_ratio_lists_accepted_sizes():
    with pytest.raises(ValueError) as exc:
        minimax_h3_target_from_image_size("1536x1024")
    message = str(exc.value)
    assert "3:2" in message
    assert "16:9 (e.g. 1344x768)" in message and "1:1" in message and "21:9" in message


@pytest.mark.parametrize("size", ["1024", "axb", "0x768", "1024x-1", "1x2x3"])
def test_malformed_size_is_rejected(size):
    with pytest.raises(ValueError):
        minimax_h3_target_from_image_size(size)


def test_usage_arithmetic():
    # MiniMax's H3-Image API: one 2720x1536 image is 4080 output tokens.
    assert minimax_h3_image_usage(text_tokens=7, image_sizes=[(2720, 1536)]) == {
        "input_tokens": 7,
        "output_tokens": 4080,
        "total_tokens": 4087,
        "input_tokens_details": {"text_tokens": 7, "image_tokens": 0},
    }
    # ceil per image, summed: 1344*768/1024 = 1008; 1000*1000/1024 = 976.5625 -> 977.
    usage = minimax_h3_image_usage(text_tokens=3, image_sizes=[(1344, 768), (1344, 768), (1000, 1000)])
    assert usage["output_tokens"] == 1008 + 1008 + 977
    assert usage["total_tokens"] == 3 + 1008 + 1008 + 977
    usage_model = ImageResponse(id="x", data=[], usage=usage).usage
    assert usage_model.input_tokens_details.text_tokens == 3
    assert usage_model.input_tokens_details.image_tokens == 0


def test_video_body_is_a_t2va_still():
    request = ImageGenerationsRequest(prompt="a cat", size="1024x1024", n=2, seed=42)
    assert minimax_h3_image_request_video_body(request) == {
        "prompt": "a cat",
        "task": "t2va",
        "conditions": [],
        "target": {"short_edge": 1024, "aspect_ratio": "1:1"},
        "output_mode": "still",
        "n": 2,
        "seed": 42,
    }
    # The protocol's default size (1024x1024) is not a requested size: absent means H3's default canvas.
    body = minimax_h3_image_request_video_body(ImageGenerationsRequest(prompt="a cat"))
    assert body["target"] == {"short_edge": 768, "aspect_ratio": "16:9"}


@pytest.mark.parametrize(
    "fields",
    [
        {"task": "fl2va"},
        {"image_url": "http://x/y.png"},
        {"conditions": [{"type": "image"}]},
        {"output_format": "jpeg"},
        {"background": "transparent"},
        {"negative_prompt": "blurry"},
        {"n": 11},
        {"n": 0},
    ],
)
def test_video_body_rejects_what_a_t2va_still_cannot_serve(fields):
    with pytest.raises(ValueError):
        minimax_h3_image_request_video_body(ImageGenerationsRequest(prompt="a cat", **fields))


def test_sampling_params_hooks():
    assert SamplingParams.lower_image_request_to_video(ImageGenerationsRequest(prompt="x")) is None
    assert SamplingParams.image_edits_refusal() is None
    assert MiniMaxH3SamplingParams.lower_image_request_to_video(ImageGenerationsRequest(prompt="x"))["task"] == "t2va"
    assert "t2va" in MiniMaxH3SamplingParams.image_edits_refusal()
    assert MiniMaxH3SamplingParams.default_image_response_format() == "b64_json"
