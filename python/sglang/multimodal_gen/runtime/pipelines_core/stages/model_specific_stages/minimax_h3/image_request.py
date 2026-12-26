# SPDX-License-Identifier: Apache-2.0
"""OpenAI Images API on MiniMax H3: an images request lowered to a t2va still, and its token usage.

/v1/images/generations renders H3 images through the video path (request lowering, pre-queue admission, queue,
final-output validation), as output_mode="still" on /v1/videos does: the image endpoint sends the body built here.
"""

from __future__ import annotations

import math
from typing import Any

from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.constants import (
    MINIMAX_H3_OUTPUT_MODE_STILL,
    MINIMAX_H3_RECOMMENDED_SHORT_EDGE,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.resolved_plan import (
    minimax_h3_resolve_spatial_shape,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.task_profiles import (
    MINIMAX_H3_FINITE_ASPECT_RATIOS,
)

MINIMAX_H3_IMAGE_DEFAULT_ASPECT_RATIO = "16:9"
MINIMAX_H3_IMAGE_MAX_N = 10
# Pixels billed as one output token: MiniMax's H3-Image API reports 4080 output tokens for one 2720x1536 image.
MINIMAX_H3_IMAGE_PIXELS_PER_OUTPUT_TOKEN = 1024

# Image-API fields a still has no use for: refused when sent, so nothing is dropped silently.
_UNSUPPORTED_FIELDS = (
    "width",
    "height",
    "negative_prompt",
    "guidance_scale",
    "true_cfg_scale",
    "max_sequence_length",
    "progressive_mode",
    "diffusers_kwargs",
)
_IMAGE_INPUT_EXTRAS = ("image", "images", "image_url", "input_reference", "reference_url", "conditions", "mask")


def _ratio_pair(ratio: str) -> tuple[int, int]:
    width, height = ratio.split(":")
    return int(width), int(height)


def _canvas(ratio: str, short_edge: int) -> tuple[int, int]:
    ratio_w, ratio_h = _ratio_pair(ratio)
    shape = minimax_h3_resolve_spatial_shape(width=ratio_w, height=ratio_h, base_short_edge=short_edge)
    return shape["width"], shape["height"]


def _accepted_sizes() -> str:
    sizes = []
    for ratio in MINIMAX_H3_FINITE_ASPECT_RATIOS:
        width, height = _canvas(ratio, MINIMAX_H3_RECOMMENDED_SHORT_EDGE)
        sizes.append(f"{ratio} (e.g. {width}x{height})")
    return ", ".join(sizes)


def _aspect_ratio_of(width: int, height: int) -> str | None:
    """The accepted ratio W:H is exactly, else the one H3 resolves to exactly this canvas (1344x768 is 16:9 at 768)."""
    for ratio in MINIMAX_H3_FINITE_ASPECT_RATIOS:
        ratio_w, ratio_h = _ratio_pair(ratio)
        if width * ratio_h == height * ratio_w:
            return ratio
    for ratio in MINIMAX_H3_FINITE_ASPECT_RATIOS:
        if _canvas(ratio, min(width, height)) == (width, height):
            return ratio
    return None


def minimax_h3_target_from_image_size(size: str | None) -> dict[str, Any]:
    """OpenAI size "WxH" -> H3 target {short_edge: min(W, H), aspect_ratio}; None/"auto" -> 16:9 at 768.

    H3 resolves the canvas from the target (32 px grid, about 1 Mpx at most), so a size that is not itself a resolved
    canvas (e.g. 1920x1080) renders at the canvas H3 resolves for it (1344x768); the response reports the delivered
    size.
    """
    if size is None or size.strip().lower() == "auto":
        return {"short_edge": MINIMAX_H3_RECOMMENDED_SHORT_EDGE, "aspect_ratio": MINIMAX_H3_IMAGE_DEFAULT_ASPECT_RATIO}
    parts = size.strip().lower().split("x")
    try:
        if len(parts) != 2:
            raise ValueError
        width, height = int(parts[0]), int(parts[1])
    except ValueError:
        raise ValueError(f"size must be 'WIDTHxHEIGHT' or 'auto', got {size!r}") from None
    if width <= 0 or height <= 0:
        raise ValueError(f"size must be positive, got {size!r}")
    aspect_ratio = _aspect_ratio_of(width, height)
    if aspect_ratio is None:
        divisor = math.gcd(width, height)
        raise ValueError(
            f"size {size!r} has aspect ratio {width // divisor}:{height // divisor}; MiniMax H3 accepts "
            f"{_accepted_sizes()}, or 'auto'"
        )
    return {"short_edge": min(width, height), "aspect_ratio": aspect_ratio}


def minimax_h3_image_request_video_body(request: Any) -> dict[str, Any]:
    """The /v1/videos body (t2va, output_mode="still") that renders an OpenAI images request.

    Text to image only: image inputs would make it fl2va, which does not fit an image server's memory.
    """
    extras = request.model_extra or {}
    task = extras.get("task")
    if task not in (None, "t2va"):
        raise ValueError(f"MiniMax H3 images are text-to-image (task t2va) only, got task={task!r}")
    for name in _IMAGE_INPUT_EXTRAS:
        if extras.get(name):
            raise ValueError(f"MiniMax H3 images take a text prompt only (task t2va): {name} is not supported")
    for name in _UNSUPPORTED_FIELDS:
        if getattr(request, name) is not None:
            raise ValueError(f"{name} is not supported for MiniMax H3 images")
    if request.enable_upscaling or request.enable_teacache:
        raise ValueError("enable_upscaling/enable_teacache are not supported for MiniMax H3 images")
    if request.output_format not in (None, "png"):
        raise ValueError(f"MiniMax H3 images are PNG; output_format={request.output_format!r} is not supported")
    if request.background == "transparent":
        raise ValueError("MiniMax H3 images have no transparent background")
    n = 1 if request.n is None else request.n
    if not 1 <= n <= MINIMAX_H3_IMAGE_MAX_N:
        raise ValueError(f"n must be between 1 and {MINIMAX_H3_IMAGE_MAX_N}, got {n}")
    # The protocol defaults size to 1024x1024; an absent size means H3's default canvas.
    size = request.size if "size" in request.model_fields_set else None
    body: dict[str, Any] = {
        "prompt": request.prompt,
        "task": "t2va",
        "conditions": [],
        "target": minimax_h3_target_from_image_size(size),
        "output_mode": MINIMAX_H3_OUTPUT_MODE_STILL,
        # n stills render with consecutive seeds (seed, seed + 1, ...), as n on /v1/videos does.
        "n": n,
        "seed": request.seed,
    }
    if request.num_inference_steps is not None:
        body["num_inference_steps"] = request.num_inference_steps
    if request.model is not None:
        body["model"] = request.model
    return body


def minimax_h3_image_usage(*, text_tokens: int, image_sizes: list[tuple[int, int]]) -> dict[str, Any]:
    """OpenAI-images usage for H3 stills, for a gateway that bills by tokens.

    - text_tokens: the prompt as the user sent it (before any prompt enhancement), tokenized by H3's text
      tokenizer exactly as the t2va presentation feeds it to the text encoder; counted once however many images.
    - image_tokens: 0, a still takes no reference inputs.
    - output_tokens: ceil(width * height / 1024) per delivered image, summed over the images (MiniMax's H3-Image
      API reports 4080 output tokens for one 2720x1536 image).
    """
    output_tokens = sum(
        math.ceil(int(width) * int(height) / MINIMAX_H3_IMAGE_PIXELS_PER_OUTPUT_TOKEN) for width, height in image_sizes
    )
    return {
        "input_tokens": int(text_tokens),
        "output_tokens": output_tokens,
        "total_tokens": int(text_tokens) + output_tokens,
        "input_tokens_details": {"text_tokens": int(text_tokens), "image_tokens": 0},
    }


def minimax_h3_prompt_text_tokens(prompt: str) -> int:
    """Token count of a t2va prompt under the served checkpoint's text tokenizer (the one admission loads)."""
    from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.admission import (
        _processor,
        _served_model_dir,
    )
    from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.presentation import (
        minimax_h3_text_only_ids,
    )

    return int(minimax_h3_text_only_ids(_processor(_served_model_dir()).tokenizer, prompt).shape[0])


__all__ = [
    "minimax_h3_image_request_video_body",
    "minimax_h3_image_usage",
    "minimax_h3_prompt_text_tokens",
    "minimax_h3_target_from_image_size",
]
