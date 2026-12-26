# SPDX-License-Identifier: Apache-2.0
"""Packed rows of a resolved MiniMax H3 job, and whether this server's AOT recipes hold them.

Computed in the HTTP process before the job is queued, from the pre-queue plan and probe facts, with the same
formulas the stages use (packed_sequence.minimax_h3_packed_sequence_ref2va_blocks, the ref2va presentation, the
Qwen3-VL resize). Where a stage's count depends on decoded media (reference audio latents, reference-video frames)
it takes the cap the stage applies (a reference video counts as long as the clip), so it errs high: a refusal can be
spurious by a few hundred rows near a server's largest bucket.
"""

from __future__ import annotations

import functools
import json
import math
import os
from typing import Any

import msgspec

from sglang.multimodal_gen.configs.models.dits.minimax_h3 import (
    MINIMAX_H3_PACKED_SEQUENCE_ALIGNMENT,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.time_request import (
    minimax_h3_align_frame_count,
    minimax_h3_video_latent_t,
)
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger
from sglang.multimodal_gen.runtime.utils.server_capacity import ServerCapacityError

logger = init_logger(__name__)

# packed_sequence._PATCH_H/_W over the VAE's 16x spatial latent; audio rows are 2 channels a latent step.
_PIXELS_PER_ROW_EDGE = 32
_AUDIO_ROWS_PER_STEP = 2
# Audio latents run at 40 Hz (time_request.minimax_h3_audio_latent_t); +2 covers the encoder's edge rounding.
_AUDIO_STEPS_PER_SECOND = 40.0
_AUDIO_STEP_SLACK = 2
# reference_encoding.minimax_h3_sample_reference_video_frames: 24 fps sampled at 2 fps, frames paired.
_QWEN_VIDEO_STRIDE = 12
_QWEN_TEMPORAL_PATCH = 2


def _visual_rows(width: int, height: int) -> int:
    return (int(height) // _PIXELS_PER_ROW_EDGE) * (int(width) // _PIXELS_PER_ROW_EDGE)


def _audio_rows(seconds: float) -> int:
    if seconds <= 0:
        return 0
    steps = math.ceil(seconds * _AUDIO_STEPS_PER_SECOND) + _AUDIO_STEP_SLACK
    return steps * _AUDIO_ROWS_PER_STEP


class _Processor:
    """Tokenizer and Qwen3-VL resize limits of the served checkpoint (CPU only)."""

    def __init__(self, model_dir: str) -> None:
        from transformers import AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(os.path.join(model_dir, "tokenizer"))
        processor_dir = os.path.join(model_dir, "processor")
        with open(os.path.join(processor_dir, "preprocessor_config.json")) as f:
            image = json.load(f)
        with open(os.path.join(processor_dir, "video_preprocessor_config.json")) as f:
            video = json.load(f)
        self.image = (int(image["patch_size"]), int(image["merge_size"]), image["size"])
        self.video = (int(video["patch_size"]), int(video["merge_size"]), int(video["temporal_patch_size"]), video["size"])

    def image_tokens(self, *, width: int, height: int) -> int:
        from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize

        patch, merge, size = self.image
        h, w = smart_resize(height, width, factor=patch * merge, min_pixels=size["shortest_edge"],
                            max_pixels=size["longest_edge"])
        return (h // patch) * (w // patch) // (merge * merge)

    def video_blocks(self, *, frames: int, width: int, height: int) -> tuple[list[int], list[float]]:
        from transformers.models.qwen3_vl.video_processing_qwen3_vl import smart_resize

        patch, merge, temporal, size = self.video
        sampled = math.ceil(frames / _QWEN_VIDEO_STRIDE)
        h, w = smart_resize(sampled, height, width, temporal_factor=temporal, factor=patch * merge,
                            min_pixels=size["shortest_edge"], max_pixels=size["longest_edge"])
        ts = [i * _QWEN_VIDEO_STRIDE / 24.0 for i in range(sampled)]
        ts += [ts[-1]] * ((-len(ts)) % _QWEN_TEMPORAL_PATCH)
        stamps = [(ts[i] + ts[i + _QWEN_TEMPORAL_PATCH - 1]) / 2 for i in range(0, len(ts), _QWEN_TEMPORAL_PATCH)]
        per_block = (h // patch) * (w // patch) // (merge * merge)
        return [per_block] * len(stamps), stamps


@functools.lru_cache(maxsize=2)
def _processor(model_dir: str) -> _Processor:
    return _Processor(model_dir)


def _served_model_dir() -> str:
    from sglang.multimodal_gen.runtime.pipelines.minimax_h3_pipeline import MiniMaxH3Pipeline
    from sglang.multimodal_gen.runtime.server_args import get_global_server_args

    args = get_global_server_args()
    subfolder = args.model_subfolder
    if subfolder is None and args.model_variant is not None:
        subfolder = MiniMaxH3Pipeline.model_subfolder_for_variant(args.model_variant)
    return os.path.join(args.model_path, subfolder) if subfolder else args.model_path


def _ref2va_text_rows(*, processor: _Processor, plan: Any, probe_facts: dict, material_shapes: dict,
                      video_frames: int) -> int:
    """Length of the positive ref2va presentation (stages/text_encoding.py _encode_ref2va)."""
    from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.presentation import (
        minimax_h3_ref2va_video_presentation,
    )

    labels: list[tuple[str, int]] = []
    counters = {"image": 0, "audio": 0, "video": 0}
    image_tokens: list[int] = []
    video_tokens: list[list[int]] = []
    video_stamps: list[list[float]] = []
    for material in plan.materials:
        chain = material.material_chain
        index = int(material.condition_index)
        if chain == "image.reference_preserve":
            counters["image"] += 1
            labels.append(("image", counters["image"]))
            shape = material_shapes[index]
            image_tokens.append(processor.image_tokens(width=int(shape["width"]), height=int(shape["height"])))
        elif chain == "audio":
            counters["audio"] += 1
            labels.append(("audio", counters["audio"]))
        elif chain in ("video.reference_preserve", "video_audio.reference_preserve"):
            if chain == "video_audio.reference_preserve" or bool(probe_facts[index].get("has_audio")):
                counters["audio"] += 1
                labels.append(("audio", counters["audio"]))
            counters["video"] += 1
            labels.append(("video", counters["video"]))
            shape = material_shapes[index]
            tokens, stamps = processor.video_blocks(frames=video_frames, width=int(shape["width"]),
                                                    height=int(shape["height"]))
            video_tokens.append(tokens)
            video_stamps.append(stamps)
    ids, _ = minimax_h3_ref2va_video_presentation(
        processor.tokenizer,
        prompt=plan.prompt,
        condition_labels=labels,
        image_token_count=(image_tokens[0] if len(image_tokens) == 1 else image_tokens) or None,
        video_block_token_counts=video_tokens or None,
        video_block_timestamps=video_stamps or None,
    )
    return int(ids.shape[0])


def _reference_rows(*, plan: Any, probe_facts: dict, material_shapes: dict, max_seconds: float,
                    video_frames: int) -> int:
    """Reference blocks (packed_sequence ref_blocks); audio is capped at the clip length as audio_encoding does."""
    rows = 0
    for material in plan.materials:
        chain = material.material_chain
        index = int(material.condition_index)
        facts = probe_facts[index]
        if chain == "image.reference_preserve":
            shape = material_shapes[index]
            rows += _visual_rows(int(shape["width"]), int(shape["height"]))
        elif chain == "audio":
            available = float(facts["audio_duration_seconds"]) - float(material.start_time_seconds)
            rows += _audio_rows(min(available, max_seconds))
        elif chain in ("video.reference_preserve", "video_audio.reference_preserve"):
            shape = material_shapes[index]
            latent_t = minimax_h3_video_latent_t(minimax_h3_align_frame_count(video_frames))
            rows += latent_t * _visual_rows(int(shape["width"]), int(shape["height"]))
            if chain == "video_audio.reference_preserve" or bool(facts.get("has_audio")):
                rows += _audio_rows(max_seconds)
    return rows


def minimax_h3_live_rows(*, plan: Any, shape: dict, probe_facts: dict, material_shapes: dict) -> int | None:
    """Upper bound of the job's live packed rows, or None for a task this does not model (fl2va)."""
    if plan.task not in ("ref2va", "t2va"):
        return None
    processor = _processor(_served_model_dir())
    frame_count = int(shape["frame_count"])
    max_seconds = frame_count / float(shape["fps"])
    frame_rows = _visual_rows(int(shape["width"]), int(shape["height"]))
    video_rows = minimax_h3_video_latent_t(frame_count) * frame_rows
    audio_rows = int(shape["audio_latent_t"]) * _AUDIO_ROWS_PER_STEP
    keyframes = sum(1 for m in plan.materials if m.material_chain == "image.target_canvas")
    if plan.task == "t2va":
        from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.presentation import (
            minimax_h3_text_only_ids,
        )

        text_rows = int(minimax_h3_text_only_ids(processor.tokenizer, plan.prompt).shape[0])
        return text_rows + video_rows + audio_rows
    # A reference video is cut to the clip's frame count (reference_encoding._reference_video_target_frame_count).
    text_rows = _ref2va_text_rows(processor=processor, plan=plan, probe_facts=probe_facts,
                                  material_shapes=material_shapes, video_frames=frame_count)
    ref_rows = _reference_rows(plan=plan, probe_facts=probe_facts, material_shapes=material_shapes,
                               max_seconds=max_seconds, video_frames=frame_count)
    return text_rows + keyframes * frame_rows + ref_rows + audio_rows + video_rows


class _AotCapacity:
    """Bucket sizes of the AOT recipes this server runs (minimax_h3_aot.MiniMaxH3AotBlocks.buckets)."""

    def __init__(self, directory: str) -> None:
        with open(os.path.join(directory, "manifest.json")) as f:
            manifest = json.load(f)
        row_kind = "attention_qkv" if manifest.get("flash_tiles") else "attention"
        self.directory = directory
        self.key_tail = int(manifest["key_tail"])
        self.buckets = sorted({int(r["rows"]) for r in manifest["recipes"] if r["kind"] == row_kind})
        if not self.buckets:
            raise ValueError(f"{directory}/manifest.json has no {row_kind} recipes")

    def holds(self, live_rows: int) -> bool:
        rows = -(-live_rows // MINIMAX_H3_PACKED_SEQUENCE_ALIGNMENT) * MINIMAX_H3_PACKED_SEQUENCE_ALIGNMENT
        return any(b >= rows and live_rows > b - self.key_tail for b in self.buckets)


@functools.lru_cache(maxsize=2)
def _aot_capacity(directory: str) -> _AotCapacity:
    return _AotCapacity(directory)


class MiniMaxH3Fit(msgspec.Struct, frozen=True, kw_only=True):
    """What admission changed so the job fits this server: a sentence for the user, and the same as fields."""

    notice: str
    reference_image_short_edge: int
    reference_images: int

    def adjustments(self) -> dict:
        return {"reference_image_short_edge": self.reference_image_short_edge,
                "reference_images": self.reference_images}


# Reference-image short edges tried, largest first, when a job may be fitted; 512 is an arbitrary floor.
_FIT_SHORT_EDGES = (1792, 1536, 1280, 1024, 768, 512)


def _shrunk_reference_images(*, material_shapes: dict, image_sources: dict, short_edge: int) -> dict:
    from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.reference_encoding import (
        minimax_h3_resolve_reference_image_shape,
    )

    shrunk = dict(material_shapes)
    for index, (width, height) in image_sources.items():
        resolved = minimax_h3_resolve_reference_image_shape(width=width, height=height, short_edge=short_edge)
        shrunk[index] = {**resolved, "condition_index": index}
    return shrunk


def _refuse(*, rows: int, capacity: _AotCapacity, fitted: bool) -> ServerCapacityError:
    hint = ("even with reference images shrunk to a 512px short edge; a shorter clip or fewer references fits"
            if fitted else "a shorter clip or fewer or smaller references fits")
    return ServerCapacityError(
        f"this job needs up to {rows} packed rows; this server runs {capacity.buckets[0]}-{capacity.buckets[-1]} ({hint})",
        rows=rows,
        max_rows=capacity.buckets[-1],
    )


def _refuse_images(*, rows: int, capacity: _AotCapacity, max_edge: int) -> ServerCapacityError:
    what = "no reference images" if max_edge <= 0 else f"reference images up to a {max_edge}px short edge"
    return ServerCapacityError(
        f"this server's device memory encodes {what}; the job's references are larger",
        rows=rows,
        max_rows=capacity.buckets[-1],
    )


def _images_fit(*, material_shapes: dict, image_sources: dict, max_edge: int | None) -> bool:
    if max_edge is None or not image_sources:
        return True
    return all(min(int(material_shapes[i]["width"]), int(material_shapes[i]["height"])) <= max_edge
               for i in image_sources)


def minimax_h3_admit(*, plan: Any, shape: dict, probe_facts: dict, material_shapes: dict, image_sources: dict,
                     fit: bool, server_warmup: bool = False) -> tuple[dict, MiniMaxH3Fit | None]:
    """The material shapes this server runs the job with, and what was changed to fit it (None: nothing).

    Raises ServerCapacityError when this server's AOT recipes cannot run the job. With ``fit``, reference images
    (``image_sources``: condition index -> source width, height) are shrunk step by step until the job fits.
    """
    from sglang.multimodal_gen import envs

    directory = envs.SGLANG_DIFFUSION_HPU_H3_AOT_DIR
    if directory is None:
        return material_shapes, None
    capacity = _aot_capacity(str(directory))
    # The server's own warm-up runs on fresh device memory and must start the server: no reference limit.
    max_edge = None if server_warmup else envs.SGLANG_DIFFUSION_HPU_H3_MAX_REFERENCE_SHORT_EDGE
    rows = minimax_h3_live_rows(plan=plan, shape=shape, probe_facts=probe_facts, material_shapes=material_shapes)
    if rows is None:
        return material_shapes, None
    images_fit = _images_fit(material_shapes=material_shapes, image_sources=image_sources, max_edge=max_edge)
    if capacity.holds(rows) and images_fit:
        logger.info("MiniMax H3 job admitted: up to %d live packed rows (AOT buckets to %d)", rows, capacity.buckets[-1])
        return material_shapes, None
    if not fit or not image_sources:
        if not images_fit:
            raise _refuse_images(rows=rows, capacity=capacity, max_edge=max_edge)
        raise _refuse(rows=rows, capacity=capacity, fitted=False)
    full_rows = rows
    for short_edge in _FIT_SHORT_EDGES:
        if max_edge is not None and short_edge > max_edge:
            continue
        shrunk = _shrunk_reference_images(material_shapes=material_shapes, image_sources=image_sources,
                                          short_edge=short_edge)
        rows = minimax_h3_live_rows(plan=plan, shape=shape, probe_facts=probe_facts, material_shapes=shrunk)
        if capacity.holds(rows):
            count = len(image_sources)
            notice = (f"{'The reference image was' if count == 1 else f'The {count} reference images were'} resized to a "
                      f"{short_edge}px short edge (from 2048px) so this job fits the render server.")
            logger.info("MiniMax H3 job fitted: %d -> %d live packed rows (AOT buckets to %d): %s", full_rows, rows,
                        capacity.buckets[-1], notice)
            return shrunk, MiniMaxH3Fit(notice=notice, reference_image_short_edge=short_edge,
                                        reference_images=count)
    if max_edge is not None and max_edge < _FIT_SHORT_EDGES[-1]:
        raise _refuse_images(rows=rows, capacity=capacity, max_edge=max_edge)
    raise _refuse(rows=rows, capacity=capacity, fitted=True)
