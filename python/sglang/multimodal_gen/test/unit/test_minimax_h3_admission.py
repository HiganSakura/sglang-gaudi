# SPDX-License-Identifier: Apache-2.0
"""High-value task, partition, and public request admission contracts."""

from __future__ import annotations

import os
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from sglang.multimodal_gen.configs.pipeline_configs.minimax_h3 import (
    MiniMaxH3PipelineConfig,
)
from sglang.multimodal_gen.configs.sample.minimax_h3 import MiniMaxH3SamplingParams
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3 import admission
from sglang.multimodal_gen.runtime.utils.server_capacity import ServerCapacityError
from sglang.multimodal_gen.runtime.entrypoints.openai.protocol import (
    VideoGenerationsRequest,
)
from sglang.multimodal_gen.runtime.layers.attention.backends.attention_backend import (
    AttentionRequirements,
)
from sglang.multimodal_gen.runtime.loader.minimax_h3_weights import (
    validate_minimax_h3_checkpoint_variant,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.component_residency import (
    LAYERWISE_OFFLOAD,
    RESIDENT,
)
from sglang.multimodal_gen.runtime.pipelines.minimax_h3_pipeline import (
    MiniMaxH3Pipeline,
)
from sglang.multimodal_gen.runtime.pipelines_core.composed_pipeline_base import (
    ComposedPipelineBase,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.denoising import DenoisingStage
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.release_metadata import (
    MiniMaxH3PartitionAdmissionStage,
    MiniMaxH3ReleaseMetadata,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.request_validation import (
    minimax_h3_validate_canonical_request,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.resolved_plan import (
    minimax_h3_resolve_plan,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.stages.denoising import (
    MiniMaxH3DenoisingStage,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.task_profiles import (
    partition_for_task,
)
from sglang.multimodal_gen.runtime.platforms import (
    AttentionBackendEnum,
    current_platform,
)
from sglang.multimodal_gen.runtime.server_args.server_args import Backend

TARGET = {
    "short_edge": 768,
    "aspect_ratio": "16:9",
    "duration_seconds": 5.0,
}


@pytest.mark.parametrize(
    ("task", "conditions", "partition", "visual", "audio", "chains"),
    [
        ("t2va", [], "fl2va", [], [], []),
        (
            "fl2va",
            [
                {
                    "type": "image",
                    "uri": "file:///first.png",
                    "role": "keyframe",
                    "frame_index": 0,
                },
                {
                    "type": "image",
                    "uri": "file:///last.png",
                    "role": "keyframe",
                    "frame_index": -1,
                },
            ],
            "fl2va",
            [0, 1],
            [],
            ["image.target_canvas", "image.target_canvas"],
        ),
        (
            "ref2va",
            [
                {
                    "type": "image",
                    "uri": "file:///image.png",
                    "role": "reference",
                },
                {
                    "type": "video",
                    "uri": "file:///video.mp4",
                    "role": "reference",
                    "start_time_seconds": 12.5,
                },
                {
                    "type": "audio",
                    "uri": "file:///audio.wav",
                    "role": "reference",
                },
                {
                    "type": "video_audio",
                    "uri": "file:///av.mp4",
                    "role": "reference",
                },
            ],
            "ref2va",
            [0, 1, 3],
            [1, 2, 3],
            [
                "image.reference_preserve",
                "video.reference_preserve",
                "audio",
                "video_audio.reference_preserve",
            ],
        ),
        (
            "ref2va",
            [
                {
                    "type": "image",
                    "uri": "file:///first.png",
                    "role": "keyframe",
                    "frame_index": 0,
                },
                {
                    "type": "image",
                    "uri": "file:///subject.png",
                    "role": "reference",
                },
            ],
            "ref2va",
            [0, 1],
            [],
            ["image.target_canvas", "image.reference_preserve"],
        ),
    ],
)
def test_public_tasks_resolve_to_exact_partition_and_encoder_plan(
    task, conditions, partition, visual, audio, chains
):
    canonical = minimax_h3_validate_canonical_request(
        task=task,
        prompt="contract",
        conditions=conditions,
        target=TARGET,
        seed=0,
    )
    plan = minimax_h3_resolve_plan(canonical)

    assert partition_for_task(task) == partition
    assert plan.task == task
    assert plan.encoders["visual"] == visual
    assert plan.encoders["audio"] == audio
    assert [material.material_chain for material in plan.materials] == chains
    if task == "ref2va":
        assert plan.encoders["qwen"]["ordered_condition_indices"] == [
            index
            for index, condition in enumerate(conditions)
            if condition["role"] == "reference"
        ]
    for index, condition in enumerate(conditions):
        if condition.get("start_time_seconds") is not None:
            assert plan.materials[index].start_time_seconds == 12.5
    assert plan.shape["frame_count"] == 124
    assert plan.shape["video_latent_t"] == 37


def test_ref2va_rejects_keyframes_without_a_reference():
    with pytest.raises(ValueError, match="at least one reference"):
        minimax_h3_validate_canonical_request(
            task="ref2va",
            prompt="contract",
            conditions=[
                {
                    "type": "image",
                    "uri": "file:///first.png",
                    "role": "keyframe",
                    "frame_index": 0,
                }
            ],
            target=TARGET,
        )


@pytest.mark.parametrize(
    ("partition", "tasks"),
    [("fl2va", ["t2va", "fl2va"]), ("ref2va", ["ref2va"])],
)
def test_loaded_weight_partition_admits_only_its_declared_tasks(partition, tasks):
    metadata = MiniMaxH3ReleaseMetadata.from_model_index(
        {
            "_minimax_h3": {
                "schema_version": 1,
                "partition": partition,
                "tasks": tasks,
                "task_aliases": {},
                "sigma_shift_scales": {"video": 12.0, "audio": 3.0},
            }
        }
    )

    assert [metadata.canonical_task(task) for task in tasks] == tasks
    rejected = "ref2va" if partition == "fl2va" else "t2va"
    with pytest.raises(ValueError):
        metadata.canonical_task(rejected)


@pytest.mark.parametrize("weights", [None, "owner/repo/merged_ref2va_int8.safetensors"])
def test_hybrid_override_loads_ref_config_and_admits_all_native_tasks(weights):
    model_index = {
        "_minimax_h3": {
            "schema_version": 1,
            "partition": "ref2va",
            "tasks": ["ref2va"],
            "sigma_shift_scales": {"video": 12.0, "audio": 3.0},
        }
    }
    pipeline = MiniMaxH3Pipeline.__new__(MiniMaxH3Pipeline)
    pipeline.server_args = SimpleNamespace(
        model_variant="hybrid",
        model_subfolder=None,
        component_weights_paths={"transformer": weights} if weights else {},
        transformer_weights_path=None,
    )
    with patch.object(
        ComposedPipelineBase, "_load_config", return_value=model_index
    ) as load:
        if weights is None:
            with pytest.raises(ValueError, match="requires explicit merged weights"):
                pipeline._load_config()
            load.assert_not_called()
            return
        pipeline._load_config()

    assert pipeline.server_args.model_subfolder == "Ref2VA"
    assert model_index["_minimax_h3"]["tasks"] == ["ref2va"]
    validate_minimax_h3_checkpoint_variant([weights], "hybrid")
    stage = MiniMaxH3PartitionAdmissionStage(pipeline.release_metadata)
    for task in ("t2va", "fl2va", "ref2va"):
        batch = SimpleNamespace(
            sampling_params=SimpleNamespace(task=task, quality="lossless"),
            num_inference_steps=50,
        )
        assert (
            stage.forward(batch, SimpleNamespace(minimax_h3_adaln_online=False))
            is batch
        )
    with pytest.raises(ValueError):
        pipeline.release_metadata.canonical_task("unknown")


def test_synthetic_warmup_target_honors_warmup_flags():
    def target(num_frames=None, resolution=None):
        width, height = map(int, (resolution or "896x512").split("x"))
        req = SimpleNamespace(num_frames=17, width=width, height=height)
        server_args = SimpleNamespace(
            warmup_num_frames=num_frames,
            warmup_resolutions=None if resolution is None else [resolution],
        )
        return MiniMaxH3SamplingParams._synthetic_warmup_target(req, server_args)

    assert target() == TARGET
    assert target(num_frames=345) == {**TARGET, "duration_seconds": 345 / 24.0}
    assert target(resolution="768x1344") == {**TARGET, "aspect_ratio": "9:16"}
    assert target(resolution="832x464") == TARGET


def test_duration_admission_accepts_1_to_15_seconds():
    for duration in (1.0, 4.0, 15.0):
        target = {**TARGET, "duration_seconds": duration}
        canonical = minimax_h3_validate_canonical_request(
            task="t2va",
            prompt="duration contract",
            conditions=[],
            target=target,
            seed=0,
        )
        assert canonical["target"]["duration_seconds"] == duration

    for duration in (0.9, 15.1):
        target = {**TARGET, "duration_seconds": duration}
        with pytest.raises(ValueError, match=r"\[1, 15\]"):
            minimax_h3_validate_canonical_request(
                task="t2va",
                prompt="duration contract",
                conditions=[],
                target=target,
                seed=0,
            )


def test_video_adapter_lowers_only_native_fields_and_rejects_cfg():
    request = VideoGenerationsRequest(
        prompt="contract",
        task="t2va",
        conditions=[],
        target=TARGET,
        flow_shift=8.0,
        audio_flow_shift=2.0,
        quality="high",
        imgvid_cond_noise_aug_for_inference=0.75,
        audio_cond_noise_aug_for_inference=0.5,
    )
    generic = {
        "prompt": request.prompt,
        "seed": request.seed,
        "flow_shift": request.flow_shift,
    }

    lowered = MiniMaxH3SamplingParams.lower_video_request_kwargs(request, generic)
    assert lowered == {
        "prompt": "contract",
        "seed": request.seed,
        "task": "t2va",
        "conditions": [],
        "target": TARGET,
        "flow_shift": 8.0,
        "audio_flow_shift": 2.0,
        "quality": "high",
        "imgvid_cond_noise_aug_for_inference": 0.75,
        "audio_cond_noise_aug_for_inference": 0.5,
    }

    with pytest.raises(ValueError):
        MiniMaxH3SamplingParams.lower_video_request_kwargs(
            request, {**generic, "guidance_scale": 7.5}
        )


@pytest.mark.parametrize("bad_quality", ["ultra", "draft", "", 1])
def test_video_adapter_rejects_invalid_quality(bad_quality):
    request = VideoGenerationsRequest(
        prompt="contract",
        task="t2va",
        conditions=[],
        target=TARGET,
        quality=bad_quality,
    )
    with pytest.raises(ValueError, match="quality must be one of"):
        MiniMaxH3SamplingParams.lower_video_request_kwargs(
            request, {"prompt": request.prompt, "seed": request.seed}
        )


class _HopperCapability:
    def to_int(self) -> int:
        return 90


def _quality_server_args():
    return SimpleNamespace(
        attention_backend=None,
        model_variant="fl2va",
        num_gpus=4,
        backend=Backend.AUTO,
        component_attention_backends={},
        enable_breakable_cuda_graph=False,
        enable_torch_compile=False,
        is_dit_layerwise_offload_selected=False,
        minimax_h3_adaln_online=False,
        performance_mode="speed",
        quantization=None,
        transformer_weights_path=None,
        regional_compile=False,
        ring_degree=1,
        sp_degree=4,
        tp_size=1,
        ulysses_degree=4,
        use_fsdp_inference=False,
    )


def test_high_quality_deployment_rejects_transformer_weight_override():
    config = MiniMaxH3PipelineConfig()
    server_args = _quality_server_args()
    server_args.transformer_weights_path = "model.gguf"

    with (
        patch.object(current_platform, "is_cuda", return_value=True),
        patch.object(current_platform, "get_device_name", return_value="NVIDIA H200"),
        patch.object(
            current_platform,
            "get_device_capability",
            return_value=_HopperCapability(),
        ),
        pytest.raises(ValueError, match="transformer_weights_path"),
    ):
        config.validate_quality_deployment(server_args)


def test_high_quality_request_warns_when_bcg_suppresses_cache_dit():
    stage = MiniMaxH3DenoisingStage.__new__(MiniMaxH3DenoisingStage)
    stage.server_args = SimpleNamespace(enable_breakable_cuda_graph=True)
    stage._cache_dit_enabled = False
    batch = SimpleNamespace(
        sampling_params=SimpleNamespace(
            quality="high",
            _explicit_fields={"quality"},
            enable_cache_dit=None,
            cache_dit_params=None,
            enable_spectrum=False,
        )
    )

    with patch(
        "sglang.multimodal_gen.runtime.pipelines_core.stages.denoising."
        "logger.warning_once"
    ) as warning_once:
        stage._maybe_enable_cache_dit(50, batch)

    warning_once.assert_called_once_with(
        "Cache-DiT was requested but is disabled because breakable CUDA graphs "
        "are enabled."
    )


def test_admission_rejects_steps_exceeding_online_adaln_gpu_plans():
    metadata = MiniMaxH3ReleaseMetadata.from_model_index(
        {
            "_minimax_h3": {
                "schema_version": 1,
                "partition": "fl2va",
                "tasks": ["t2va", "fl2va"],
                "task_aliases": {},
                "sigma_shift_scales": {"video": 12.0, "audio": 3.0},
            }
        }
    )
    stage = MiniMaxH3PartitionAdmissionStage(metadata)
    server_args = _quality_server_args()
    server_args.minimax_h3_adaln_online = True
    batch = SimpleNamespace(
        sampling_params=SimpleNamespace(task="t2va", quality="lossless"),
        num_inference_steps=50,
        is_warmup=False,
    )
    with patch.dict(os.environ, {"SGLANG_DIFFUSION_MINIMAX_H3_ADALN_GPU_PLANS": "8"}):
        with pytest.raises(
            ValueError, match="SGLANG_DIFFUSION_MINIMAX_H3_ADALN_GPU_PLANS"
        ):
            stage.forward(batch, server_args)

        batch.num_inference_steps = 9
        assert stage.forward(batch, server_args) is batch


def test_extra_high_quality_does_not_enable_h3_cache_dit():
    stage = MiniMaxH3DenoisingStage.__new__(MiniMaxH3DenoisingStage)
    stage.server_args = SimpleNamespace(enable_breakable_cuda_graph=False)
    stage._cache_dit_enabled = False
    stage._minimax_h3_cache_mode = None
    stage._minimax_h3_quality = "lossless"
    batch = SimpleNamespace(
        sampling_params=SimpleNamespace(
            quality="extra-high",
            _explicit_fields={"quality"},
            enable_cache_dit=None,
            cache_dit_params=None,
            enable_spectrum=False,
        )
    )

    # Even a server-wide generic Cache-DiT default must not turn an explicit
    # fusion-only quality tier into an approximate H3 request.
    with patch.object(DenoisingStage, "_cache_dit_requested", return_value=True):
        stage._maybe_enable_cache_dit(50, batch)

    assert stage._minimax_h3_quality == "extra-high"
    assert stage._minimax_h3_cache_mode is None
    assert not stage._cache_dit_enabled


def test_quality_admission_fails_closed_outside_validated_request():
    metadata = MiniMaxH3ReleaseMetadata.from_model_index(
        {
            "_minimax_h3": {
                "schema_version": 1,
                "partition": "fl2va",
                "tasks": ["t2va", "fl2va"],
                "task_aliases": {},
                "sigma_shift_scales": {"video": 12.0, "audio": 3.0},
            }
        }
    )
    canonical = minimax_h3_validate_canonical_request(
        task="t2va",
        prompt="quality",
        conditions=[],
        target=TARGET,
        seed=0,
    )
    plan = minimax_h3_resolve_plan(canonical)
    batch = SimpleNamespace(
        sampling_params=SimpleNamespace(task="t2va", quality="high"),
        num_inference_steps=50,
        is_warmup=False,
    )
    stage = MiniMaxH3PartitionAdmissionStage(metadata)
    config = MiniMaxH3PipelineConfig()
    server_args = _quality_server_args()
    server_args.pipeline_config = config

    with (
        patch.object(current_platform, "is_cuda", return_value=True),
        patch.object(current_platform, "get_device_name", return_value="NVIDIA H200"),
        patch.object(
            current_platform,
            "get_device_capability",
            return_value=_HopperCapability(),
        ),
        patch(
            "sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages."
            "minimax_h3.release_metadata.minimax_h3_plan_from_batch",
            return_value=plan,
        ),
    ):
        assert stage.forward(batch, server_args) is batch
        batch.num_inference_steps = 40
        with pytest.raises(ValueError, match="validated only"):
            stage.forward(batch, server_args)

    batch.sampling_params.quality = "lossless"
    batch.num_inference_steps = 50
    server_args.attention_backend = "sage_attn"
    assert stage.forward(batch, server_args) is batch

    batch.sampling_params.quality = "extra-high"
    assert stage.forward(batch, server_args) is batch

    batch.sampling_params.quality = "ultra"
    server_args.attention_backend = None
    with pytest.raises(ValueError, match="quality must be one of"):
        stage.forward(batch, server_args)


def test_validate_server_args_requires_packed_varlen_backend():
    config = MiniMaxH3PipelineConfig()
    server_args = SimpleNamespace(
        component_attention_backends={},
        attention_backend="sage_attn",
        ring_degree=1,
        resolve_component_attention_backend=lambda *_names: (None, None),
    )
    with patch(
        "sglang.multimodal_gen.runtime.layers.attention.selector.get_attn_backend"
    ) as get_attn_backend:
        MiniMaxH3PipelineConfig.validate_server_args(config, server_args)
    get_attn_backend.assert_called_once_with(
        128,
        torch.bfloat16,
        selected_attention_backend=AttentionBackendEnum.SAGE_ATTN,
        attention_requirements=AttentionRequirements(packed_varlen=True),
    )
    with patch(
        "sglang.multimodal_gen.runtime.layers.attention.selector.get_attn_backend",
        side_effect=ValueError("does not implement packed varlen attention"),
    ):
        with pytest.raises(ValueError, match="does not implement packed varlen"):
            MiniMaxH3PipelineConfig.validate_server_args(config, server_args)

    server_args.component_attention_backends = {"transformer": "cube_sparse_attn"}
    server_args.resolve_component_attention_backend = lambda *_names: (
        AttentionBackendEnum.CUBE_SPARSE_ATTN,
        "transformer",
    )
    server_args.ring_degree = 2
    with pytest.raises(ValueError, match="ring parallelism requires"):
        MiniMaxH3PipelineConfig.validate_server_args(config, server_args)


def test_validate_server_args_accepts_transformer_backend_override():
    config = MiniMaxH3PipelineConfig()
    server_args = SimpleNamespace(
        component_attention_backends={"transformer": "subblock_sparse_attn"},
        attention_backend="fa",
        attention_backend_config={},
        ring_degree=1,
        resolve_component_attention_backend=lambda *_names: (
            AttentionBackendEnum.SUBBLOCK_SPARSE_ATTN,
            "transformer",
        ),
    )

    with patch(
        "sglang.multimodal_gen.runtime.layers.attention.selector.get_attn_backend"
    ) as get_attn_backend:
        MiniMaxH3PipelineConfig.validate_server_args(config, server_args)
    get_attn_backend.assert_called_once_with(
        128,
        torch.bfloat16,
        selected_attention_backend=AttentionBackendEnum.SUBBLOCK_SPARSE_ATTN,
        attention_requirements=AttentionRequirements(packed_varlen=True),
    )


def test_resolve_transformer_attention_backend_uses_selector_precedence():
    config = MiniMaxH3PipelineConfig()
    subblock = AttentionBackendEnum.SUBBLOCK_SPARSE_ATTN
    fa = AttentionBackendEnum.FA
    sdpa = AttentionBackendEnum.TORCH_SDPA
    cases = (
        ("fa", subblock, None, subblock),
        ("subblock_sparse_attn", fa, None, fa),
        (subblock, None, None, subblock),
        ("fa", subblock, sdpa, sdpa),
    )
    for global_backend, component_backend, forced_backend, expected in cases:
        server_args = SimpleNamespace(
            attention_backend=global_backend,
            resolve_component_attention_backend=lambda *_names: (
                component_backend,
                "transformer" if component_backend is not None else None,
            ),
        )
        with patch(
            "sglang.multimodal_gen.runtime.layers.attention.selector."
            "get_global_forced_attn_backend",
            return_value=forced_backend,
        ):
            resolved = config.resolve_transformer_attention_backend(server_args)
            assert resolved is expected
            assert config.uses_subblock_attention(server_args) is (
                expected is AttentionBackendEnum.SUBBLOCK_SPARSE_ATTN
            )


def test_mps_admission_requires_layerwise_residency_for_every_h3_component():
    config = MiniMaxH3PipelineConfig()
    modes = {
        "transformer": LAYERWISE_OFFLOAD,
        "text_encoder": LAYERWISE_OFFLOAD,
        "video_vae": LAYERWISE_OFFLOAD,
        "audio_vae": LAYERWISE_OFFLOAD,
    }
    server_args = SimpleNamespace(
        component_attention_backends={},
        attention_backend=None,
        enable_torch_compile=False,
        ring_degree=1,
        residency_mode=modes.get,
        resolve_component_attention_backend=lambda *_names: (None, None),
    )

    with patch.object(current_platform, "is_mps", return_value=True):
        MiniMaxH3PipelineConfig.validate_server_args(config, server_args)

        modes["audio_vae"] = RESIDENT
        with pytest.raises(ValueError, match="audio_vae"):
            MiniMaxH3PipelineConfig.validate_server_args(config, server_args)


# Capacity admission: a job too large for this server is refused, or with fit_references its references shrink.
class _Capacity:
    buckets = [3968, 40960]

    def holds(self, live_rows: int) -> bool:
        return live_rows <= self.buckets[-1]


def _rows_by_reference_edge(*, plan, shape, probe_facts, material_shapes):
    # 30k rows of clip plus 4 rows per pixel of reference short edge.
    del plan, shape, probe_facts
    return 30000 + sum(4 * min(s["width"], s["height"]) for s in material_shapes.values())


@pytest.fixture
def server(monkeypatch):
    monkeypatch.setattr(admission, "minimax_h3_live_rows", _rows_by_reference_edge)
    monkeypatch.setattr(admission, "_aot_capacity", lambda directory: _Capacity())
    monkeypatch.setattr("sglang.multimodal_gen.envs.SGLANG_DIFFUSION_HPU_H3_AOT_DIR", "/aot", raising=False)


def _admit(*, fit: bool, edge: int = 2048):
    shapes = {
        0: {"width": edge, "height": edge * 16 // 9, "condition_index": 0},
        1: {"width": edge, "height": edge, "condition_index": 1},
    }
    return admission.minimax_h3_admit(plan=None, shape={}, probe_facts={}, material_shapes=shapes,
                                      image_sources={0: (900.0, 1600.0), 1: (500.0, 500.0)}, fit=fit)


def test_a_job_that_fits_is_unchanged(server):
    shapes, fitted = _admit(fit=True, edge=512)
    assert fitted is None and shapes[0]["width"] == 512


def test_too_large_is_refused_without_fit(server):
    with pytest.raises(ServerCapacityError) as refused:
        _admit(fit=False)
    assert refused.value.max_rows == 40960


def test_fit_shrinks_references_to_the_largest_edge_that_fits(server):
    shapes, fitted = _admit(fit=True)
    # 30000 + 4 * 2 * 1280 = 40240 fits; 1536 would be 42288.
    assert fitted.reference_image_short_edge == 1280
    assert fitted.adjustments() == {"reference_image_short_edge": 1280, "reference_images": 2}
    assert "The 2 reference images were resized to a 1280px short edge" in fitted.notice
    assert (shapes[0]["width"], shapes[0]["height"]) == (1280, 2272)
    assert (shapes[1]["width"], shapes[1]["height"]) == (1280, 1280)


def test_fit_refuses_when_even_the_floor_is_too_large(server, monkeypatch):
    monkeypatch.setattr(_Capacity, "buckets", [3968, 33000])
    with pytest.raises(ServerCapacityError, match="512px"):
        _admit(fit=True)


# A server whose device memory cannot encode 2048px references (TP2) refuses image jobs that fit its rows,
# so the queue sends them to a larger server; with fit_references it shrinks them to its limit instead.
def test_reference_edge_limit_refuses_or_shrinks(server, monkeypatch):
    monkeypatch.setattr("sglang.multimodal_gen.envs.SGLANG_DIFFUSION_HPU_H3_MAX_REFERENCE_SHORT_EDGE", 0, raising=False)
    with pytest.raises(ServerCapacityError, match="no reference images"):
        _admit(fit=False, edge=512)
    monkeypatch.setattr("sglang.multimodal_gen.envs.SGLANG_DIFFUSION_HPU_H3_MAX_REFERENCE_SHORT_EDGE", 1024, raising=False)
    with pytest.raises(ServerCapacityError, match="up to a 1024px short edge"):
        _admit(fit=False)
    shapes, fitted = _admit(fit=True)
    assert fitted.reference_image_short_edge == 1024
    assert min(shapes[0]["width"], shapes[0]["height"]) == 1024


# ===== output_mode="still": the 5-frame clip shape, frame 0 delivered as a PNG with no audio =====

STILL_TARGET = {"short_edge": 768, "aspect_ratio": "16:9"}


def _still_canonical(task="t2va", conditions=(), target=STILL_TARGET, output_mode="still"):
    return minimax_h3_validate_canonical_request(
        task=task,
        prompt="a red fox in snow",
        conditions=list(conditions),
        target=dict(target),
        seed=7,
        output_mode=output_mode,
    )


def test_still_intent_is_explicit_and_excludes_a_duration():
    canonical = _still_canonical()
    assert canonical["output_mode"] == "still"
    assert canonical["target"] == STILL_TARGET
    assert "output_mode" not in _still_canonical(target=TARGET, output_mode=None)
    with pytest.raises(ValueError, match="duration_seconds is not allowed with output_mode='still'"):
        _still_canonical(target={**STILL_TARGET, "duration_seconds": 1.0})
    with pytest.raises(ValueError, match="duration_seconds is required"):
        _still_canonical(output_mode=None)
    with pytest.raises(ValueError, match="output_mode"):
        _still_canonical(output_mode="gif")


@pytest.mark.parametrize(
    ("task", "frame_index", "pixel_index"),
    [("t2va", None, None), ("fl2va", 0, 0), ("fl2va", -1, 4)],
)
def test_still_resolves_the_five_frame_shape(task, frame_index, pixel_index):
    from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.resolved_plan import (
        minimax_h3_shape_is_still,
    )

    conditions = (
        []
        if frame_index is None
        else [{"type": "image", "uri": "/tmp/k.png", "role": "keyframe", "frame_index": frame_index}]
    )
    target = STILL_TARGET if task == "t2va" else {"short_edge": 768, "aspect_ratio": "auto"}
    plan = minimax_h3_resolve_plan(_still_canonical(task=task, conditions=conditions, target=target))
    assert minimax_h3_shape_is_still(plan.shape)
    assert (plan.shape["frame_count"], plan.shape["video_latent_t"]) == (5, 2)
    if pixel_index is not None:
        assert plan.condition_mask["pixel_frame_indices"] == [pixel_index]
    clip = minimax_h3_resolve_plan(_still_canonical(target=TARGET, output_mode=None))
    assert not minimax_h3_shape_is_still(clip.shape)


def test_still_request_is_named_and_saved_as_an_image(monkeypatch):
    import sglang.multimodal_gen.configs.sample.sampling_params as base
    from sglang.multimodal_gen.configs.sample.sampling_params import DataType

    monkeypatch.setattr(base, "resolve_sequence_shard", lambda *args, **kwargs: False)
    pipeline_config = SimpleNamespace(
        task_type=SimpleNamespace(is_image_gen=lambda: False),
        adjust_num_frames=lambda n: n,
    )
    server_args = SimpleNamespace(pipeline_config=pipeline_config, num_gpus=1, comfyui_mode=False)
    for output_mode, data_type, name in ((None, DataType.VIDEO, "job.mp4"), ("still", DataType.IMAGE, "job.png")):
        params = MiniMaxH3SamplingParams(prompt="p", output_mode=output_mode)
        params.data_type = DataType.VIDEO
        params.output_file_name = "job"
        params.adjust_frames = False
        params._adjust_visual_fields(server_args, pipeline_config)
        assert (params.data_type, params.output_file_name) == (data_type, name)


def test_a_five_frame_warmup_runs_as_a_still():
    def target(num_frames):
        req = SimpleNamespace(num_frames=17, width=896, height=512)
        server_args = SimpleNamespace(warmup_num_frames=num_frames, warmup_resolutions=None)
        return MiniMaxH3SamplingParams._synthetic_warmup_target(req, server_args)

    assert "duration_seconds" not in target(5)
    assert target(49)["duration_seconds"] == 49 / 24.0


def test_still_probe_accepts_only_a_png_of_the_canvas(tmp_path):
    from PIL import Image

    from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.video_adapter import (
        _probe_minimax_h3_still_fields,
    )

    png = tmp_path / "still.png"
    Image.new("RGB", (1344, 768)).save(png, format="PNG")
    assert _probe_minimax_h3_still_fields(str(png), expected_size=(1344, 768)) == {"size": "1344x768", "seconds": "0"}
    with pytest.raises(RuntimeError, match="size does not match"):
        _probe_minimax_h3_still_fields(str(png), expected_size=(1280, 720))
    jpeg = tmp_path / "jpeg.png"
    Image.new("RGB", (64, 64)).save(jpeg, format="JPEG")
    with pytest.raises(RuntimeError, match="must be a PNG"):
        _probe_minimax_h3_still_fields(str(jpeg))
    garbage = tmp_path / "garbage.png"
    garbage.write_bytes(b"not an image")
    with pytest.raises(RuntimeError, match="not a readable image"):
        _probe_minimax_h3_still_fields(str(garbage))


def test_still_decoder_keeps_frame_zero_without_audio():
    from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import OutputBatch
    from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.stages.decoding import (
        MiniMaxH3DecodingStage,
    )

    frames = torch.arange(5, dtype=torch.float32).view(1, 1, 5, 1, 1).expand(1, 3, 5, 2, 2)
    server_args = SimpleNamespace(pipeline_config=SimpleNamespace(post_decoding=lambda x, _args: x))
    batch = SimpleNamespace(trajectory_timesteps=None, trajectory_latents=None, rollout_trajectory_data=None,
                            metrics=None)
    out = MiniMaxH3DecodingStage._still_output(batch, server_args=server_args, visual_frames=frames)
    assert tuple(out.output.shape) == (1, 3, 1, 2, 2)
    assert torch.all(out.output == 0)
    assert out.audio is None
    stage = MiniMaxH3DecodingStage.__new__(MiniMaxH3DecodingStage)
    assert stage.verify_output(out, None).is_valid()
    clip_without_audio = OutputBatch(output=torch.zeros(1, 3, 5, 2, 2), audio=None)
    assert not stage.verify_output(clip_without_audio, None).is_valid()
