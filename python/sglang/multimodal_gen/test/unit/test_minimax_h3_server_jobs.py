# SPDX-License-Identifier: Apache-2.0
"""The H3 server's job admission: busy refusal (429), images visible and cancellable as jobs, and a
video-only partition refusing images before anything is queued."""

import asyncio
import types

import pytest
from fastapi import HTTPException

from sglang.multimodal_gen.configs.sample.minimax_h3 import MiniMaxH3SamplingParams
from sglang.multimodal_gen.runtime.entrypoints.openai import image_api, video_api
from sglang.multimodal_gen.runtime.entrypoints.openai.stores import VIDEO_STORE
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3 import (
    release_metadata,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.release_metadata import (
    MiniMaxH3ReleaseMetadata,
    minimax_h3_check_served_task,
)
from sglang.multimodal_gen.runtime.server_args import server_args as server_args_module
from sglang.multimodal_gen.runtime.utils.request_cancel import (
    RequestCancelled,
    is_marked_cancelled,
)


@pytest.fixture(autouse=True)
def _clean_store(tmp_path, monkeypatch):
    VIDEO_STORE._items.clear()
    monkeypatch.setattr(video_api, "_ADMITTING", 0)
    monkeypatch.setattr(server_args_module, "_global_server_args", types.SimpleNamespace(output_path=str(tmp_path), max_queued_video_jobs=0))
    yield
    VIDEO_STORE._items.clear()


def _args(depth=0):
    return types.SimpleNamespace(max_queued_video_jobs=depth)


def test_busy_server_refuses_new_jobs_with_429():
    async def run():
        args = _args()
        assert await video_api.reserve_video_admission(args) is None, "an idle server takes the job"
        refused = await video_api.reserve_video_admission(args)
        assert refused is not None, "the place is reserved while the first is admitted"
        await video_api.release_video_admission()

        await VIDEO_STORE.upsert("running", {"id": "running", "status": "in_progress", "created_at": 1})
        refused = await video_api.reserve_video_admission(args)
        assert refused.status_code == 429
        assert refused.headers["Retry-After"] == str(video_api.VIDEO_BUSY_RETRY_AFTER_S)
        body = refused.body.decode()
        assert '"code":"server_busy"' in body and '"active_jobs":1' in body and '"capacity":1' in body

        # A configured waiting place admits one more, not two.
        deeper = _args(depth=1)
        assert await video_api.reserve_video_admission(deeper) is None
        assert (await video_api.reserve_video_admission(deeper)).status_code == 429
        await video_api.release_video_admission()

        # Finished jobs do not count.
        await VIDEO_STORE.update_fields("running", {"status": "completed"})
        assert await video_api.active_video_jobs() == 0
        assert await video_api.reserve_video_admission(args) is None

    asyncio.run(run())


def test_image_on_the_video_path_is_a_listed_cancellable_job(monkeypatch):
    started = asyncio.Event()

    async def run():
        sampling = types.SimpleNamespace(width=1344, height=768, quality="lossless", enable_spectrum=True,
                                         enable_cache_dit=None, cleanup_video_request=lambda batch: None)
        monkeypatch.setattr(image_api, "_build_video_sampling_params", lambda request_id, req: sampling)

        async def admit(server_args, sampling_params, trace_headers):
            return object(), None

        async def generate(batch, scheduler_batches):
            started.set()
            # The denoise loop stops at its next step once the job is marked cancelled.
            for _ in range(200):
                if is_marked_cancelled(server_args_module._global_server_args.output_path, "img-1"):
                    raise RequestCancelled("cancelled by request")
                await asyncio.sleep(0.01)
            raise AssertionError("never cancelled")

        monkeypatch.setattr(image_api, "admit_video_request", admit)
        monkeypatch.setattr(image_api, "run_admitted_video_request", generate)
        monkeypatch.setattr(image_api, "VideoGenerationsRequest", lambda **kw: types.SimpleNamespace(**kw))
        request = types.SimpleNamespace(headers={})
        task = asyncio.create_task(
            image_api._generate_through_video_path(
                "img-1", {"prompt": "a cat"}, output_dir="/tmp", server_args=types.SimpleNamespace(served_model_name="minimax-h3-image"),
                raw_request=request,
            )
        )
        await started.wait()
        # Visible with the videos, and it is the server's work (a new video is refused meanwhile).
        listed = await video_api.list_videos(after=None, limit=None, order="desc")
        assert [(v.id, v.status) for v in listed.data] == [("img-1", "in_progress")]
        assert listed.data[0].action == {"kind": "image", "endpoint": "/v1/images/generations"}
        assert (await video_api.reserve_video_admission(_args())).status_code == 429
        # Cancellable like a video.
        await video_api.cancel_video("img-1")
        with pytest.raises(RequestCancelled):
            await task
        job = await VIDEO_STORE.get("img-1")
        assert job["status"] == "failed" and job["error"]["code"] == "cancelled"
        assert await video_api.active_video_jobs() == 0

    asyncio.run(run())


def _ref2va_metadata():
    return MiniMaxH3ReleaseMetadata(schema_version=1, partition="ref2va", tasks=("ref2va",), task_aliases={},
                                    video_sigma_shift=12.0, audio_sigma_shift=3.0)


def test_video_only_partition_refuses_images_and_t2va_before_queueing(monkeypatch):
    monkeypatch.setattr(release_metadata, "minimax_h3_served_release_metadata", _ref2va_metadata)
    with pytest.raises(ValueError, match="not served by MiniMax H3 partition 'ref2va'"):
        minimax_h3_check_served_task("t2va")
    minimax_h3_check_served_task("ref2va")
    refusal = MiniMaxH3SamplingParams.image_requests_refusal()
    assert "partition 'ref2va'" in refusal and "does not serve images" in refusal

    # /v1/images/generations answers 400 at once: nothing lowered, admitted or listed.
    monkeypatch.setattr(image_api, "resolve_sampling_params_cls", lambda args: MiniMaxH3SamplingParams)
    monkeypatch.setattr(image_api, "get_global_server_args", lambda: types.SimpleNamespace(output_path=None))

    def never(*a, **k):
        raise AssertionError("must not get this far")

    monkeypatch.setattr(MiniMaxH3SamplingParams, "lower_image_request_to_video", classmethod(never))
    with pytest.raises(HTTPException) as exc:
        asyncio.run(image_api.generations(types.SimpleNamespace(prompt="a cat"), types.SimpleNamespace(headers={})))
    assert exc.value.status_code == 400
    assert "does not serve images" in exc.value.detail
    assert VIDEO_STORE._items == {}


def test_image_server_partition_serves_images(monkeypatch):
    fl2va = MiniMaxH3ReleaseMetadata(schema_version=1, partition="fl2va", tasks=("t2va", "fl2va"), task_aliases={},
                                     video_sigma_shift=12.0, audio_sigma_shift=3.0)
    monkeypatch.setattr(release_metadata, "minimax_h3_served_release_metadata", lambda: fl2va)
    assert MiniMaxH3SamplingParams.image_requests_refusal() is None
    minimax_h3_check_served_task("t2va")


def test_out_of_range_list_limit_is_a_400_not_an_empty_page():
    with pytest.raises(HTTPException) as exc:
        asyncio.run(video_api.list_videos(after=None, limit=200, order="desc"))
    assert exc.value.status_code == 400 and "1..100" in exc.value.detail


def test_job_reports_the_quality_it_renders():
    """A job said "standard" whatever it rendered: a paid all-steps render must read as such."""

    def job(**sampling):
        base = dict(width=1344, height=768, num_frames=121, fps=24, quality="lossless", enable_spectrum=False,
                    enable_cache_dit=None, output_file_path=lambda: "/tmp/out.mp4")
        return video_api._video_job_from_sampling("j", types.SimpleNamespace(model="m"), types.SimpleNamespace(**{**base, **sampling}), "m")

    assert (job()["quality"], job()["step_skipping"]) == ("lossless", "none")
    assert job(enable_spectrum=True)["step_skipping"] == "spectrum"
    assert job(quality="high", enable_cache_dit=True)["quality"] == "high"
    assert job(quality="high", enable_cache_dit=True)["step_skipping"] == "cache-dit"
