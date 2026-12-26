"""SeedVR2-7B video upscale server: one Gaudi2 card, model resident, jobs one at a time (sub2api's video queue).

  devtools/hpu/seedvr2/serve.sh --module 7 --port 30270      # sets up the environment, then runs this file

  GET  /health                     200 {"status": "ok"} once the model is loaded (503 before)
  POST /v1/videos                  {"model": "seedvr2-upscale", "input_video_url": URL, "resolution": "1080p"|"2k"|"4k"}
  GET  /v1/videos/{id}             status, progress, size, seconds, error, inference_time_s
  GET  /v1/videos/{id}/content     the H.264 mp4 (source audio copied, same frames and duration as the input)
  POST /v1/videos/{id}/cancel      200 + the job; a queued job ends at once, a running one at its next stage or
                                   chunk; either ends status "failed", error.code "cancelled". 409 once ended
  GET  /v1/videos/{id}/preview     image/jpeg: a middle frame of the latest finished chunk of a running job; 404
                                   {"detail": "No live preview"} before the first chunk and once the job ended

The cancel and preview contracts are the MiniMax-H3 server's (multimodal_gen/runtime/entrypoints/openai/video_api.py).
The input is downloaded and probed inside POST, so a bad URL, a non-video or a clip over 16 s is a 400 there. Jobs
wait FIFO (at most QUEUE_CAP, then 503). Outputs and their job records live in --output-dir for 24 h.
"""

from __future__ import annotations

import argparse
import io
import json
import logging
import os
import subprocess
import sys
import threading
import time
import uuid

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from starlette.concurrency import run_in_threadpool

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import plan  # noqa: E402
from jobs import CANCELLED_CODE, CANCELLED_MESSAGE, ApiError, Job, JobCancelled, JobStore, PreviewStore  # noqa: E402

log = logging.getLogger("seedvr2.server")
CLEANUP_PERIOD_S = 600
DOWNLOAD_DEADLINE_S = 300
MODEL = "7b"
COLOR = "wavelet"
PREVIEW_MAX_EDGE = 960  # pixels, long edge; arbitrary
PREVIEW_JPEG_QUALITY = 85


def _seconds(duration: float) -> str:
    return str(round(duration, 3))


# ----------------------------------------------------------------------------------------------------------------
# Submission: download, probe, size.
# ----------------------------------------------------------------------------------------------------------------
def _download(url: str, dest: str) -> None:
    import httpx

    deadline = time.monotonic() + DOWNLOAD_DEADLINE_S
    try:
        with httpx.stream("GET", url, timeout=httpx.Timeout(60, connect=15), follow_redirects=True) as r:
            if r.status_code != 200:
                raise plan.RequestError(f"input_video_url returned HTTP {r.status_code}", "download_failed")
            if int(r.headers.get("content-length") or 0) > plan.MAX_INPUT_BYTES:
                raise plan.RequestError("input video is larger than 500 MiB", "input_too_large")
            size = 0
            with open(dest, "wb") as f:
                for block in r.iter_bytes(1 << 20):
                    size += len(block)
                    if size > plan.MAX_INPUT_BYTES:
                        raise plan.RequestError("input video is larger than 500 MiB", "input_too_large")
                    if time.monotonic() > deadline:
                        raise plan.RequestError(f"download took over {DOWNLOAD_DEADLINE_S} s", "download_failed")
                    f.write(block)
    except httpx.HTTPError as e:
        raise plan.RequestError(f"cannot download input_video_url: {e}", "download_failed") from None


def _probe(path: str) -> dict:
    from upscale import probe

    try:
        return probe(path)
    except (subprocess.CalledProcessError, json.JSONDecodeError):
        raise plan.RequestError("input is not a readable video", "invalid_video") from None


def submit(store: JobStore, body: object) -> Job:
    url, resolution = plan.parse_request(body)
    store.reserve()
    job_id = f"video_{uuid.uuid4().hex}"
    input_path = os.path.join(store.input_dir, f"{job_id}.mp4")
    try:
        _download(url, input_path)
        width, height, duration = plan.check_probe(_probe(input_path))
        out_w, out_h = plan.output_size(width, height, plan.RESOLUTIONS[resolution])
        plan.max_chunk_frames(out_w, out_h)  # rejects outputs no chunk fits
    except BaseException:
        store.release()
        if os.path.exists(input_path):
            os.remove(input_path)
        raise
    job = Job(id=job_id, resolution=resolution, created_at=int(time.time()), width=out_w, height=out_h,
              seconds=_seconds(duration), input_path=input_path,
              output_path=os.path.join(store.output_dir, f"{job_id}.mp4"))
    store.enqueue(job)
    log.info("queued %s %s %dx%d -> %dx%d %.3f s from %s", job_id, resolution, width, height, out_w, out_h,
             duration, url)
    return job


# ----------------------------------------------------------------------------------------------------------------
# Worker: the one thread that touches the card.
# ----------------------------------------------------------------------------------------------------------------
def load_model():
    import seedvr2_hpu

    seedvr2_hpu.setup("hpu")
    return seedvr2_hpu.Upscaler(device="hpu", vae_split=4, vae_conv_max_mem=0.5, model=MODEL)


def preview_jpeg(sr, ref01) -> bytes:
    """One frame, sr [3, H, W] in about [-1, 1] and its bicubic reference in [0, 1], as the JPEG of the preview:
    shrunk to PREVIEW_MAX_EDGE, then the job's colour fix against the reference at that size."""
    import torch.nn.functional as F
    from PIL import Image

    import upscale as up

    h, w = sr.shape[-2:]
    scale = min(1.0, PREVIEW_MAX_EDGE / max(h, w))
    size = (max(2, round(h * scale)), max(2, round(w * scale)))
    small = [F.interpolate(x[None].float(), size=size, mode="area") for x in (sr, ref01)]
    frame = up.to_uint8(up.color_fix(small[0], small[1].clamp(0, 1), COLOR))[0]
    buf = io.BytesIO()
    Image.fromarray(frame).save(buf, format="JPEG", quality=PREVIEW_JPEG_QUALITY)
    return buf.getvalue()


def upscale_job(model, store: JobStore, previews: PreviewStore, job: Job) -> dict:
    """Run one job's pipeline (upscale.py's, chunked by plan.plan_ranges); returns stage timings. Raises
    JobCancelled between stages and chunks once the job's cancel was requested."""
    import upscale as up

    timings: dict = {}
    t0 = time.perf_counter()
    frames, fps = up.read_frames(job.input_path)
    t = len(frames)
    ref01 = up.bicubic(frames, (job.height, job.width))
    del frames
    video, (h, w) = up.pad16(ref01 * 2 - 1)
    ranges = plan.plan_ranges(t, job.width, job.height)
    timings.update(frames=t, ranges=ranges, read_resize_s=time.perf_counter() - t0)
    store.set_progress(job, 5)
    store.check_cancelled(job)

    def on_range(i, _stats, out):
        store.set_progress(job, 5 + 85 * (i + 1) // len(ranges))
        store.check_cancelled(job)
        s, e = ranges[i]
        mid = (e - s) // 2
        previews.put(job.id, preview_jpeg(out[mid, :, :h, :w], ref01[s + mid]))

    t1 = time.perf_counter()
    outs, stats = up.run_ranges(model, video, ranges, on_range=on_range,
                                checkpoint=lambda: store.check_cancelled(job))
    timings.update(model_s=time.perf_counter() - t1, chunks=stats)
    del video
    t1 = time.perf_counter()
    sr = up.blend(t, ranges, outs)[:, :, :h, :w]
    del outs
    sr = up.color_fix(sr, ref01, COLOR, device="hpu")
    del ref01
    timings["blend_color_s"] = time.perf_counter() - t1
    store.set_progress(job, 93)
    store.check_cancelled(job)
    t1 = time.perf_counter()
    tmp = job.output_path + ".part.mp4"
    up.write_video(up.to_uint8(sr), fps, tmp, job.input_path)
    del sr
    check = up.check_duration(job.input_path, tmp)
    os.replace(tmp, job.output_path)
    timings.update(encode_mux_s=time.perf_counter() - t1, duration_check=check)
    return timings


def run_job(model, store: JobStore, previews: PreviewStore, job: Job) -> None:
    t0 = time.perf_counter()
    seconds = timings = error = None
    try:
        timings = upscale_job(model, store, previews, job)
        seconds = _seconds(timings["duration_check"]["out_duration"])
    except JobCancelled:
        error = ApiError(CANCELLED_MESSAGE, CANCELLED_CODE)
    except Exception as e:
        log.exception("job %s failed", job.id)
        error = ApiError(f"{type(e).__name__}: {e}")
    store.finish(job, error=error, inference_time_s=round(time.perf_counter() - t0, 3), seconds=seconds,
                 timings=timings)
    previews.drop(job.id)
    stale = [job.input_path, job.output_path + ".part.mp4"]
    if job.status != "completed":  # also a job cancelled after its last safe point
        stale.append(job.output_path)
    for path in stale:
        if os.path.exists(path):
            os.remove(path)
    log.info("%s %s in %.1f s: %s", job.status, job.id, job.inference_time_s,
             json.dumps(timings) if job.error is None else job.error.message)


def worker_loop(store: JobStore, previews: PreviewStore, ready: threading.Event) -> None:
    try:
        t0 = time.perf_counter()
        model = load_model()
        log.info("model %s loaded in %.1f s", MODEL, time.perf_counter() - t0)
    except BaseException:
        log.exception("model load failed")
        os._exit(1)
    ready.set()
    while True:
        run_job(model, store, previews, store.next())


def cleanup_loop(store: JobStore) -> None:
    while True:
        try:
            store.expire(time.time())
        except Exception:
            log.exception("cleanup failed")
        time.sleep(CLEANUP_PERIOD_S)


# ----------------------------------------------------------------------------------------------------------------
# HTTP.
# ----------------------------------------------------------------------------------------------------------------
def build_app(store: JobStore, previews: PreviewStore, ready: threading.Event):
    app = FastAPI(title="SeedVR2 upscale")

    def error(status: int, message: str, code: str) -> JSONResponse:
        return JSONResponse({"error": {"message": message, "code": code}}, status_code=status)

    def h3_error(status: int, message: str, code: str) -> JSONResponse:
        """This server's error body plus the H3 server's "detail" (what the gateway logs for cancel and preview)."""
        return JSONResponse({"detail": message, "error": {"message": message, "code": code}}, status_code=status)

    @app.get("/health")
    def health():
        if not ready.is_set():
            return JSONResponse({"status": "loading"}, status_code=503)
        return {"status": "ok"}

    @app.post("/v1/videos")
    async def create(request: Request):
        try:
            body = await request.json()
        except ValueError:
            return error(400, "request body must be JSON", "invalid_request")
        try:
            job = await run_in_threadpool(submit, store, body)
        except plan.RequestError as e:
            return error(e.status, e.message, e.code)
        return {"id": job.id, "object": "video", "status": job.status, "resolution": job.resolution,
                "created_at": job.created_at}

    @app.get("/v1/videos/{video_id}")
    def retrieve(video_id: str):
        job = store.get(video_id)
        if job is None:
            return error(404, f"no video {video_id}", "not_found")
        return job.public()

    @app.get("/v1/videos/{video_id}/content")
    def content(video_id: str):
        job = store.get(video_id)
        if job is None:
            return error(404, f"no video {video_id}", "not_found")
        if job.status != "completed":
            return error(409, f"video {video_id} is {job.status}", "video_not_ready")
        return FileResponse(job.output_path, media_type="video/mp4", filename=f"{video_id}.mp4")

    @app.post("/v1/videos/{video_id}/cancel")
    def cancel(video_id: str):
        try:
            return store.cancel(video_id).public()
        except plan.RequestError as e:
            return h3_error(e.status, e.message, e.code)

    @app.get("/v1/videos/{video_id}/preview")
    def preview(video_id: str):
        jpeg = previews.get(video_id)
        if jpeg is None:
            return h3_error(404, "No live preview", "no_preview")
        return Response(content=jpeg, media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    return app


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--output-dir", help="default /data/seedvr2/outputs-<module>")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    module = os.environ.get("HABANA_VISIBLE_MODULES", "")
    if not module or "," in module:
        raise SystemExit("set HABANA_VISIBLE_MODULES to one module id")
    from upscale import PRODUCTION_MODULES

    if module in PRODUCTION_MODULES:
        raise SystemExit(f"module {module} serves production")
    store = JobStore(args.output_dir or f"/data/seedvr2/outputs-{module}")
    previews = PreviewStore()
    ready = threading.Event()
    threading.Thread(target=worker_loop, args=(store, previews, ready), name="seedvr2-worker", daemon=True).start()
    threading.Thread(target=cleanup_loop, args=(store,), name="seedvr2-cleanup", daemon=True).start()
    import uvicorn

    uvicorn.run(build_app(store, previews, ready), host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
