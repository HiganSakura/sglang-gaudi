"""Unit tests for jobs.py and the server's cancel / preview endpoints (no torch, no card):
python -m unittest devtools/hpu/seedvr2/test_jobs.py"""

import os
import sys
import tempfile
import threading
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import jobs  # noqa: E402
import plan  # noqa: E402

CANCELLED = {"message": "cancelled by request", "code": "cancelled"}


class StoreCase(unittest.TestCase):
    def setUp(self):
        self._dir = tempfile.TemporaryDirectory()
        self.addCleanup(self._dir.cleanup)
        self.store = jobs.JobStore(self._dir.name)

    def _enqueue(self, name: str) -> jobs.Job:
        self.store.reserve()
        input_path = os.path.join(self.store.input_dir, f"{name}.mp4")
        with open(input_path, "wb") as f:
            f.write(b"x")
        job = jobs.Job(id=name, resolution="1080p", created_at=1, width=1890, height=1080, seconds="5.0",
                       input_path=input_path, output_path=os.path.join(self._dir.name, f"{name}.mp4"))
        self.store.enqueue(job)
        return job

    def _cancel_error(self, job_id: str) -> plan.RequestError:
        with self.assertRaises(plan.RequestError) as cm:
            self.store.cancel(job_id)
        return cm.exception


class TestCancel(StoreCase):
    def test_queued_job_ends_at_once_and_leaves_the_queue(self):
        a, b, c = (self._enqueue(n) for n in "abc")
        self.assertIs(self.store.cancel("b"), b)
        self.assertEqual((b.status, b.public()["error"]), ("failed", CANCELLED))
        self.assertIsNotNone(b.completed_at)
        self.assertFalse(os.path.exists(b.input_path))
        self.assertIs(self.store.next(), a)
        self.assertIs(self.store.next(), c)  # b is never started
        self.assertEqual(a.status, "in_progress")

    def test_cancelled_queued_job_frees_its_queue_slot(self):
        for i in range(jobs.QUEUE_CAP):
            self._enqueue(f"j{i}")
        with self.assertRaises(plan.RequestError) as cm:
            self.store.reserve()
        self.assertEqual((cm.exception.status, cm.exception.code), (503, "queue_full"))
        self.store.cancel("j3")
        self.store.reserve()

    def test_running_job_stops_at_its_next_safe_point(self):
        self._enqueue("a")
        job = self.store.next()
        self.store.check_cancelled(job)  # not requested: no raise
        self.assertEqual(self.store.cancel("a").public()["status"], "in_progress")
        self.store.cancel("a")  # repeated cancel of a running job is still 200
        with self.assertRaises(jobs.JobCancelled):
            self.store.check_cancelled(job)
        self.store.finish(job, error=jobs.ApiError(jobs.CANCELLED_MESSAGE, jobs.CANCELLED_CODE), inference_time_s=1.5)
        self.assertEqual((job.status, job.public()["error"], job.inference_time_s), ("failed", CANCELLED, 1.5))

    def test_cancel_after_the_last_safe_point_still_ends_cancelled(self):
        self._enqueue("a")
        job = self.store.next()
        self.store.cancel("a")
        self.store.finish(job, error=None, inference_time_s=9.0, seconds="5.0", timings={"frames": 1})
        self.assertEqual((job.status, job.public()["error"]), ("failed", CANCELLED))
        self.assertLess(job.progress, 100)

    def test_cancel_wins_over_a_failure(self):
        self._enqueue("a")
        job = self.store.next()
        self.store.cancel("a")
        self.store.finish(job, error=jobs.ApiError("RuntimeError: boom"), inference_time_s=1.0)
        self.assertEqual(job.public()["error"], CANCELLED)

    def test_ended_and_unknown_jobs_are_refused(self):
        for name, error in (("done", None), ("bad", jobs.ApiError("RuntimeError: boom"))):
            self._enqueue(name)
            job = self.store.next()
            self.store.finish(job, error=error, inference_time_s=1.0, seconds="5.0", timings={})
            e = self._cancel_error(name)
            self.assertEqual((e.status, e.code), (409, "video_not_running"))
            self.assertIn(job.status, e.message)
        self.assertEqual(self.store.get("done").status, "completed")
        self.assertEqual(self.store.get("done").progress, 100)
        self.assertEqual(self.store.get("bad").public()["error"], {"message": "RuntimeError: boom"})
        self.assertEqual((self._cancel_error("nope").status, self._cancel_error("nope").code), (404, "not_found"))
        self._enqueue("c")
        self.store.cancel("c")
        self.assertEqual(self._cancel_error("c").status, 409)  # second cancel of an ended job

    def test_a_stale_cancel_does_not_hit_the_next_job(self):
        self._enqueue("a")
        self._enqueue("b")
        a = self.store.next()
        self.store.cancel("a")
        self.store.finish(a, error=None, inference_time_s=1.0)
        b = self.store.next()
        self.store.check_cancelled(b)
        self.store.finish(b, error=None, inference_time_s=1.0, seconds="5.0", timings={})
        self.assertEqual(b.status, "completed")

    def test_cancelled_job_survives_a_restart_as_cancelled(self):
        self._enqueue("a")
        self.store.cancel("a")
        self._enqueue("b")  # left queued: the restart fails it
        again = jobs.JobStore(self._dir.name)
        self.assertEqual(again.get("a").public()["error"], CANCELLED)
        self.assertEqual(again.get("b").public()["error"], {"message": "server restarted"})


class TestPreviewStore(unittest.TestCase):
    def test_latest_wins_and_drop_forgets(self):
        p = jobs.PreviewStore()
        self.assertIsNone(p.get("a"))
        p.put("a", b"1")
        p.put("b", b"x")
        p.put("a", b"2")
        self.assertEqual((p.get("a"), p.get("b")), (b"2", b"x"))
        p.drop("a")
        p.drop("a")  # dropping twice is fine
        self.assertEqual((p.get("a"), p.get("b")), (None, b"x"))


class TestHttp(StoreCase):
    """The endpoints and the worker's job wrapper, with the model pipeline replaced."""

    def setUp(self):
        super().setUp()
        import server
        from fastapi.testclient import TestClient

        self.server = server
        self.previews = jobs.PreviewStore()
        self.client = TestClient(server.build_app(self.store, self.previews, threading.Event()))

    def _run(self, pipeline) -> jobs.Job:
        job = self.store.next()
        with mock.patch.object(self.server, "upscale_job", pipeline):
            self.server.run_job(None, self.store, self.previews, job)
        return job

    def test_unknown_job(self):
        r = self.client.post("/v1/videos/nope/cancel")
        self.assertEqual((r.status_code, r.json()["error"]["code"], r.json()["detail"]),
                         (404, "not_found", "no video nope"))
        r = self.client.get("/v1/videos/nope/preview")
        self.assertEqual((r.status_code, r.json()["detail"]), (404, "No live preview"))

    def test_cancel_queued(self):
        self._enqueue("a")
        r = self.client.post("/v1/videos/a/cancel")
        self.assertEqual((r.status_code, r.json()["status"], r.json()["error"]), (200, "failed", CANCELLED))
        self.assertEqual(self.client.get("/v1/videos/a").json()["error"], CANCELLED)
        r = self.client.post("/v1/videos/a/cancel")
        self.assertEqual((r.status_code, r.json()["error"]["code"]), (409, "video_not_running"))
        self.assertEqual(self.client.get("/v1/videos/a/content").status_code, 409)

    def test_cancel_running_then_next_job_runs(self):
        a, b = self._enqueue("a"), self._enqueue("b")
        seen = {}

        def pipeline(_model, store, previews, job):
            previews.put(job.id, b"\xff\xd8jpeg")
            r = self.client.get(f"/v1/videos/{job.id}/preview")
            seen["preview"] = (r.status_code, r.headers["content-type"], r.headers["cache-control"], r.content)
            seen["cancel"] = self.client.post(f"/v1/videos/{job.id}/cancel")
            with open(job.output_path + ".part.mp4", "wb") as f:
                f.write(b"partial")
            store.check_cancelled(job)
            raise AssertionError("the safe point did not stop the job")

        self._run(pipeline)
        self.assertEqual(seen["preview"], (200, "image/jpeg", "no-store", b"\xff\xd8jpeg"))
        self.assertEqual((seen["cancel"].status_code, seen["cancel"].json()["status"]), (200, "in_progress"))
        got = self.client.get("/v1/videos/a").json()
        self.assertEqual((got["status"], got["error"]), ("failed", CANCELLED))
        self.assertEqual(self.client.get("/v1/videos/a/preview").status_code, 404)  # ended: no live preview
        self.assertEqual(os.listdir(self.store.input_dir), ["b.mp4"])
        self.assertFalse(os.path.exists(a.output_path + ".part.mp4"))

        def completes(_model, _store, _previews, job):
            with open(job.output_path, "wb") as f:
                f.write(b"mp4")
            return {"duration_check": {"out_duration": 5.0417}}

        self._run(completes)
        got = self.client.get("/v1/videos/b").json()
        self.assertEqual((got["status"], got["progress"], got["seconds"], got["error"]),
                         ("completed", 100, "5.042", None))
        self.assertEqual(self.client.get("/v1/videos/b/content").content, b"mp4")
        self.assertEqual(self.client.post("/v1/videos/b/cancel").status_code, 409)
        self.assertEqual(b.status, "completed")

    def test_cancel_after_the_last_safe_point_removes_the_output(self):
        a = self._enqueue("a")

        def pipeline(_model, _store, _previews, job):
            with open(job.output_path, "wb") as f:
                f.write(b"mp4")
            self.client.post(f"/v1/videos/{job.id}/cancel")
            return {"duration_check": {"out_duration": 5.0}}

        self._run(pipeline)
        self.assertEqual(self.client.get("/v1/videos/a").json()["error"], CANCELLED)
        self.assertFalse(os.path.exists(a.output_path))

    def test_failure_keeps_its_own_error(self):
        self._enqueue("a")

        def pipeline(*_):
            raise RuntimeError("boom")

        with self.assertLogs("seedvr2.server", level="ERROR"):
            self._run(pipeline)
        got = self.client.get("/v1/videos/a").json()
        self.assertEqual((got["status"], got["error"]), ("failed", {"message": "RuntimeError: boom"}))


if __name__ == "__main__":
    unittest.main()
