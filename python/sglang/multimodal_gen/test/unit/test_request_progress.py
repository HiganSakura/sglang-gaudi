import zmq

from sglang.multimodal_gen.runtime.utils.request_progress import (
    ProgressCalibration,
    ProgressEvent,
    ProgressReporter,
    ProgressTracker,
    ReportingTqdm,
)


class _Clock:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


def _run(tracker: ProgressTracker, clock: _Clock, request_id: str, timeline) -> None:
    tracker.register(request_id, "h3|steps=4|quality=default")
    for at, stage, step, total in timeline:
        clock.now = 100.0 + at
        tracker.on_event(ProgressEvent(request_id=request_id, stage=stage, step=step, total=total))


# Encode 10 s, four uneven denoise steps (20 s, 20 s, 5 s, 5 s), decode 10 s: 70 s.
_TIMELINE = [
    (0, "Encode", 0, 0),
    (10, "Denoise", 0, 0),
    (30, "Denoise", 1, 4),
    (50, "Denoise", 2, 4),
    (55, "Denoise", 3, 4),
    (60, "Denoise", 4, 4),
    (60, "Decode", 0, 0),
]


def test_disabled_tqdm_still_reports_every_step():
    seen = []
    with ReportingTqdm(total=3, disable=True, on_step=lambda done, total: seen.append((done, total))) as bar:
        bar.update()
        bar.update(2)
    assert seen == [(1, 3), (3, 3)]
    seen.clear()
    assert list(ReportingTqdm(range(2), disable=True, on_step=lambda d, t: seen.append(d))) == [0, 1]
    assert seen == [1, 2]


def test_uncalibrated_progress_reports_the_step_only():
    clock = _Clock()
    tracker = ProgressTracker(ProgressCalibration(None), clock=clock)
    _run(tracker, clock, "a", _TIMELINE[:3])
    fields = tracker.fields("a")
    assert fields["progress"] == 0 and fields["progress_calibrated"] is False
    assert (fields["progress_stage"], fields["progress_step"], fields["progress_total"]) == ("Denoise", 1, 4)


def test_calibrated_progress_follows_the_measured_timeline(tmp_path):
    clock = _Clock()
    path = str(tmp_path / "calibration.json")
    tracker = ProgressTracker(ProgressCalibration(path), clock=clock)
    _run(tracker, clock, "a", _TIMELINE)
    clock.now = 170.0
    tracker.finish("a", succeeded=True)

    # A new server reads the saved calibration; the next run's slow first steps move the bar
    # by time, not by step count.
    tracker = ProgressTracker(ProgressCalibration(path), clock=clock)
    _run(tracker, clock, "b", _TIMELINE[:3])
    assert tracker.fields("b")["progress"] == 42  # 30 s of 70 s
    clock.now += 10  # halfway through step 2
    assert tracker.fields("b")["progress"] == 57
    clock.now += 100  # never past the next measured checkpoint, never 100
    assert tracker.fields("b")["progress"] == 71
    assert tracker.fields("b")["progress_calibrated"] is True


def test_failed_runs_do_not_calibrate():
    clock = _Clock()
    calibration = ProgressCalibration(None)
    tracker = ProgressTracker(calibration, clock=clock)
    _run(tracker, clock, "a", _TIMELINE)
    tracker.finish("a", succeeded=False)
    assert calibration.fraction("h3|steps=4|quality=default", "Denoise", 1, 4, 0.0) is None
    assert tracker.fields("a") == {}


def test_unknown_requests_are_ignored():
    tracker = ProgressTracker(ProgressCalibration(None))
    assert tracker.on_event(ProgressEvent(request_id="x", stage="S", step=0, total=0)) is None


def test_reporter_never_blocks_without_a_reader(tmp_path):
    context = zmq.Context()
    try:
        reporter = ProgressReporter(context, f"ipc://{tmp_path}/progress")
        for _ in range(5000):
            reporter.report(ProgressEvent(request_id="r", stage="S", step=1, total=1))
    finally:
        context.destroy(linger=0)
