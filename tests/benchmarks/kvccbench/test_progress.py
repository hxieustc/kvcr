# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import io

from benchmarks.kvccbench.kvccbench.run.progress import ProgressReporter


class EventSink:
    def __init__(self) -> None:
        self.records: list[dict[str, object]] = []
        self.closed = False

    def write(self, record: dict[str, object]) -> None:
        self.records.append(record)

    def close(self) -> None:
        self.closed = True


def test_progress_reporter_prints_elapsed_milestones_and_tracks_stage() -> None:
    times = iter((1_000_000_000, 1_100_000_000, 2_250_000_000))
    stdout = io.StringIO()
    reporter = ProgressReporter(
        "run-1",
        stdout=stdout,
        monotonic_clock_ns=lambda: next(times),
        wall_clock_ns=lambda: 99,
        process_id=7,
    )

    reporter.milestone("setup", "run initialized")
    reporter.milestone("source-startup", "worker 0 ready", worker_id=0)

    assert stdout.getvalue().splitlines() == [
        "[kvccbench    0.1s] setup: run initialized",
        "[kvccbench    1.2s] source-startup: worker 0 ready",
    ]
    assert reporter.current_stage == "source-startup"


def test_progress_reporter_buffers_events_until_sink_is_attached() -> None:
    times = iter((10, 20, 30))
    reporter = ProgressReporter(
        "run-1",
        stdout=io.StringIO(),
        monotonic_clock_ns=lambda: next(times),
        wall_clock_ns=lambda: 40,
        process_id=7,
    )
    sink = EventSink()

    reporter.milestone("setup", "preparing router")
    assert sink.records == []
    reporter.attach(sink)
    reporter.milestone("execution", "request completed", request_id="req-1")

    assert len(sink.records) == 2
    first, second = sink.records
    assert first["event"] == "kvccbench.progress"
    assert first["duration_ns"] == 10
    assert first["fields"] == {
        "stage": "setup",
        "message": "preparing router",
        "status": "progress",
    }
    assert second["request_id"] == "req-1"
    assert second["duration_ns"] == 20


def test_progress_reporter_marks_failure_without_discarding_stage() -> None:
    times = iter((1, 2, 3))
    stdout = io.StringIO()
    reporter = ProgressReporter(
        "run-1",
        stdout=stdout,
        monotonic_clock_ns=lambda: next(times),
        wall_clock_ns=lambda: 4,
        process_id=7,
    )
    sink = EventSink()
    reporter.attach(sink)
    reporter.milestone("target-startup", "starting worker 1")

    reporter.failed(RuntimeError("worker exited"))

    assert reporter.current_stage == "target-startup"
    assert (
        stdout.getvalue()
        .splitlines()[-1]
        .endswith("target-startup: failed: worker exited")
    )
    fields = sink.records[-1]["fields"]
    assert isinstance(fields, dict)
    assert fields["status"] == "failed"


def test_progress_reporter_exposes_attachment_and_closes_event_sink() -> None:
    reporter = ProgressReporter("run-1", stdout=io.StringIO())
    sink = EventSink()

    assert reporter.has_sink is False
    reporter.attach(sink)
    assert reporter.has_sink is True

    reporter.close()

    assert sink.closed is True
    assert reporter.has_sink is False
