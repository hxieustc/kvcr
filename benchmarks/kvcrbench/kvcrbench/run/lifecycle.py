# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import io
from collections.abc import Callable

from benchmarks.kvcrbench.kvcrbench.artifacts import RunArtifacts
from benchmarks.kvcrbench.kvcrbench.run.events import (
    write_run_end,
    write_run_start,
)
from benchmarks.kvcrbench.kvcrbench.run.progress import EventSink, ProgressReporter

StartWriter = Callable[[EventSink, str], None]
EndWriter = Callable[[EventSink, str, int], None]


class RunEventLifecycle:
    def __init__(
        self,
        artifacts: RunArtifacts,
        reporter: ProgressReporter,
        *,
        write_start: StartWriter = write_run_start,
        write_end: EndWriter = write_run_end,
    ) -> None:
        self._run_id = artifacts.run_id
        self._reporter = reporter
        self._write_end = write_end
        self._event_reporter: ProgressReporter | None = None
        self._events: EventSink | None = None
        self._finished = False
        self.errors: list[Exception] = []
        try:
            self._events = artifacts.open_events()
            write_start(self._events, self._run_id)
        except Exception as error:
            self.errors.append(error)
            self._close_events()
            return
        event_reporter = (
            reporter
            if not reporter.has_sink
            else ProgressReporter(self._run_id, stdout=io.StringIO())
        )
        try:
            event_reporter.attach(self._events)
        except Exception as error:
            self.errors.append(error)
            event_reporter.close()
            event_reporter = ProgressReporter(
                self._run_id,
                stdout=io.StringIO(),
            )
            try:
                event_reporter.attach(self._events)
            except Exception as fallback_error:
                self.errors.append(fallback_error)
                event_reporter.close()
                event_reporter = None
        self._event_reporter = event_reporter

    @property
    def reporter(self) -> ProgressReporter:
        return self._reporter

    def finish(self, exit_code: int) -> None:
        if self._finished:
            return
        self._finished = True
        self._try(
            self._reporter.milestone,
            "complete",
            "run passed" if exit_code == 0 else "run failed",
        )
        if self._event_reporter is not self._reporter:
            self._try(
                self._event_reporter.milestone
                if self._event_reporter is not None
                else None,
                "complete",
                "run passed" if exit_code == 0 else "run failed",
            )
        if self._events is not None:
            self._try(self._write_end, self._events, self._run_id, exit_code)
            self._try(getattr(self._events, "flush", None))
        if self._event_reporter is not None:
            self._try(self._event_reporter.detach, self._events)
            self.errors.extend(self._event_reporter.event_errors)
        self._close_events()

    def _close_events(self) -> None:
        if self._events is None:
            return
        events, self._events = self._events, None
        self._try(getattr(events, "close", None))

    def _try(self, operation, *args: object) -> None:
        if not callable(operation):
            return
        try:
            operation(*args)
        except Exception as error:
            self.errors.append(error)
