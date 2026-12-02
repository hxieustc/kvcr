# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import os
import sys
import time
from collections.abc import Callable
from typing import Protocol, TextIO

from benchmarks.kvcrbench.kvcrbench.worker.logging import write_stdout_line


class EventSink(Protocol):
    def write(self, record: dict[str, object]) -> None: ...


class NullProgressReporter:
    current_stage = "setup"
    has_sink = False

    def attach(self, sink: EventSink) -> None:
        pass

    def milestone(self, stage: str, message: str, **fields: object) -> None:
        self.current_stage = stage

    def failed(self, error: BaseException | str) -> None:
        pass

    def close(self) -> None:
        pass


class ProgressReporter:
    def __init__(
        self,
        run_id: str,
        *,
        stdout: TextIO | None = None,
        monotonic_clock_ns: Callable[[], int] = time.monotonic_ns,
        wall_clock_ns: Callable[[], int] = time.time_ns,
        process_id: int | None = None,
    ) -> None:
        self.run_id = run_id
        self._stdout = sys.stdout if stdout is None else stdout
        self._monotonic_clock_ns = monotonic_clock_ns
        self._wall_clock_ns = wall_clock_ns
        self._process_id = os.getpid() if process_id is None else process_id
        self._started_ns = monotonic_clock_ns()
        self._sink: EventSink | None = None
        self._buffered: list[dict[str, object]] = []
        self.event_errors: list[Exception] = []
        self.current_stage = "setup"

    @property
    def has_sink(self) -> bool:
        return self._sink is not None

    def attach(self, sink: EventSink) -> None:
        if self._sink is not None:
            raise RuntimeError("progress event sink is already attached")
        self._sink = sink
        for record in self._buffered:
            self._write_event(record)
        self._buffered.clear()

    def milestone(
        self,
        stage: str,
        message: str,
        *,
        worker_id: int | None = None,
        request_id: str | None = None,
    ) -> None:
        self.current_stage = stage
        self._emit(
            stage,
            message,
            status="progress",
            worker_id=worker_id,
            request_id=request_id,
        )

    def failed(self, error: BaseException | str) -> None:
        self._emit(
            self.current_stage,
            f"failed: {error}",
            status="failed",
        )

    def close(self) -> None:
        sink, self._sink = self._sink, None
        if sink is None:
            return
        close = getattr(sink, "close", None)
        if callable(close):
            try:
                close()
            except Exception as error:
                self.event_errors.append(error)

    def detach(self, sink: EventSink) -> None:
        if self._sink is not sink:
            raise ValueError("progress event sink does not match")
        self._sink = None

    def _emit(
        self,
        stage: str,
        message: str,
        *,
        status: str,
        worker_id: int | None = None,
        request_id: str | None = None,
    ) -> None:
        now_ns = self._monotonic_clock_ns()
        elapsed_ns = max(0, now_ns - self._started_ns)
        elapsed_seconds = elapsed_ns / 1_000_000_000
        write_stdout_line(
            self._stdout,
            f"[kvcrbench {elapsed_seconds:6.1f}s] {stage}: {message}\n",
        )
        record: dict[str, object] = {
            "schema_version": 1,
            "ts_ns": now_ns,
            "wall_time_ns": self._wall_clock_ns(),
            "process_id": self._process_id,
            "clock_id": "monotonic",
            "run_id": self.run_id,
            "worker_id": worker_id,
            "request_id": request_id,
            "transfer_id": None,
            "op_handle": None,
            "event": "kvcrbench.progress",
            "duration_ns": elapsed_ns,
            "fields": {
                "stage": stage,
                "message": message,
                "status": status,
            },
        }
        if self._sink is None:
            self._buffered.append(record)
        else:
            self._write_event(record)

    def _write_event(self, record: dict[str, object]) -> None:
        assert self._sink is not None
        try:
            self._sink.write(record)
            flush = getattr(self._sink, "flush", None)
            if callable(flush):
                flush()
        except Exception as error:
            self.event_errors.append(error)
