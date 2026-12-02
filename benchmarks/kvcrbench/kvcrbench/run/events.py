# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import os
import time

from benchmarks.kvcrbench.kvcrbench.run.progress import EventSink


def write_run_start(events: EventSink, run_id: str) -> None:
    events.write(
        {
            "schema_version": 1,
            "event": "kvcrbench.run.start",
            "run_id": run_id,
            "process_id": os.getpid(),
            "ts_ns": time.monotonic_ns(),
        }
    )


def write_run_end(events: EventSink, run_id: str, exit_code: int) -> None:
    events.write(
        {
            "schema_version": 1,
            "event": "kvcrbench.run.end",
            "run_id": run_id,
            "process_id": os.getpid(),
            "ts_ns": time.monotonic_ns(),
            "exit_code": exit_code,
        }
    )
