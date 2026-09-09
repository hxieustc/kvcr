# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TextIO


@dataclass(frozen=True)
class EventRecord:
    schema_version: int
    ts_ns: int
    wall_time_ns: int
    process_id: int
    clock_id: str
    run_id: str
    worker_id: int | None
    request_id: str | None
    transfer_id: str | None
    op_handle: int | str | None
    event: str
    duration_ns: int | None
    fields: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.duration_ns is not None and self.duration_ns < 0:
            raise ValueError("duration_ns must be nonnegative")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "ts_ns": self.ts_ns,
            "wall_time_ns": self.wall_time_ns,
            "process_id": self.process_id,
            "clock_id": self.clock_id,
            "run_id": self.run_id,
            "worker_id": self.worker_id,
            "request_id": self.request_id,
            "transfer_id": self.transfer_id,
            "op_handle": self.op_handle,
            "event": self.event,
            "duration_ns": self.duration_ns,
            "fields": self.fields,
        }


class NDJSONWriter:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._file: TextIO | None = None

    def __enter__(self) -> NDJSONWriter:
        self._ensure_open()
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def write(self, record: EventRecord | dict[str, Any]) -> None:
        data = record.to_dict() if isinstance(record, EventRecord) else record
        serialized = json.dumps(data, allow_nan=False, sort_keys=True) + "\n"
        file = self._ensure_open()
        file.write(serialized)

    def flush(self) -> None:
        if self._file is not None:
            self._file.flush()

    def close(self) -> None:
        if self._file is not None:
            self._file.flush()
            self._file.close()
            self._file = None

    def _ensure_open(self) -> TextIO:
        if self._file is None:
            self._file = self.path.open("a", encoding="utf-8")
        return self._file


def monotonic_ns() -> int:
    return time.monotonic_ns()


def wall_time_ns() -> int:
    return time.time_ns()
