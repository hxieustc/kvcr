# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import time
from typing import Any, Protocol

from benchmarks.kvcrbench.kvcrbench.routers.common.errors import HarnessFailure
from benchmarks.kvcrbench.kvcrbench.transfer.evidence import (
    _matching_transfer_is_complete,
    parse_probe_records,
)


class ProbeLogWorker(Protocol):
    label: str
    process: Any

    def log_text(self) -> str: ...

    def tail(self) -> str: ...


def wait_for_operation(
    worker: ProbeLogWorker,
    operation: str,
    timeout_s: float = 90.0,
    expected_plan: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    deadline = time.monotonic() + timeout_s
    records: list[dict[str, Any]] = []
    while time.monotonic() < deadline:
        if worker.process.poll() is not None:
            raise HarnessFailure(
                f"worker {worker.label} exited while waiting for {operation}:\n"
                f"{worker.tail()}"
            )
        records = parse_probe_records(worker.log_text())
        if expected_plan is not None:
            if _matching_transfer_is_complete(records, expected_plan):
                return records
        elif any(row.get("operation") == operation for row in records):
            return records
        time.sleep(0.5)
    raise HarnessFailure(
        f"worker {worker.label} did not emit {operation}:\n{worker.tail()}"
    )


__all__ = ("ProbeLogWorker", "wait_for_operation")
