# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from benchmarks.kvcrbench.kvcrbench.metrics import RequestMetrics, TransferMetrics


@dataclass(frozen=True)
class RunResult:
    exit_code: int
    run_dir: Path
    summary: dict[str, object]
    request_metrics: tuple[RequestMetrics, ...]
    transfer_metrics: tuple[TransferMetrics, ...]


DynamoRunResult = RunResult


@dataclass
class RunState:
    router_close_attempted: bool = False
