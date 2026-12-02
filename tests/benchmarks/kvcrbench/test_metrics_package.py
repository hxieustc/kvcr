# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def test_metrics_package_owns_records_stats_and_summaries() -> None:
    from benchmarks.kvcrbench.kvcrbench.metrics import (
        aggregate,
        records,
        stats,
        transfers,
    )

    assert records.RequestMetrics.__module__.endswith(".metrics.records")
    assert records.TransferMetrics.__module__.endswith(".metrics.records")
    assert stats.distribution_stats.__module__.endswith(".metrics.stats")
    assert transfers.aggregate_transfer_metrics.__module__.endswith(
        ".metrics.transfers"
    )
    assert aggregate.summarize.__module__.endswith(".metrics.aggregate")


def test_metrics_package_reexports_stable_public_api() -> None:
    from benchmarks.kvcrbench.kvcrbench.metrics import (
        RequestMetrics,
        TransferMetrics,
        aggregate,
        aggregate_transfer_metrics,
        distribution_stats,
        records,
        stats,
        summarize,
        transfers,
    )

    assert RequestMetrics is records.RequestMetrics
    assert TransferMetrics is records.TransferMetrics
    assert aggregate_transfer_metrics is transfers.aggregate_transfer_metrics
    assert distribution_stats is stats.distribution_stats
    assert summarize is aggregate.summarize


def test_metrics_package_imports_in_fresh_python_process() -> None:
    code = (
        "import benchmarks.kvcrbench.kvcrbench.metrics as metrics; "
        "print(metrics.TransferMetrics.__name__)"
    )

    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=Path(__file__).parents[3],
        text=True,
        capture_output=True,
        timeout=30,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "TransferMetrics"
