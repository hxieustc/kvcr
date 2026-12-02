# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

from types import SimpleNamespace

import pytest

from benchmarks.kvcrbench.kvcrbench.metrics import TransferMetrics
from benchmarks.kvcrbench.kvcrbench.transfer.failures import TransferExecutionFailure


def _metric() -> TransferMetrics:
    return TransferMetrics(
        plan_id="plan",
        request_id="request",
        source_worker_id=0,
        target_worker_id=1,
        remote_blocks_planned=2,
        remote_blocks_completed=1,
        transfer_bytes=4,
        start_wall_time_ns=100,
        completion_wall_time_ns=200,
        completion_latency_ns=100,
        checksum_matches=None,
        status="failed",
    )


def test_failure_evidence_helper_builds_failed_metric_from_worker_logs() -> None:
    from benchmarks.kvcrbench.kvcrbench.routers.common.failure_evidence import (
        collect_failed_transfer_metric,
    )

    source = SimpleNamespace(log_text=lambda: "source-log")
    target = SimpleNamespace(log_text=lambda: "target-log")
    source_records: list[dict[str, object]] = [{"operation": "source_checksum"}]
    target_records: list[dict[str, object]] = [{"operation": "deliver"}]
    calls: list[dict[str, object]] = []
    metric = _metric()

    def parse(text: str) -> list[dict[str, object]]:
        return target_records if text == "target-log" else source_records

    def build_metric(**kwargs: object) -> TransferMetrics:
        calls.append(kwargs)
        return metric

    result = collect_failed_transfer_metric(
        request_id="request",
        source_worker_id=0,
        target_worker_id=1,
        source_worker=source,
        target_worker=target,
        plan={"block_hashes": [1, 2]},
        parse_probe_records=parse,
        failed_transfer_metric=build_metric,
    )

    assert result is metric
    assert calls == [
        {
            "request_id": "request",
            "source_worker_id": 0,
            "target_worker_id": 1,
            "plan": {"block_hashes": [1, 2]},
            "source_records": source_records,
            "target_records": target_records,
        }
    ]


def test_failure_evidence_helper_resolves_plan_from_target_records() -> None:
    from benchmarks.kvcrbench.kvcrbench.routers.common.failure_evidence import (
        collect_failed_transfer_metric,
    )

    source = SimpleNamespace(log_text=lambda: "source")
    target = SimpleNamespace(log_text=lambda: "target")
    target_records = [{"operation": "router_decision"}]
    resolved_plan = {"block_hashes": [3]}

    result = collect_failed_transfer_metric(
        request_id="request",
        source_worker_id=10,
        target_worker_id=20,
        source_worker=source,
        target_worker=target,
        plan=None,
        plan_from_target_records=lambda records: (
            resolved_plan if records == target_records else None
        ),
        parse_probe_records=lambda text: target_records if text == "target" else [],
        failed_transfer_metric=lambda **kwargs: _metric(),
    )

    assert result is not None


def test_raise_transfer_failure_wraps_evidence_collection_errors() -> None:
    from benchmarks.kvcrbench.kvcrbench.routers.common.failure_evidence import (
        raise_transfer_execution_failure,
    )

    original = RuntimeError("transfer failed")
    source = SimpleNamespace(log_text=lambda: "source")
    target = SimpleNamespace(log_text=lambda: "target")
    evidence_error = OSError("target log unavailable")

    with pytest.raises(TransferExecutionFailure) as raised:
        raise_transfer_execution_failure(
            original,
            request_id="request",
            source_worker_id=0,
            target_worker_id=1,
            source_worker=source,
            target_worker=target,
            plan={"block_hashes": [1]},
            parse_probe_records=lambda text: (_ for _ in ()).throw(evidence_error),
            failed_transfer_metric=lambda **kwargs: None,
        )

    assert raised.value.transfer_metric is None
    assert raised.value.evidence_error is evidence_error


def test_legacy_execution_modules_delegate_failure_evidence_collection() -> None:
    from pathlib import Path

    package_root = Path(__file__).parents[3] / "benchmarks/kvcrbench/kvcrbench"
    checked = (
        package_root / "routers/mockrouter/legacy_execution.py",
        package_root / "routers/dynamo/legacy_execution.py",
    )

    for path in checked:
        text = path.read_text()
        assert "raise_transfer_execution_failure" in text
        assert "evidence_interrupted=True" not in text
        assert "evidence_error=evidence_error" not in text
