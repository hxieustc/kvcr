# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import NoReturn, Protocol

from benchmarks.kvccbench.kvccbench.metrics import TransferMetrics
from benchmarks.kvccbench.kvccbench.transfer.failures import TransferExecutionFailure


class WorkerLogSource(Protocol):
    def log_text(self) -> str: ...


ParseProbeRecords = Callable[[str], Sequence[Mapping[str, object]]]
FailedTransferMetric = Callable[..., TransferMetrics | None]
PlanFromTargetRecords = Callable[
    [Sequence[Mapping[str, object]]],
    Mapping[str, object] | None,
]


def collect_failed_transfer_metric(
    *,
    request_id: str,
    source_worker_id: int,
    target_worker_id: int,
    source_worker: WorkerLogSource,
    target_worker: WorkerLogSource,
    plan: Mapping[str, object] | None,
    parse_probe_records: ParseProbeRecords,
    failed_transfer_metric: FailedTransferMetric,
    plan_from_target_records: PlanFromTargetRecords | None = None,
) -> TransferMetrics | None:
    target_records = parse_probe_records(target_worker.log_text())
    source_records = parse_probe_records(source_worker.log_text())
    resolved_plan = plan
    if resolved_plan is None and plan_from_target_records is not None:
        resolved_plan = plan_from_target_records(target_records)
    if resolved_plan is None:
        return None
    return failed_transfer_metric(
        request_id=request_id,
        source_worker_id=source_worker_id,
        target_worker_id=target_worker_id,
        plan=resolved_plan,
        source_records=source_records,
        target_records=target_records,
    )


def raise_transfer_execution_failure(
    error: Exception,
    *,
    request_id: str,
    source_worker_id: int,
    target_worker_id: int,
    source_worker: WorkerLogSource,
    target_worker: WorkerLogSource,
    plan: Mapping[str, object] | None,
    parse_probe_records: ParseProbeRecords,
    failed_transfer_metric: FailedTransferMetric,
    plan_from_target_records: PlanFromTargetRecords | None = None,
) -> NoReturn:
    try:
        metric = collect_failed_transfer_metric(
            request_id=request_id,
            source_worker_id=source_worker_id,
            target_worker_id=target_worker_id,
            source_worker=source_worker,
            target_worker=target_worker,
            plan=plan,
            parse_probe_records=parse_probe_records,
            failed_transfer_metric=failed_transfer_metric,
            plan_from_target_records=plan_from_target_records,
        )
    except KeyboardInterrupt:
        raise TransferExecutionFailure(
            error,
            None,
            evidence_interrupted=True,
        ) from error
    except Exception as evidence_error:
        raise TransferExecutionFailure(
            error,
            None,
            evidence_error=evidence_error,
        ) from error
    if metric is not None:
        raise TransferExecutionFailure(error, metric) from error
    raise error


__all__ = (
    "FailedTransferMetric",
    "ParseProbeRecords",
    "PlanFromTargetRecords",
    "WorkerLogSource",
    "collect_failed_transfer_metric",
    "raise_transfer_execution_failure",
)
