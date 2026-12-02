# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from benchmarks.kvcrbench.kvcrbench.transfer.evidence import TransferEvidence


class WorkerLogSource(Protocol):
    def log_text(self) -> str: ...


WaitForOperation = Callable[..., Sequence[Mapping[str, object]]]
ParseProbeRecords = Callable[[str], Sequence[Mapping[str, object]]]
ValidateTransferEvidence = Callable[..., TransferEvidence]
ExtractTransferTiming = Callable[..., Any]


@dataclass(frozen=True)
class TransferObservation:
    evidence: TransferEvidence
    target_records: Sequence[Mapping[str, object]]
    completion_latency_ns: int | None
    transfer_start_wall_time_ns: int | None
    transfer_completion_wall_time_ns: int | None


def collect_transfer_observation(
    *,
    source_worker: WorkerLogSource,
    target_worker: object,
    source_worker_id: int,
    target_worker_id: int,
    source_endpoint: str,
    expected_plan: Mapping[str, object] | None,
    wait_for_operation: WaitForOperation,
    parse_probe_records: ParseProbeRecords,
    validate_transfer_evidence: ValidateTransferEvidence,
    extract_transfer_timing: ExtractTransferTiming,
    use_evidence_request_id_for_timing: bool,
    checksum: str = "full",
    checksum_sample_blocks: int = 1,
) -> TransferObservation:
    wait_kwargs: dict[str, object] = {}
    if expected_plan is not None:
        wait_kwargs["expected_plan"] = expected_plan
    target_records = wait_for_operation(
        target_worker,
        "poll_completed",
        **wait_kwargs,
    )
    source_records = parse_probe_records(source_worker.log_text())
    validate_kwargs: dict[str, object] = {
        "source_worker_id": source_worker_id,
        "target_worker_id": target_worker_id,
        "source_endpoint": source_endpoint,
        "checksum": checksum,
        "checksum_sample_blocks": checksum_sample_blocks,
    }
    if expected_plan is not None:
        validate_kwargs["expected_plan"] = expected_plan
    evidence = validate_transfer_evidence(
        source_records,
        target_records,
        **validate_kwargs,
    )
    timing_kwargs = (
        {"request_id": evidence.request_id}
        if use_evidence_request_id_for_timing
        else {}
    )
    timing = extract_transfer_timing(target_records, **timing_kwargs)
    return TransferObservation(
        evidence=evidence,
        target_records=target_records,
        completion_latency_ns=timing.completion_latency_ns,
        transfer_start_wall_time_ns=timing.start_wall_time_ns,
        transfer_completion_wall_time_ns=timing.completion_wall_time_ns,
    )


__all__ = (
    "ExtractTransferTiming",
    "ParseProbeRecords",
    "TransferObservation",
    "ValidateTransferEvidence",
    "WaitForOperation",
    "WorkerLogSource",
    "collect_transfer_observation",
)
