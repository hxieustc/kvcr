# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence

from vllm.v1.kv_offload.base import OffloadKey, get_offload_block_hash

from benchmarks.kvcrbench.kvcrbench.metrics import TransferMetrics
from benchmarks.kvcrbench.kvcrbench.transfer.timing import extract_transfer_timing


class TransferExecutionFailure(RuntimeError):
    def __init__(
        self,
        error: Exception,
        transfer_metric: TransferMetrics | None,
        *,
        evidence_error: Exception | None = None,
        evidence_interrupted: bool = False,
    ) -> None:
        super().__init__(str(error))
        self.transfer_metric = transfer_metric
        self.evidence_error = evidence_error
        self.evidence_interrupted = evidence_interrupted
        self.__cause__ = error


def failed_transfer_metric(
    *,
    request_id: str,
    source_worker_id: int,
    target_worker_id: int,
    plan: Mapping[str, object],
    source_records: Sequence[Mapping[str, object]],
    target_records: Sequence[Mapping[str, object]],
) -> TransferMetrics | None:
    hashes = plan.get("block_hashes")
    if (
        not isinstance(hashes, list)
        or not hashes
        or any(
            not isinstance(value, int) or isinstance(value, bool) for value in hashes
        )
    ):
        return None

    delivery = _delivered_blocks(target_records, set(hashes))
    if delivery is None:
        return None
    delivered, op_handle, delivery_record = delivery
    completed, completion_record = _completed_blocks(
        target_records,
        op_handle,
        delivered,
    )
    timing_records = [delivery_record]
    if completion_record is not None:
        timing_records.append(completion_record)
    timing = extract_transfer_timing(timing_records)
    start_wall_time_ns = timing.start_wall_time_ns
    if completion_record is None:
        start_wall_time_ns = _nonnegative_int(delivery_record.get("wall_time_ns"))
    return TransferMetrics(
        plan_id=_plan_id(plan),
        request_id=request_id,
        source_worker_id=source_worker_id,
        target_worker_id=target_worker_id,
        remote_blocks_planned=len(hashes),
        remote_blocks_completed=len(completed),
        transfer_bytes=sum(delivered[key] for key in completed),
        start_wall_time_ns=start_wall_time_ns,
        completion_wall_time_ns=timing.completion_wall_time_ns,
        completion_latency_ns=timing.completion_latency_ns,
        checksum_matches=_checksum_matches(
            source_records,
            target_records,
            completed,
        ),
        status="failed",
    )


def plan_from_records(
    records: Sequence[Mapping[str, object]],
) -> Mapping[str, object] | None:
    for record in reversed(records):
        if record.get("operation") != "router_decision":
            continue
        plan = record.get("plan")
        return plan if isinstance(plan, Mapping) else None
    return None


def _plan_id(plan: Mapping[str, object]) -> str:
    return hashlib.sha256(
        json.dumps(plan, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _delivered_blocks(
    records: Sequence[Mapping[str, object]],
    planned_hashes: set[int],
) -> tuple[dict[str, int], object, Mapping[str, object]] | None:
    for record in reversed(records):
        if record.get("operation") != "deliver":
            continue
        blocks = record.get("blocks")
        if not isinstance(blocks, list):
            continue
        delivered = {
            block["key"]: block["size"]
            for block in blocks
            if isinstance(block, Mapping)
            and isinstance(block.get("key"), str)
            and isinstance(block.get("size"), int)
            and not isinstance(block.get("size"), bool)
            and block["size"] >= 0
            and _block_hash(block["key"]) in planned_hashes
        }
        op_handle = record.get("op_handle")
        if delivered and op_handle is not None:
            return delivered, op_handle, record
    return None


def _completed_blocks(
    records: Sequence[Mapping[str, object]],
    op_handle: object,
    delivered: Mapping[str, int],
) -> tuple[set[str], Mapping[str, object] | None]:
    if op_handle is None:
        return set(), None
    for record in reversed(records):
        if record.get("operation") != "poll_completed":
            continue
        results = record.get("results")
        if not isinstance(results, list):
            continue
        for result in results:
            if not isinstance(result, Mapping) or result.get("op_handle") != op_handle:
                continue
            entries = result.get("entries")
            if not isinstance(entries, Mapping):
                return set(), record
            return (
                {
                    key
                    for key, success in entries.items()
                    if key in delivered and success is True
                },
                record,
            )
    return set(), None


def _block_hash(key: str) -> int | None:
    try:
        value = get_offload_block_hash(OffloadKey(bytes.fromhex(key)))
    except ValueError:
        return None
    return int.from_bytes(value, "big") & ((1 << 64) - 1)


def _nonnegative_int(value: object) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def _checksum_matches(
    source_records: Sequence[Mapping[str, object]],
    target_records: Sequence[Mapping[str, object]],
    completed: set[str],
) -> bool | None:
    if not completed:
        return None
    source = _checksums(source_records, "source_checksum", completed)
    target = _checksums(target_records, "destination_checksum", completed)
    if set(source) != completed or set(target) != completed:
        return None
    return source == target


def _checksums(
    records: Sequence[Mapping[str, object]],
    operation: str,
    keys: set[str],
) -> dict[str, tuple[int, str]]:
    checksums: dict[str, tuple[int, str]] = {}
    for record in records:
        key = record.get("key")
        size = record.get("size")
        digest = record.get("sha256")
        if (
            record.get("operation") == operation
            and key in keys
            and isinstance(key, str)
            and isinstance(size, int)
            and not isinstance(size, bool)
            and isinstance(digest, str)
        ):
            checksums[key] = (size, digest)
    return checksums
