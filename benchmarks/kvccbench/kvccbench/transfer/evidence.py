# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from vllm.v1.kv_offload.base import OffloadKey, get_offload_block_hash

from benchmarks.kvccbench.kvccbench.routers.common.errors import HarnessFailure
from benchmarks.kvccbench.kvccbench.transfer.protocol import PROBE_PREFIX


@dataclass(frozen=True)
class TransferEvidence:
    request_id: str
    planned_blocks: int
    completed_blocks: int
    transferred_bytes: int
    checksums_match: bool | None
    plan: dict[str, Any]


def parse_probe_records(text: str) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    decoder = json.JSONDecoder()
    for line in text.splitlines():
        if line.startswith(PROBE_PREFIX):
            payload = line.removeprefix(PROBE_PREFIX)
        elif line.startswith("(EngineCore pid=") and PROBE_PREFIX in line:
            payload = line.split(PROBE_PREFIX, 1)[1]
        else:
            continue
        try:
            record, _ = decoder.raw_decode(payload)
        except json.JSONDecodeError:
            continue
        if isinstance(record, dict):
            records.append(record)
    return records


def validate_transfer_evidence(
    source_records: Iterable[dict[str, Any]],
    target_records: Iterable[dict[str, Any]],
    *,
    source_worker_id: int,
    target_worker_id: int,
    source_endpoint: str,
    expected_plan: dict[str, Any] | None = None,
    checksum: str = "full",
    checksum_sample_blocks: int = 1,
) -> TransferEvidence:
    source_rows = list(source_records)
    target_rows = list(target_records)
    if expected_plan is None:
        decision = _last_operation(target_rows, "router_decision")
        plan = decision.get("plan")
    else:
        plan = expected_plan
    if not isinstance(plan, dict):
        raise _failure(
            "missing native router plan",
            source_worker_id,
            target_worker_id,
        )
    hashes = plan.get("block_hashes")
    if not isinstance(hashes, list) or not hashes:
        raise _failure(
            "native router plan has no block hashes",
            source_worker_id,
            target_worker_id,
        )
    if plan.get("source_control_endpoint") != source_endpoint:
        raise _failure(
            "native router plan selected the wrong source endpoint",
            source_worker_id,
            target_worker_id,
        )
    if plan.get("target_cached_prefix_blocks", 0) != 0:
        raise _failure(
            "target was not cold before transfer",
            source_worker_id,
            target_worker_id,
        )

    prefetch = _matching_prefetch(target_rows, plan)
    hints = prefetch.get("hints")
    if (
        prefetch.get("keys") != []
        or prefetch.get("src") != source_endpoint
        or prefetch.get("mode") != "copy"
        or not isinstance(hints, dict)
        or set(hints.get("block_hashes", ())) != set(hashes)
    ):
        raise _failure(
            "KVCC hint does not match native router plan",
            source_worker_id,
            target_worker_id,
        )

    request_id = prefetch.get("request_id")
    delivery = _operation_for_request(target_rows, "deliver", request_id)
    blocks = delivery.get("blocks")
    op_handle = delivery.get("op_handle")
    if not isinstance(request_id, str) or not request_id:
        raise _failure(
            "delivery has no request ID",
            source_worker_id,
            target_worker_id,
        )
    if prefetch.get("request_id") != request_id:
        raise _failure(
            "KVCC request IDs do not match",
            source_worker_id,
            target_worker_id,
            request_id,
        )
    if not isinstance(blocks, list) or len(blocks) != len(hashes):
        raise _failure(
            "delivered block count does not match native router plan",
            source_worker_id,
            target_worker_id,
            request_id,
        )
    delivered = {
        row.get("key"): row.get("size")
        for row in blocks
        if isinstance(row, dict)
        and isinstance(row.get("key"), str)
        and isinstance(row.get("size"), int)
    }
    if len(delivered) != len(blocks):
        raise _failure(
            "delivery contains invalid blocks",
            source_worker_id,
            target_worker_id,
            request_id,
        )
    try:
        delivered_hashes = {
            int.from_bytes(
                get_offload_block_hash(OffloadKey(bytes.fromhex(key))),
                "big",
            )
            & ((1 << 64) - 1)
            for key in delivered
        }
    except ValueError as error:
        raise _failure(
            "delivery contains invalid offload keys",
            source_worker_id,
            target_worker_id,
            request_id,
        ) from error
    if delivered_hashes != set(hashes):
        raise _failure(
            "delivered block keys do not match native router plan",
            source_worker_id,
            target_worker_id,
            request_id,
        )

    completed = _completion_entries(target_rows, op_handle)
    if set(completed) != set(delivered) or not all(completed.values()):
        raise _failure(
            "KVCC completion does not cover every delivered block",
            source_worker_id,
            target_worker_id,
            request_id,
        )

    checksums_match = _validate_checksums(
        source_rows,
        target_rows,
        delivered,
        checksum=checksum,
        checksum_sample_blocks=checksum_sample_blocks,
        source_worker_id=source_worker_id,
        target_worker_id=target_worker_id,
        request_id=request_id,
    )

    return TransferEvidence(
        request_id=request_id,
        planned_blocks=len(hashes),
        completed_blocks=len(completed),
        transferred_bytes=sum(delivered.values()),
        checksums_match=checksums_match,
        plan=plan,
    )


def _last_operation(records: list[dict[str, Any]], operation: str) -> dict[str, Any]:
    matches = [row for row in records if row.get("operation") == operation]
    if not matches:
        raise HarnessFailure(f"missing KVCC {operation} evidence")
    return matches[-1]


def _matching_prefetch(
    records: list[dict[str, Any]],
    plan: dict[str, Any],
) -> dict[str, Any]:
    hashes = plan.get("block_hashes")
    endpoint = plan.get("source_control_endpoint")
    matches = []
    for row in records:
        hints = row.get("hints")
        if (
            row.get("operation") == "prefetch"
            and row.get("src") == endpoint
            and isinstance(hints, dict)
            and set(hints.get("block_hashes", ())) == set(hashes or ())
        ):
            matches.append(row)
    if not matches:
        raise HarnessFailure("missing KVCC prefetch evidence for expected plan")
    return matches[-1]


def _operation_for_request(
    records: list[dict[str, Any]],
    operation: str,
    request_id: object,
) -> dict[str, Any]:
    matches = [
        row
        for row in records
        if row.get("operation") == operation and row.get("request_id") == request_id
    ]
    if not matches:
        raise HarnessFailure(
            f"missing KVCC {operation} evidence for request {request_id}"
        )
    return matches[-1]


def _matching_transfer_is_complete(
    records: list[dict[str, Any]],
    plan: dict[str, Any],
) -> bool:
    try:
        prefetch = _matching_prefetch(records, plan)
        delivery = _operation_for_request(
            records,
            "deliver",
            prefetch.get("request_id"),
        )
    except RuntimeError:
        return False
    return bool(_completion_entries(records, delivery.get("op_handle")))


def _completion_entries(
    records: list[dict[str, Any]], op_handle: object
) -> dict[str, bool]:
    for record in records:
        if record.get("operation") != "poll_completed":
            continue
        results = record.get("results")
        if not isinstance(results, list):
            continue
        for result in results:
            if not isinstance(result, dict) or result.get("op_handle") != op_handle:
                continue
            entries = result.get("entries")
            if isinstance(entries, dict) and all(
                isinstance(key, str) and isinstance(value, bool)
                for key, value in entries.items()
            ):
                return entries
    return {}


def _checksums(
    records: list[dict[str, Any]],
    operation: str,
    delivered: dict[str, int],
) -> dict[str, tuple[int, str]]:
    result: dict[str, tuple[int, str]] = {}
    for row in records:
        key = row.get("key")
        size = row.get("size")
        digest = row.get("sha256")
        if (
            row.get("operation") == operation
            and key in delivered
            and isinstance(size, int)
            and isinstance(digest, str)
        ):
            result[key] = (size, digest)
    return result


def _validate_checksums(
    source_records: list[dict[str, Any]],
    target_records: list[dict[str, Any]],
    delivered: dict[str, int],
    *,
    checksum: str,
    checksum_sample_blocks: int,
    source_worker_id: int,
    target_worker_id: int,
    request_id: str,
) -> bool | None:
    if checksum not in {"off", "sample", "full"}:
        raise ValueError("checksum must be one of: off, sample, full")
    if checksum_sample_blocks <= 0:
        raise ValueError("checksum_sample_blocks must be positive")
    if checksum == "off":
        return None

    expected_keys = set(delivered)
    if checksum == "sample":
        expected_keys = set(sorted(delivered)[:checksum_sample_blocks])

    source_checksums = _checksums_for_keys(
        source_records,
        "source_checksum",
        delivered,
        expected_keys,
    )
    target_checksums = _checksums_for_keys(
        target_records,
        "destination_checksum",
        delivered,
        expected_keys,
    )
    if source_checksums != target_checksums or set(source_checksums) != expected_keys:
        raise _failure(
            "source and destination checksum evidence does not match",
            source_worker_id,
            target_worker_id,
            request_id,
        )
    return True


def _checksums_for_keys(
    records: list[dict[str, Any]],
    operation: str,
    delivered: dict[str, int],
    keys: set[str],
) -> dict[str, tuple[int, str]]:
    return {
        key: value
        for key, value in _checksums(records, operation, delivered).items()
        if key in keys
    }


def _failure(
    message: str,
    source_worker_id: int,
    target_worker_id: int,
    request_id: str | None = None,
) -> RuntimeError:
    request = "unknown" if request_id is None else request_id
    return HarnessFailure(
        f"request={request} source={source_worker_id} "
        f"target={target_worker_id}: {message}"
    )


__all__ = (
    "TransferEvidence",
    "parse_probe_records",
    "validate_transfer_evidence",
    "_matching_transfer_is_complete",
)
