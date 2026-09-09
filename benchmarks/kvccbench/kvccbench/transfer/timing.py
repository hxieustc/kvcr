# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass


@dataclass(frozen=True)
class TransferTiming:
    completion_latency_ns: int | None
    start_wall_time_ns: int | None
    completion_wall_time_ns: int | None


def extract_transfer_timing(
    records: Iterable[Mapping[str, object]],
    *,
    request_id: str | None = None,
) -> TransferTiming:
    rows = list(records)
    delivery: Mapping[str, object] | None = None
    completion: Mapping[str, object] | None = None
    for record in rows:
        if record.get("operation") == "deliver" and (
            request_id is None or record.get("request_id") == request_id
        ):
            delivery = record
        elif request_id is None and record.get("operation") == "poll_completed":
            completion = record
    if delivery is not None and delivery.get("op_handle") is not None:
        op_handle = delivery.get("op_handle")
        completion = next(
            (
                record
                for record in reversed(rows)
                if _contains_operation(record, op_handle)
            ),
            None,
        )
    if delivery is None or completion is None:
        return TransferTiming(None, None, None)

    start = delivery.get("ts_ns")
    end = completion.get("ts_ns")
    completion_latency_ns = (
        end - start
        if _is_timestamp(start) and _is_timestamp(end) and end >= start
        else None
    )

    wall_start = delivery.get("wall_time_ns")
    wall_end = completion.get("wall_time_ns")
    if not (
        _is_timestamp(wall_start) and _is_timestamp(wall_end) and wall_end >= wall_start
    ):
        wall_start = None
        wall_end = None
    return TransferTiming(completion_latency_ns, wall_start, wall_end)


def _contains_operation(
    record: Mapping[str, object],
    op_handle: object,
) -> bool:
    if record.get("operation") != "poll_completed":
        return False
    results = record.get("results")
    return isinstance(results, list) and any(
        isinstance(result, Mapping) and result.get("op_handle") == op_handle
        for result in results
    )


def _is_timestamp(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0
