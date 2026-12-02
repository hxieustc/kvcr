# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import json
from dataclasses import FrozenInstanceError

import pytest
from vllm.v1.kv_offload.base import OffloadKey, get_offload_block_hash

from benchmarks.kvccbench.kvccbench.transfer.failures import (
    failed_transfer_metric,
)
from benchmarks.kvccbench.kvccbench.transfer.timing import (
    TransferTiming,
    extract_transfer_timing,
)
from benchmarks.kvccbench.kvccbench.worker import entrypoint as worker_entrypoint
from benchmarks.kvccbench.kvccbench.worker.helpers import PROBE_PREFIX


def _key(byte: str) -> tuple[str, int]:
    encoded = byte * 32
    block_hash = int.from_bytes(
        get_offload_block_hash(OffloadKey(bytes.fromhex(encoded))),
        "big",
    ) & ((1 << 64) - 1)
    return encoded, block_hash


def test_extract_transfer_timing_uses_last_transfer_records() -> None:
    records = [
        {"operation": "deliver", "ts_ns": 1, "wall_time_ns": 101},
        {"operation": "poll_completed", "ts_ns": 2, "wall_time_ns": 102},
        {"operation": "deliver", "ts_ns": 10, "wall_time_ns": 1_000},
        {"operation": "poll_completed", "ts_ns": 25, "wall_time_ns": 1_020},
    ]

    assert extract_transfer_timing(records) == TransferTiming(
        completion_latency_ns=15,
        start_wall_time_ns=1_000,
        completion_wall_time_ns=1_020,
    )


def test_extract_transfer_timing_selects_requested_concurrent_transfer() -> None:
    records = [
        {
            "operation": "deliver",
            "request_id": "first",
            "op_handle": "first-op",
            "ts_ns": 100,
            "wall_time_ns": 1_000,
        },
        {
            "operation": "poll_completed",
            "results": [{"op_handle": "first-op", "entries": {"a": True}}],
            "ts_ns": 140,
            "wall_time_ns": 1_040,
        },
        {
            "operation": "deliver",
            "request_id": "second",
            "op_handle": "second-op",
            "ts_ns": 200,
            "wall_time_ns": 2_000,
        },
        {
            "operation": "poll_completed",
            "results": [{"op_handle": "second-op", "entries": {"b": True}}],
            "ts_ns": 280,
            "wall_time_ns": 2_080,
        },
    ]

    assert extract_transfer_timing(
        records,
        request_id="first",
    ) == TransferTiming(40, 1_000, 1_040)


@pytest.mark.parametrize(
    "records",
    [
        [],
        [{"operation": "deliver", "ts_ns": 10, "wall_time_ns": 1_000}],
        [
            {"operation": "deliver"},
            {"operation": "poll_completed"},
        ],
    ],
)
def test_extract_transfer_timing_returns_unavailable_for_missing_data(
    records,
) -> None:
    assert extract_transfer_timing(records) == TransferTiming(None, None, None)


def test_extract_transfer_timing_preserves_wall_window_when_monotonic_reversed() -> (
    None
):
    timing = extract_transfer_timing(
        [
            {"operation": "deliver", "ts_ns": 20, "wall_time_ns": 1_000},
            {
                "operation": "poll_completed",
                "ts_ns": 10,
                "wall_time_ns": 1_020,
            },
        ]
    )

    assert timing == TransferTiming(None, 1_000, 1_020)


def test_extract_transfer_timing_preserves_latency_when_wall_time_reversed() -> None:
    timing = extract_transfer_timing(
        [
            {"operation": "deliver", "ts_ns": 10, "wall_time_ns": 1_020},
            {
                "operation": "poll_completed",
                "ts_ns": 20,
                "wall_time_ns": 1_000,
            },
        ]
    )

    assert timing == TransferTiming(10, None, None)


@pytest.mark.parametrize("invalid", [True, -1])
def test_extract_transfer_timing_rejects_invalid_monotonic_values(invalid) -> None:
    timing = extract_transfer_timing(
        [
            {"operation": "deliver", "ts_ns": invalid, "wall_time_ns": 1_000},
            {
                "operation": "poll_completed",
                "ts_ns": 20,
                "wall_time_ns": 1_020,
            },
        ]
    )

    assert timing == TransferTiming(None, 1_000, 1_020)


@pytest.mark.parametrize("invalid", [True, -1])
def test_extract_transfer_timing_rejects_invalid_wall_values(invalid) -> None:
    timing = extract_transfer_timing(
        [
            {"operation": "deliver", "ts_ns": 10, "wall_time_ns": invalid},
            {
                "operation": "poll_completed",
                "ts_ns": 20,
                "wall_time_ns": 1_020,
            },
        ]
    )

    assert timing == TransferTiming(10, None, None)


def test_transfer_timing_is_frozen() -> None:
    timing = TransferTiming(10, 1_000, 1_020)

    with pytest.raises(FrozenInstanceError):
        timing.completion_latency_ns = 20  # type: ignore[misc]


def test_worker_probe_records_include_monotonic_and_wall_timestamps(
    monkeypatch,
    capsys,
) -> None:
    monkeypatch.setenv("KVCC_TEST_WORKER", "B")
    monkeypatch.setattr(worker_entrypoint.time, "monotonic_ns", lambda: 123)
    monkeypatch.setattr(worker_entrypoint.time, "time_ns", lambda: 456)

    worker_entrypoint.emit("deliver", request_id="request-0")

    line = capsys.readouterr().out
    assert line.startswith(PROBE_PREFIX)
    assert json.loads(line.removeprefix(PROBE_PREFIX)) == {
        "operation": "deliver",
        "request_id": "request-0",
        "ts_ns": 123,
        "wall_time_ns": 456,
        "worker": "B",
    }


def test_failed_transfer_metric_preserves_partial_evidence() -> None:
    key_a, hash_a = _key("01")
    key_b, hash_b = _key("02")
    key_c, hash_c = _key("03")
    target_records = [
        {
            "operation": "deliver",
            "op_handle": "op-1",
            "ts_ns": 100,
            "wall_time_ns": 1_000,
            "blocks": [
                {"key": key_a, "size": 4},
                {"key": key_b, "size": 6},
                {"key": key_c, "size": 8},
            ],
        },
        {
            "operation": "poll_completed",
            "ts_ns": 175,
            "wall_time_ns": 1_090,
            "results": [
                {
                    "op_handle": "op-1",
                    "entries": {key_a: True, key_b: True, key_c: False},
                }
            ],
        },
        {
            "operation": "destination_checksum",
            "key": key_a,
            "size": 4,
            "sha256": "target-a",
        },
        {
            "operation": "destination_checksum",
            "key": key_b,
            "size": 6,
            "sha256": "same-b",
        },
    ]
    source_records = [
        {
            "operation": "source_checksum",
            "key": key_a,
            "size": 4,
            "sha256": "source-a",
        },
        {
            "operation": "source_checksum",
            "key": key_b,
            "size": 6,
            "sha256": "same-b",
        },
    ]

    metric = failed_transfer_metric(
        request_id="request-1",
        source_worker_id=0,
        target_worker_id=1,
        plan={"block_hashes": [hash_a, hash_b, hash_c]},
        source_records=source_records,
        target_records=target_records,
    )

    assert metric is not None
    assert metric.status == "failed"
    assert metric.remote_blocks_planned == 3
    assert metric.remote_blocks_completed == 2
    assert metric.transfer_bytes == 10
    assert metric.completion_latency_ns == 75
    assert metric.start_wall_time_ns == 1_000
    assert metric.completion_wall_time_ns == 1_090
    assert metric.checksum_matches is False


@pytest.mark.parametrize(
    ("source_records", "target_records"),
    [
        (
            [
                {
                    "operation": "source_checksum",
                    "key": "01" * 32,
                    "size": 4,
                    "sha256": "same-a",
                },
                {
                    "operation": "source_checksum",
                    "key": "02" * 32,
                    "size": 6,
                    "sha256": "same-b",
                },
            ],
            [],
        ),
        (
            [
                {
                    "operation": "source_checksum",
                    "key": "01" * 32,
                    "size": 4,
                    "sha256": "same-a",
                },
                {
                    "operation": "source_checksum",
                    "key": "02" * 32,
                    "size": 6,
                    "sha256": "same-b",
                },
            ],
            [
                {
                    "operation": "destination_checksum",
                    "key": "01" * 32,
                    "size": 4,
                    "sha256": "same-a",
                }
            ],
        ),
    ],
)
def test_failed_transfer_metric_leaves_incomplete_checksums_unavailable(
    source_records,
    target_records,
) -> None:
    key_a, hash_a = _key("01")
    key_b, hash_b = _key("02")
    transfer_records = [
        {
            "operation": "deliver",
            "op_handle": "op-1",
            "blocks": [
                {"key": key_a, "size": 4},
                {"key": key_b, "size": 6},
            ],
        },
        {
            "operation": "poll_completed",
            "results": [
                {
                    "op_handle": "op-1",
                    "entries": {key_a: True, key_b: True},
                }
            ],
        },
        *target_records,
    ]

    metric = failed_transfer_metric(
        request_id="request-1",
        source_worker_id=0,
        target_worker_id=1,
        plan={"block_hashes": [hash_a, hash_b]},
        source_records=source_records,
        target_records=transfer_records,
    )

    assert metric is not None
    assert metric.checksum_matches is None


def test_failed_transfer_metric_requires_observed_planned_delivery() -> None:
    _, block_hash = _key("01")

    metric = failed_transfer_metric(
        request_id="request-1",
        source_worker_id=0,
        target_worker_id=1,
        plan={"block_hashes": [block_hash]},
        source_records=[],
        target_records=[],
    )

    assert metric is None


def test_failed_transfer_metric_preserves_delivery_only_start_time() -> None:
    planned_key, planned_hash = _key("01")

    metric = failed_transfer_metric(
        request_id="request-1",
        source_worker_id=0,
        target_worker_id=1,
        plan={"block_hashes": [planned_hash]},
        source_records=[],
        target_records=[
            {
                "operation": "deliver",
                "op_handle": "op-1",
                "blocks": [{"key": planned_key, "size": 4}],
                "ts_ns": 100,
                "wall_time_ns": 1_000,
            }
        ],
    )

    assert metric is not None
    assert metric.start_wall_time_ns == 1_000
    assert metric.completion_wall_time_ns is None
    assert metric.completion_latency_ns is None


def test_failed_transfer_metric_correlates_timing_to_planned_delivery() -> None:
    planned_key, planned_hash = _key("01")
    unrelated_key, _ = _key("02")
    records = [
        {
            "operation": "deliver",
            "op_handle": "planned-op",
            "request_id": "engine-request",
            "blocks": [{"key": planned_key, "size": 4}],
            "ts_ns": 100,
            "wall_time_ns": 1_000,
        },
        {
            "operation": "deliver",
            "op_handle": "stale-op",
            "request_id": "stale-request",
            "blocks": [{"key": unrelated_key, "size": 8}],
            "ts_ns": 200,
            "wall_time_ns": 2_000,
        },
        {
            "operation": "poll_completed",
            "results": [{"op_handle": "stale-op", "entries": {unrelated_key: True}}],
            "ts_ns": 250,
            "wall_time_ns": 2_050,
        },
        {
            "operation": "poll_completed",
            "results": [{"op_handle": "planned-op", "entries": {planned_key: True}}],
            "ts_ns": 180,
            "wall_time_ns": 1_090,
        },
    ]

    metric = failed_transfer_metric(
        request_id="request-1",
        source_worker_id=0,
        target_worker_id=1,
        plan={"block_hashes": [planned_hash]},
        source_records=[],
        target_records=records,
    )

    assert metric is not None
    assert metric.remote_blocks_completed == 1
    assert metric.transfer_bytes == 4
    assert metric.completion_latency_ns == 80
    assert metric.start_wall_time_ns == 1_000
    assert metric.completion_wall_time_ns == 1_090


def test_failed_transfer_metric_excludes_unplanned_delivery_keys() -> None:
    planned_key, planned_hash = _key("01")
    extra_key, _ = _key("02")
    records = [
        {
            "operation": "deliver",
            "op_handle": "op-1",
            "blocks": [
                {"key": planned_key, "size": 4},
                {"key": extra_key, "size": 8},
            ],
        },
        {
            "operation": "poll_completed",
            "results": [
                {
                    "op_handle": "op-1",
                    "entries": {planned_key: True, extra_key: True},
                }
            ],
        },
    ]

    metric = failed_transfer_metric(
        request_id="request-1",
        source_worker_id=0,
        target_worker_id=1,
        plan={"block_hashes": [planned_hash]},
        source_records=[],
        target_records=records,
    )

    assert metric is not None
    assert metric.remote_blocks_planned == 1
    assert metric.remote_blocks_completed == 1
    assert metric.transfer_bytes == 4
