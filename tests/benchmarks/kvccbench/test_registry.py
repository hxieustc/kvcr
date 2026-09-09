# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

from dataclasses import replace

import pytest

from benchmarks.kvccbench.kvccbench.config import (
    KVCCConfig,
    WorkerConfig,
    resolve_config,
)
from benchmarks.kvccbench.kvccbench.worker.registry import (
    WorkerRecord,
    build_local_registry,
    compatibility_dict,
    validate_local_registry,
)


def test_build_local_registry_assigns_distinct_endpoints() -> None:
    config = resolve_config(environ={})

    records = build_local_registry(config)

    assert [record.worker_id for record in records] == [0, 1]
    assert records[0].agent_endpoint == "tcp://127.0.0.1:23380"
    assert records[1].agent_endpoint == "tcp://127.0.0.1:23381"
    assert records[0].kvcc_control_endpoint == "tcp://127.0.0.1:23280"
    assert records[1].kvcc_control_endpoint == "tcp://127.0.0.1:23281"
    assert records[0].gpus == (0,)
    assert records[1].gpus == (1,)


def test_build_local_registry_is_sorted_by_worker_id() -> None:
    config = resolve_config(environ={})
    config = replace(config, workers=tuple(reversed(config.workers)))

    records = build_local_registry(config)

    assert [record.worker_id for record in records] == [0, 1]


def test_compatibility_dict_has_phase_one_contract() -> None:
    config = resolve_config(environ={})

    assert compatibility_dict(config) == {
        "model": "Qwen/Qwen3-0.6B-FP8",
        "model_revision": None,
        "tokenizer_revision": None,
        "block_size": 16,
        "dtype": "auto",
        "layout": "HND",
        "kv_group_count": 1,
        "prefix_cache_hash_algorithm": "sha256",
    }


@pytest.mark.parametrize("worker_count", [2, 3, 4, 5])
def test_local_registry_accepts_two_or_more_workers(worker_count: int) -> None:
    config = resolve_config(environ={})
    config = replace(
        config,
        workers=tuple(
            WorkerConfig(id=worker_id, gpus=(worker_id,))
            for worker_id in range(worker_count)
        ),
    )

    records = build_local_registry(config)

    assert tuple(record.worker_id for record in records) == tuple(range(worker_count))


@pytest.mark.parametrize("worker_count", [0, 1])
def test_local_registry_rejects_worker_count_outside_range(
    worker_count: int,
) -> None:
    config = resolve_config(environ={})
    config = replace(
        config,
        workers=tuple(
            WorkerConfig(id=worker_id, gpus=(worker_id,))
            for worker_id in range(worker_count)
        ),
    )

    with pytest.raises(ValueError, match="at least two workers"):
        build_local_registry(config)


def test_local_registry_rejects_noncontiguous_worker_ids() -> None:
    config = resolve_config(environ={})
    config = replace(
        config,
        workers=(
            WorkerConfig(id=0, gpus=(0,)),
            WorkerConfig(id=2, gpus=(1,)),
        ),
    )

    with pytest.raises(ValueError, match="contiguous"):
        build_local_registry(config)


@pytest.mark.parametrize(
    ("records", "message"),
    [
        (
            (
                WorkerRecord(0, "tcp://host:1", "tcp://host:3", "host", (0,), 1, "m"),
                WorkerRecord(0, "tcp://host:2", "tcp://host:4", "host", (1,), 1, "m"),
            ),
            "duplicate worker id",
        ),
        (
            (
                WorkerRecord(0, "tcp://host:1", "tcp://host:3", "host", (0,), 1, "m"),
                WorkerRecord(1, "tcp://host:2", "tcp://host:4", "host", (0,), 1, "m"),
            ),
            "GPU 0 is assigned to multiple workers",
        ),
        (
            (
                WorkerRecord(0, "tcp://host:1", "tcp://host:3", "host", (), 1, "m"),
                WorkerRecord(1, "tcp://host:2", "tcp://host:4", "host", (1,), 1, "m"),
            ),
            "exactly one GPU",
        ),
        (
            (
                WorkerRecord(0, "http://host:1", "tcp://host:3", "host", (0,), 1, "m"),
                WorkerRecord(1, "tcp://host:2", "tcp://host:4", "host", (1,), 1, "m"),
            ),
            "tcp endpoint",
        ),
        (
            (
                WorkerRecord(0, "tcp://host:1", "tcp://host:3", "host", (0,), 1, "m"),
                WorkerRecord(1, "tcp://host:1", "tcp://host:4", "host", (1,), 1, "m"),
            ),
            "duplicate endpoint",
        ),
        (
            (
                WorkerRecord(0, "tcp://host:1", "tcp://host:3", "host", (0,), 2, "m"),
                WorkerRecord(1, "tcp://host:2", "tcp://host:4", "host", (1,), 1, "m"),
            ),
            "tensor parallel size 1",
        ),
    ],
)
def test_validate_local_registry_fails_closed(
    records: tuple[WorkerRecord, ...], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        validate_local_registry(records)


def test_build_local_registry_uses_configured_hosts_and_ports() -> None:
    config = resolve_config(environ={})
    config = replace(
        config,
        kvcc=KVCCConfig(
            control_advertise_host="worker.local",
            control_port_base=24000,
            agent_port_base=25000,
        ),
        workers=(
            WorkerConfig(id=0, gpus=(4,)),
            WorkerConfig(id=1, gpus=(7,)),
        ),
    )

    records = build_local_registry(config)

    assert records[0].agent_endpoint == "tcp://worker.local:25000"
    assert records[1].kvcc_control_endpoint == "tcp://worker.local:24001"
