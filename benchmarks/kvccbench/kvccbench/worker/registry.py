# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
from urllib.parse import urlparse

from benchmarks.kvccbench.kvccbench.config import KVCCBenchConfig


@dataclass(frozen=True)
class WorkerRecord:
    worker_id: int
    agent_endpoint: str
    kvcc_control_endpoint: str
    host: str
    gpus: tuple[int, ...]
    tensor_parallel_size: int
    model: str
    status: str = "created"


def build_local_registry(
    config: KVCCBenchConfig,
) -> tuple[WorkerRecord, ...]:
    records = tuple(
        WorkerRecord(
            worker_id=worker.id,
            agent_endpoint=(
                f"tcp://{config.kvcc.control_advertise_host}:"
                f"{config.kvcc.agent_port_base + worker.id}"
            ),
            kvcc_control_endpoint=(
                f"tcp://{config.kvcc.control_advertise_host}:"
                f"{config.kvcc.control_port_base + worker.id}"
            ),
            host=config.kvcc.control_advertise_host,
            gpus=worker.gpus,
            tensor_parallel_size=worker.tensor_parallel_size,
            model=config.model.name,
        )
        for worker in sorted(config.workers, key=lambda item: item.id)
    )
    validate_local_registry(records)
    return records


def validate_local_registry(records: tuple[WorkerRecord, ...]) -> None:
    if len(records) < 2:
        raise ValueError("the functional run requires at least two workers")

    worker_ids = [record.worker_id for record in records]
    if len(worker_ids) != len(set(worker_ids)):
        raise ValueError("duplicate worker id")
    if sorted(worker_ids) != list(range(len(records))):
        raise ValueError("worker IDs must be contiguous starting at zero")

    endpoints = [
        endpoint
        for record in records
        for endpoint in (record.agent_endpoint, record.kvcc_control_endpoint)
    ]
    for endpoint in endpoints:
        _validate_tcp_endpoint(endpoint)
    if len(endpoints) != len(set(endpoints)):
        raise ValueError("duplicate endpoint")

    assigned_gpus: set[int] = set()
    for record in records:
        if len(record.gpus) != 1:
            raise ValueError("each local worker must own exactly one GPU")
        gpu = record.gpus[0]
        if gpu in assigned_gpus:
            raise ValueError(f"GPU {gpu} is assigned to multiple workers")
        assigned_gpus.add(gpu)
        if record.tensor_parallel_size != 1:
            raise ValueError("the functional smoke requires tensor parallel size 1")


def compatibility_dict(config: KVCCBenchConfig) -> dict[str, Any]:
    return {
        "model": config.model.name,
        "model_revision": config.model.revision,
        "tokenizer_revision": config.model.revision,
        "block_size": config.model.block_size,
        "dtype": config.model.dtype,
        "layout": "HND",
        "kv_group_count": 1,
        "prefix_cache_hash_algorithm": "sha256",
    }


def _validate_tcp_endpoint(endpoint: str) -> None:
    try:
        parsed = urlparse(endpoint)
        port = parsed.port
    except ValueError as error:
        raise ValueError(f"invalid tcp endpoint: {endpoint}") from error
    if parsed.scheme != "tcp" or parsed.hostname is None or port is None:
        raise ValueError(f"invalid tcp endpoint: {endpoint}")
    if not 1 <= port <= 65535:
        raise ValueError(f"invalid tcp endpoint: {endpoint}")
