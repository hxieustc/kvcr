# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

from benchmarks.kvcrbench.kvcrbench.config import KVCRBenchConfig
from benchmarks.kvcrbench.kvcrbench.routers.common.runtime import (
    validate_runtime_checkout,
)

BENCHMARK_MODULE_DIR = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class MockRouterHarnessConfig:
    model: str
    revision: str | None
    dtype: str
    python: Path
    vllm_dir: Path
    logs_dir: Path
    gpu_indices: tuple[int, ...]
    agent_ports: tuple[int, ...]
    kv_event_ports: tuple[int, ...]
    control_ports: tuple[int, ...]
    block_size: int
    max_model_len: int
    num_gpu_blocks: int
    cpu_bytes_to_use: int
    gpu_memory_utilization: float
    operation_timeout_ms: int
    checksum: str
    checksum_sample_blocks: int
    eager_ctrl_connect: bool
    early_remote_pin: bool
    opportunistic_query: bool
    max_output_tokens: int

    @property
    def all_ports(self) -> tuple[int, ...]:
        return self.agent_ports + self.kv_event_ports + self.control_ports

    @classmethod
    def from_benchmark(
        cls,
        config: KVCRBenchConfig,
        logs_dir: str | Path,
    ) -> MockRouterHarnessConfig:
        vllm_dir = validate_runtime_checkout(config.run.vllm_dir)
        worker_ids = tuple(worker.id for worker in config.workers)
        if len(worker_ids) < 2:
            raise ValueError("mockrouter run requires at least two workers")
        if worker_ids != tuple(range(len(worker_ids))):
            raise ValueError(
                "mockrouter run requires contiguous worker IDs starting at zero"
            )
        gpu_indices = tuple(worker.gpus[0] for worker in config.workers)
        agent_base = config.kvcr.agent_port_base
        port_sets = (
            tuple(agent_base + worker_id for worker_id in worker_ids),
            tuple(agent_base + 100 + worker_id for worker_id in worker_ids),
            tuple(
                config.kvcr.control_port_base + worker_id for worker_id in worker_ids
            ),
        )
        flat_ports = [port for pair in port_sets for port in pair]
        if any(not 1 <= port <= 65535 for port in flat_ports):
            raise ValueError("mockrouter worker ports must be between 1 and 65535")
        if len(flat_ports) != len(set(flat_ports)):
            raise ValueError("mockrouter worker ports must be distinct")
        return cls(
            model=config.model.name,
            revision=config.model.revision,
            dtype=config.model.dtype,
            python=Path(sys.executable),
            vllm_dir=vllm_dir,
            logs_dir=Path(logs_dir).resolve(),
            gpu_indices=gpu_indices,
            agent_ports=port_sets[0],
            kv_event_ports=port_sets[1],
            control_ports=port_sets[2],
            block_size=config.model.block_size,
            max_model_len=config.model.max_model_len,
            num_gpu_blocks=config.cache.num_gpu_blocks_override,
            cpu_bytes_to_use=config.cache.cpu_bytes_to_use,
            gpu_memory_utilization=config.cache.gpu_memory_utilization,
            operation_timeout_ms=config.kvcr.operation_timeout_ms,
            checksum=config.kvcr.checksum,
            checksum_sample_blocks=config.kvcr.checksum_sample_blocks,
            eager_ctrl_connect=config.kvcr.eager_ctrl_connect,
            early_remote_pin=config.kvcr.early_remote_pin,
            opportunistic_query=config.kvcr.opportunistic_query,
            max_output_tokens=config.workload.osl,
        )


__all__ = (
    "BENCHMARK_MODULE_DIR",
    "MockRouterHarnessConfig",
)
