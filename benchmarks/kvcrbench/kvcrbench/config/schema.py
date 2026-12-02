# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

DEFAULT_MODEL = "Qwen/Qwen3-0.6B-FP8"
DEFAULT_OUTPUT_DIR = "/tmp/kvcrbench"
MAX_SIGNED_INT64 = 2**63 - 1


@dataclass(frozen=True)
class RunConfig:
    name: str = "kvcrbench"
    output_dir: str = DEFAULT_OUTPUT_DIR
    mode: str = "local"
    router: str = "mockrouter"
    seed: int = 0
    vllm_dir: str = "."


@dataclass(frozen=True)
class ModelConfig:
    name: str = DEFAULT_MODEL
    revision: str | None = None
    max_model_len: int = 8192
    block_size: int = 16
    dtype: str = "auto"


@dataclass(frozen=True)
class CacheConfig:
    gpu_memory_utilization: float = 0.10
    num_gpu_blocks_override: int = 64
    cpu_bytes_to_use: int = 1_000_000_000
    enable_external_pinning: bool = True
    enable_prefix_caching: bool = True


@dataclass(frozen=True)
class KVCRConfig:
    control_host: str = "0.0.0.0"
    control_advertise_host: str = "127.0.0.1"
    control_port_base: int = 23280
    agent_port_base: int = 23380
    control_timeout_ms: int = 5000
    operation_timeout_ms: int = 30000
    checksum: str = "off"
    checksum_sample_blocks: int = 1
    eager_ctrl_connect: bool = False
    early_remote_pin: bool = False
    opportunistic_query: bool = False


@dataclass(frozen=True)
class SamplingConfig:
    temperature: float = 0.0
    ignore_eos: bool = True


@dataclass(frozen=True)
class WorkloadConfig:
    mode: str = "synthetic"
    isl: int = 4096
    osl: int = 256
    num_requests: int = 100
    warmup_requests: int = 8
    concurrency: int = 8
    remote_g2_ratio: float = 0.75
    shared_prefix_ratio: float = 0.90
    trace_path: str | None = None
    trace_format: str | None = None
    replay_policy: str | None = None
    max_requests: int | None = None
    pairing_policy: str = "all_ordered_pairs"
    cacheable_prompt_blocks: int = 16
    preparation_batch_size: int = 8
    assignment_enabled: bool = False
    assignment_group_id: str | None = None
    assignment_source_worker_id: int | None = None
    assignment_target_worker_id: int | None = None
    assignment_local_tier: str = "none"
    assignment_local_blocks: int = 0
    assignment_remote_blocks: int | None = None


@dataclass(frozen=True)
class WorkerConfig:
    id: int
    gpus: tuple[int, ...]
    tensor_parallel_size: int = 1


@dataclass(frozen=True)
class KVCRBenchConfig:
    run: RunConfig = RunConfig()
    model: ModelConfig = ModelConfig()
    cache: CacheConfig = CacheConfig()
    kvcr: KVCRConfig = KVCRConfig()
    sampling: SamplingConfig = SamplingConfig()
    workload: WorkloadConfig = WorkloadConfig()
    workers: tuple[WorkerConfig, ...] = (
        WorkerConfig(id=0, gpus=(0,), tensor_parallel_size=1),
        WorkerConfig(id=1, gpus=(1,), tensor_parallel_size=1),
    )

    def to_toml_dict(self) -> dict[str, Any]:
        return strip_none(
            {
                "run": asdict(self.run),
                "model": asdict(self.model),
                "cache": asdict(self.cache),
                "kvcr": asdict(self.kvcr),
                "sampling": asdict(self.sampling),
                "workload": asdict(self.workload),
                "workers": [
                    {
                        "id": worker.id,
                        "gpus": list(worker.gpus),
                        "tensor_parallel_size": worker.tensor_parallel_size,
                    }
                    for worker in self.workers
                ],
            }
        )

    def sampling_params_for_request(self, request_index: int) -> dict[str, Any]:
        if not is_nonnegative_int(request_index):
            raise ValueError("request_index must be a nonnegative integer")
        sampling_seed = self.run.seed + request_index
        if sampling_seed > MAX_SIGNED_INT64:
            raise ValueError("sampling seed exceeds signed int64 maximum")
        return {
            "temperature": self.sampling.temperature,
            "ignore_eos": self.sampling.ignore_eos,
            "max_tokens": self.workload.osl,
            "seed": sampling_seed,
        }


def strip_none(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            key: strip_none(item) for key, item in value.items() if item is not None
        }
    if isinstance(value, list):
        return [strip_none(item) for item in value]
    if isinstance(value, tuple):
        return [strip_none(item) for item in value]
    return value


def is_nonnegative_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0
