# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import math

from benchmarks.kvccbench.kvccbench.config.schema import (
    MAX_SIGNED_INT64,
    KVCCBenchConfig,
    is_nonnegative_int,
)
from benchmarks.kvccbench.kvccbench.run.scenario import remote_block_count


def validate_config(config: KVCCBenchConfig) -> None:
    _validate_scalar_types(config)
    if config.run.mode not in {"local", "external"}:
        raise ValueError(f"unknown run mode: {config.run.mode}")
    if config.run.router not in {"mockrouter", "dynamo"}:
        raise ValueError("router must be one of: mockrouter, dynamo")
    if config.model.max_model_len <= 0:
        raise ValueError("max_model_len must be positive")
    if config.model.block_size <= 0:
        raise ValueError("block_size must be positive")
    if not config.cache.enable_prefix_caching:
        raise ValueError("prefix caching must be enabled in functional mode")

    _validate_workers(config)
    _validate_ports(config)
    _validate_kvcc(config)
    _validate_sampling(config)
    _validate_workload(config)
    if config.run.seed + config.workload.num_requests - 1 > MAX_SIGNED_INT64:
        raise ValueError("sampling seeds exceed signed int64 maximum")


def _validate_scalar_types(config: KVCCBenchConfig) -> None:
    _require_string(config.run.name, "run name")
    _require_string(config.run.output_dir, "output_dir")
    _require_string(config.run.mode, "run mode")
    _require_string(config.run.router, "router")
    _require_string(config.run.vllm_dir, "vllm_dir")
    if not is_nonnegative_int(config.run.seed):
        raise ValueError("run seed must be a nonnegative integer")
    if config.run.seed > MAX_SIGNED_INT64:
        raise ValueError("sampling seeds exceed signed int64 maximum")

    _require_string(config.model.name, "model name")
    if config.model.revision is not None:
        _require_string(config.model.revision, "model revision")
    _require_integer(config.model.max_model_len, "max_model_len")
    _require_integer(config.model.block_size, "block_size")
    _require_string(config.model.dtype, "dtype")
    _require_numeric(config.cache.gpu_memory_utilization, "gpu_memory_utilization")
    _require_integer(config.cache.num_gpu_blocks_override, "num_gpu_blocks_override")
    _require_integer(config.cache.cpu_bytes_to_use, "cpu_bytes_to_use")
    _require_boolean(config.cache.enable_external_pinning, "enable_external_pinning")
    _require_boolean(config.cache.enable_prefix_caching, "enable_prefix_caching")
    _require_string(config.kvcc.control_host, "control_host")
    _require_string(config.kvcc.control_advertise_host, "control_advertise_host")
    _require_integer(config.kvcc.control_port_base, "control_port_base")
    _require_integer(config.kvcc.agent_port_base, "agent_port_base")
    _require_integer(config.kvcc.control_timeout_ms, "control_timeout_ms")
    _require_integer(config.kvcc.operation_timeout_ms, "operation_timeout_ms")
    _require_string(config.kvcc.checksum, "checksum")
    _require_integer(config.kvcc.checksum_sample_blocks, "checksum_sample_blocks")
    _require_boolean(config.kvcc.eager_ctrl_connect, "eager_ctrl_connect")
    _require_boolean(config.kvcc.early_remote_pin, "early_remote_pin")
    _require_boolean(config.kvcc.opportunistic_query, "opportunistic_query")
    _require_numeric(config.sampling.temperature, "sampling temperature")
    _require_boolean(config.sampling.ignore_eos, "sampling ignore_eos")

    workload = config.workload
    _require_string(workload.mode, "workload mode")
    for name in (
        "isl",
        "osl",
        "num_requests",
        "warmup_requests",
        "concurrency",
        "cacheable_prompt_blocks",
        "preparation_batch_size",
    ):
        _require_integer(getattr(workload, name), name)
    _require_string(workload.pairing_policy, "pairing_policy")
    _require_numeric(workload.remote_g2_ratio, "remote_g2_ratio")
    _require_numeric(workload.shared_prefix_ratio, "shared_prefix_ratio")
    _require_boolean(workload.assignment_enabled, "assignment_enabled")
    if workload.assignment_group_id is not None:
        _require_string(workload.assignment_group_id, "assignment_group_id")
    for name in ("assignment_source_worker_id", "assignment_target_worker_id"):
        value = getattr(workload, name)
        if value is not None:
            _require_integer(value, name)
    _require_string(workload.assignment_local_tier, "assignment_local_tier")
    _require_integer(workload.assignment_local_blocks, "assignment_local_blocks")
    if workload.assignment_remote_blocks is not None:
        _require_integer(
            workload.assignment_remote_blocks,
            "assignment_remote_blocks",
        )
    for name in ("trace_path", "trace_format", "replay_policy"):
        value = getattr(workload, name)
        if value is not None:
            _require_string(value, name)
    if workload.max_requests is not None:
        _require_integer(workload.max_requests, "max_requests")

    for worker in config.workers:
        _require_integer(worker.id, "worker id")
        for gpu in worker.gpus:
            _require_integer(gpu, "worker GPU ID")
        _require_integer(worker.tensor_parallel_size, "tensor_parallel_size")


def _require_integer(value: object, name: str) -> None:
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError(f"{name} must be an integer")


def _require_numeric(value: object, name: str) -> None:
    if not isinstance(value, int | float) or isinstance(value, bool):
        raise ValueError(f"{name} must be numeric")


def _require_string(value: object, name: str) -> None:
    if not isinstance(value, str):
        raise ValueError(f"{name} must be a string")


def _require_boolean(value: object, name: str) -> None:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a boolean")


def _validate_port(port: int) -> None:
    if port < 1 or port > 65535:
        raise ValueError("ports must be between 1 and 65535")


def _validate_ports(config: KVCCBenchConfig) -> None:
    num_workers = len(config.workers)
    control_ports = _port_range(config.kvcc.control_port_base, num_workers)
    agent_ports = _port_range(config.kvcc.agent_port_base, num_workers)
    if not control_ports.isdisjoint(agent_ports):
        raise ValueError("control and agent port ranges must not collide")


def _port_range(base: int, count: int) -> set[int]:
    _validate_port(base)
    _validate_port(base + count - 1)
    return set(range(base, base + count))


def _validate_kvcc(config: KVCCBenchConfig) -> None:
    if config.kvcc.control_timeout_ms <= 0:
        raise ValueError("control_timeout_ms must be positive")
    if config.kvcc.operation_timeout_ms <= 0:
        raise ValueError("operation_timeout_ms must be positive")
    if config.kvcc.checksum not in {"off", "sample", "full"}:
        raise ValueError("checksum must be one of: off, sample, full")
    if config.kvcc.checksum_sample_blocks <= 0:
        raise ValueError("checksum_sample_blocks must be positive")


def _validate_workers(config: KVCCBenchConfig) -> None:
    if not config.workers:
        raise ValueError("at least one worker is required")

    worker_ids = [worker.id for worker in config.workers]
    if len(set(worker_ids)) != len(worker_ids):
        raise ValueError("worker IDs must be unique")

    for worker in config.workers:
        if worker.id < 0:
            raise ValueError("worker id must be nonnegative")
        if any(gpu < 0 for gpu in worker.gpus):
            raise ValueError("worker GPU ID must be nonnegative")
        if worker.tensor_parallel_size <= 0:
            raise ValueError("tensor_parallel_size must be positive")

    if config.run.mode == "local":
        gpu_ids = [gpu for worker in config.workers for gpu in worker.gpus]
        if len(set(gpu_ids)) != len(gpu_ids):
            raise ValueError("GPU IDs must be unique")
        for worker in config.workers:
            if len(worker.gpus) != 1 or worker.tensor_parallel_size != 1:
                raise ValueError("local mode currently supports one GPU per worker")


def _validate_sampling(config: KVCCBenchConfig) -> None:
    if (
        isinstance(config.sampling.temperature, bool)
        or config.sampling.temperature != 0.0
    ):
        raise ValueError("sampling temperature must be zero")
    if config.sampling.ignore_eos is not True:
        raise ValueError("sampling ignore_eos must be true")


def _validate_workload(config: KVCCBenchConfig) -> None:
    workload = config.workload
    if workload.mode not in {"synthetic", "trace"}:
        raise ValueError(f"unknown workload mode: {workload.mode}")
    if workload.isl <= 0:
        raise ValueError("isl must be positive")
    if workload.osl <= 0:
        raise ValueError("osl must be positive")
    if workload.isl + workload.osl > config.model.max_model_len:
        raise ValueError("isl + osl must be <= max_model_len")
    if workload.concurrency <= 0:
        raise ValueError("concurrency must be positive")
    if workload.num_requests <= 0:
        raise ValueError("num_requests must be positive")
    if workload.warmup_requests < 0:
        raise ValueError("warmup_requests must be nonnegative")
    if workload.pairing_policy != "all_ordered_pairs":
        raise ValueError("pairing_policy must be all_ordered_pairs")
    if workload.cacheable_prompt_blocks <= 0:
        raise ValueError("cacheable_prompt_blocks must be positive")
    if workload.preparation_batch_size <= 0:
        raise ValueError("preparation_batch_size must be positive")
    if workload.assignment_local_tier not in {"none", "g1", "local_g2"}:
        raise ValueError("assignment_local_tier must be one of: none, g1, local_g2")
    if workload.assignment_local_blocks < 0:
        raise ValueError("assignment_local_blocks must be nonnegative")
    if (
        workload.assignment_remote_blocks is not None
        and workload.assignment_remote_blocks < 0
    ):
        raise ValueError("assignment_remote_blocks must be nonnegative")
    if workload.assignment_local_tier == "none" and workload.assignment_local_blocks:
        raise ValueError("assignment_local_blocks must be zero when tier is none")
    remote_block_count(
        workload.remote_g2_ratio,
        workload.cacheable_prompt_blocks,
    )
    if (
        not math.isfinite(workload.shared_prefix_ratio)
        or not 0 <= workload.shared_prefix_ratio <= 1
    ):
        raise ValueError("shared_prefix_ratio must be between 0 and 1")
    if workload.mode != "trace":
        if workload.trace_path is not None:
            raise ValueError("trace_path requires trace workload mode")
        if workload.trace_format is not None:
            raise ValueError("trace_format requires trace workload mode")
        if workload.max_requests is not None:
            raise ValueError("max_requests requires trace workload mode")
        if workload.replay_policy is not None:
            raise ValueError("replay_policy requires trace workload mode")
    else:
        if workload.trace_path is None:
            raise ValueError("trace_path is required for trace workload mode")
        if not workload.trace_path.strip():
            raise ValueError("trace workload requires nonempty trace_path")
        if workload.trace_format is None:
            raise ValueError("trace_format is required for trace workload mode")
        if not workload.trace_format.strip():
            raise ValueError("trace workload requires nonempty trace_format")
        if workload.replay_policy is None:
            raise ValueError("replay_policy is required for trace workload mode")
        if workload.replay_policy not in {
            "timestamp",
            "concurrency",
            "closed_loop",
            "burst",
        }:
            raise ValueError(f"unknown replay_policy: {workload.replay_policy}")
        if workload.max_requests is not None and workload.max_requests <= 0:
            raise ValueError("max_requests must be positive")
