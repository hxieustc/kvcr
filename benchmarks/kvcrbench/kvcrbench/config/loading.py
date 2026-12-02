# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import os
from copy import deepcopy
from pathlib import Path
from typing import Any

import tomllib

from benchmarks.kvcrbench.kvcrbench.config.schema import (
    CacheConfig,
    KVCRBenchConfig,
    KVCRConfig,
    ModelConfig,
    RunConfig,
    SamplingConfig,
    WorkerConfig,
    WorkloadConfig,
)
from benchmarks.kvcrbench.kvcrbench.config.validation import validate_config
from benchmarks.kvcrbench.kvcrbench.routers.loader import canonical_router_name

TOP_LEVEL_SECTIONS = {
    "run",
    "model",
    "cache",
    "kvcr",
    "sampling",
    "workload",
    "workers",
}

SECTION_KEYS = {
    "run": {"name", "output_dir", "mode", "router", "seed", "vllm_dir"},
    "model": {"name", "revision", "max_model_len", "block_size", "dtype"},
    "cache": {
        "gpu_memory_utilization",
        "num_gpu_blocks_override",
        "cpu_bytes_to_use",
        "enable_external_pinning",
        "enable_prefix_caching",
    },
    "kvcr": {
        "control_host",
        "control_advertise_host",
        "control_port_base",
        "agent_port_base",
        "control_timeout_ms",
        "operation_timeout_ms",
        "checksum",
        "checksum_sample_blocks",
        "eager_ctrl_connect",
        "early_remote_pin",
        "opportunistic_query",
    },
    "sampling": {"temperature", "ignore_eos"},
    "workload": {
        "mode",
        "isl",
        "osl",
        "num_requests",
        "warmup_requests",
        "concurrency",
        "remote_g2_ratio",
        "shared_prefix_ratio",
        "trace_path",
        "trace_format",
        "replay_policy",
        "max_requests",
        "pairing_policy",
        "cacheable_prompt_blocks",
        "preparation_batch_size",
        "assignment_enabled",
        "assignment_group_id",
        "assignment_source_worker_id",
        "assignment_target_worker_id",
        "assignment_local_tier",
        "assignment_local_blocks",
        "assignment_remote_blocks",
    },
    "workers": {"id", "gpus", "tensor_parallel_size"},
}


def resolve_config(
    config_path: str | Path | None = None,
    *,
    cli: dict[str, Any] | None = None,
    environ: dict[str, str] | None = None,
) -> KVCRBenchConfig:
    data = default_data()

    if config_path is not None:
        file_data = read_toml(Path(config_path))
        validate_unknown_keys(file_data)
        merge_dict(data, file_data)

    apply_environment(data, os.environ if environ is None else environ)
    apply_cli(data, {} if cli is None else cli)

    config = build_config(data)
    validate_config(config)
    return config


def default_data() -> dict[str, Any]:
    return KVCRBenchConfig().to_toml_dict()


def read_toml(path: Path) -> dict[str, Any]:
    with path.open("rb") as f:
        data = tomllib.load(f)
    if not isinstance(data, dict):
        raise ValueError("config file must contain a TOML table")
    return data


def validate_unknown_keys(data: dict[str, Any]) -> None:
    for section, value in data.items():
        if section not in TOP_LEVEL_SECTIONS:
            raise ValueError(f"unknown config section: {section}")
        if section == "workers":
            if not isinstance(value, list):
                raise ValueError("workers must be an array of tables")
            for worker in value:
                validate_section_keys("workers", worker)
        elif isinstance(value, dict):
            validate_section_keys(section, value)


def validate_section_keys(section: str, value: dict[str, Any]) -> None:
    for key in value:
        if key not in SECTION_KEYS[section]:
            raise ValueError(f"unknown config key: {section}.{key}")


def merge_dict(target: dict[str, Any], source: dict[str, Any]) -> None:
    for key, value in source.items():
        if isinstance(value, dict) and isinstance(target.get(key), dict):
            merge_dict(target[key], value)
        else:
            target[key] = deepcopy(value)


def apply_environment(data: dict[str, Any], environ: dict[str, str]) -> None:
    scalar_env = {
        "KVCRBENCH_ROUTER": ("run", "router", str),
        "KVCRBENCH_OUTPUT_DIR": ("run", "output_dir", str),
        "KVCRBENCH_VLLM_DIR": ("run", "vllm_dir", str),
        "KVCRBENCH_MODEL": ("model", "name", str),
        "KVCRBENCH_CHECKSUM": ("kvcr", "checksum", str),
        "KVCRBENCH_CHECKSUM_SAMPLE_BLOCKS": (
            "kvcr",
            "checksum_sample_blocks",
            int,
        ),
        "KVCRBENCH_OPERATION_TIMEOUT_MS": ("kvcr", "operation_timeout_ms", int),
        "KVCRBENCH_ISL": ("workload", "isl", int),
        "KVCRBENCH_OSL": ("workload", "osl", int),
        "KVCRBENCH_REMOTE_G2_RATIO": ("workload", "remote_g2_ratio", float),
    }
    for env_name, (section, key, parser) in scalar_env.items():
        value = environ.get(env_name)
        if value not in (None, ""):
            data[section][key] = parser(value)

    apply_worker_override(
        data,
        num_workers=environ.get("KVCRBENCH_NUM_WORKERS"),
        worker_gpus=environ.get("KVCRBENCH_WORKER_GPUS"),
    )


def apply_cli(data: dict[str, Any], cli: dict[str, Any]) -> None:
    scalar_cli = {
        "router": ("run", "router"),
        "output_dir": ("run", "output_dir"),
        "vllm_dir": ("run", "vllm_dir"),
        "model": ("model", "name"),
        "checksum": ("kvcr", "checksum"),
        "checksum_sample_blocks": ("kvcr", "checksum_sample_blocks"),
        "operation_timeout_ms": ("kvcr", "operation_timeout_ms"),
        "isl": ("workload", "isl"),
        "osl": ("workload", "osl"),
        "num_requests": ("workload", "num_requests"),
        "warmup_requests": ("workload", "warmup_requests"),
        "concurrency": ("workload", "concurrency"),
        "remote_g2_ratio": ("workload", "remote_g2_ratio"),
        "trace_path": ("workload", "trace_path"),
        "trace_format": ("workload", "trace_format"),
        "replay_policy": ("workload", "replay_policy"),
        "workload_mode": ("workload", "mode"),
    }
    for cli_name, (section, key) in scalar_cli.items():
        value = cli.get(cli_name)
        if value is not None:
            data[section][key] = value

    apply_worker_override(
        data,
        num_workers=cli.get("num_workers"),
        worker_gpus=cli.get("worker_gpus"),
    )


def apply_worker_override(
    data: dict[str, Any],
    *,
    num_workers: object | None,
    worker_gpus: object | None,
) -> None:
    if num_workers is None and worker_gpus in (None, ""):
        return

    count = int(num_workers) if num_workers is not None else len(data["workers"])
    if count <= 0:
        raise ValueError("num_workers must be positive")

    if worker_gpus in (None, ""):
        gpus = list(range(count))
    else:
        gpus = parse_int_list(str(worker_gpus), "worker_gpus")
    if len(gpus) != count:
        raise ValueError("worker_gpus count must match num_workers")

    data["workers"] = [
        {"id": worker_id, "gpus": [gpu], "tensor_parallel_size": 1}
        for worker_id, gpu in enumerate(gpus)
    ]


def parse_int_list(value: str, field_name: str) -> list[int]:
    try:
        return [int(part.strip()) for part in value.split(",") if part.strip()]
    except ValueError as exc:
        raise ValueError(f"{field_name} must contain integers") from exc


def build_config(data: dict[str, Any]) -> KVCRBenchConfig:
    run_data = dict(data["run"])
    run_data["router"] = canonical_router_name(run_data["router"])
    workers = tuple(
        WorkerConfig(
            id=worker["id"],
            gpus=tuple(worker["gpus"]),
            tensor_parallel_size=worker.get("tensor_parallel_size", 1),
        )
        for worker in data["workers"]
    )
    return KVCRBenchConfig(
        run=RunConfig(**run_data),
        model=ModelConfig(**data["model"]),
        cache=CacheConfig(**data["cache"]),
        kvcr=KVCRConfig(**data["kvcr"]),
        sampling=SamplingConfig(**data["sampling"]),
        workload=WorkloadConfig(**data["workload"]),
        workers=workers,
    )
