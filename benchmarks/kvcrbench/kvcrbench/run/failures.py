# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

from benchmarks.kvcrbench.kvcrbench.config import KVCRBenchConfig
from benchmarks.kvcrbench.kvcrbench.metrics import (
    distribution_stats,
    empty_metrics,
    empty_transfer_metrics,
)
from benchmarks.kvcrbench.kvcrbench.reporting import derive_cache_capacity
from benchmarks.kvcrbench.kvcrbench.run.workload import NormalizedRequest


def failure_summary(
    config: KVCRBenchConfig,
    message: str,
) -> dict[str, object]:
    summary = {
        "correctness": {"passed": False, "failures": [message]},
        "run_outcome": {
            "requests": {
                "expected": config.workload.num_requests,
                "completed": 0,
            },
            "transfers": {"total": 0, "completed": 0},
            "output_tokens": {
                "expected": (config.workload.num_requests * config.workload.osl),
                "completed": 0,
            },
        },
        "remote_g2": {
            "requested_ratio": config.workload.remote_g2_ratio,
            "planned_blocks": 0,
            "completed_blocks": 0,
            "achieved_ratio": 0.0,
            "success_rate": 0.0,
        },
        "requests": {
            "worker_ttft_ns": distribution_stats([]),
            "coordinator_latency_ns": distribution_stats([]),
            "inter_token_latency_ns": distribution_stats([]),
        },
        "transfers": empty_transfer_metrics(),
        "metrics": empty_metrics(),
    }
    summary["cache_capacity"] = derive_cache_capacity(
        config,
        (),
        configured_g1_blocks=config.cache.num_gpu_blocks_override,
    )
    return summary


def request_failure_summary(
    config: KVCRBenchConfig,
    request: NormalizedRequest | None,
    error: BaseException,
) -> dict[str, object]:
    message = str(error)
    if not message.startswith("request="):
        request_id = "unknown" if request is None else request.request_id
        message = f"request={request_id} source=unknown target=unknown: {message}"
    return failure_summary(config, message)


def append_summary_failure(
    summary: dict[str, object],
    message: str,
) -> None:
    correctness = summary.setdefault("correctness", {})
    if not isinstance(correctness, dict):
        return
    failures = correctness.setdefault("failures", [])
    if isinstance(failures, list):
        failures.append(message)
    correctness["passed"] = False
