# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import functools
from collections.abc import Callable, Iterable

from benchmarks.kvcrbench.kvcrbench.config import KVCRBenchConfig
from benchmarks.kvcrbench.kvcrbench.metrics import RequestMetrics
from benchmarks.kvcrbench.kvcrbench.run.assignment import assignment_profile_record
from benchmarks.kvcrbench.kvcrbench.run.execution import (
    ExecutionResult,
    PreparedRequest,
)
from benchmarks.kvcrbench.kvcrbench.run.workload import NormalizedRequest

DecodeTokenIds = Callable[[str, Iterable[int]], str]


@functools.cache
def _tokenizer(model: str):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(model)


def decode_token_ids(model: str, token_ids: Iterable[int]) -> str:
    return _tokenizer(model).decode(list(token_ids), skip_special_tokens=False)


def raw_io_record(execution: ExecutionResult) -> dict[str, object]:
    return {
        "request_id": execution.request_id,
        "input": {
            "text": execution.prompt_text,
            "token_ids": list(execution.prompt_token_ids),
        },
        "baseline_output": {
            "text": execution.baseline_output_text,
            "token_ids": list(execution.baseline_output_ids),
        },
        "measured_output": {
            "text": execution.remote_output_text,
            "token_ids": list(execution.remote_output_ids),
        },
        "outputs_match": (execution.remote_output_ids == execution.baseline_output_ids),
        "first_token_matches": first_token_matches(execution),
        "failure_stage": None,
    }


def persistent_raw_io_record(
    prepared: PreparedRequest,
    execution: ExecutionResult,
    phase: str,
) -> dict[str, object]:
    evidence = execution.evidence
    remote_blocks = 0 if evidence is None else evidence.completed_blocks
    record = raw_io_record(execution)
    record["phase"] = phase
    record["source_worker_id"] = prepared.source_worker_id
    record["target_worker_id"] = prepared.target_worker_id
    record["requested_remote_ratio"] = prepared.scenario.remote_g2_ratio
    record["achieved_remote_ratio"] = (
        0.0 if evidence is None else remote_blocks / execution.cacheable_prompt_blocks
    )
    record["cache_hits"] = {
        "cacheable_prompt_blocks": execution.cacheable_prompt_blocks,
        "g1_hit_blocks": execution.g1_hit_blocks,
        "local_g2_hit_blocks": execution.local_g2_hit_blocks,
        "remote_g2_hit_blocks": remote_blocks,
        "miss_blocks": (
            execution.cacheable_prompt_blocks
            - execution.g1_hit_blocks
            - execution.local_g2_hit_blocks
            - remote_blocks
        ),
    }
    assignment_profile = assignment_profile_record(prepared)
    if assignment_profile["enabled"]:
        record["assignment_profile"] = assignment_profile
    return record


def first_token_matches(execution: ExecutionResult) -> bool:
    return bool(
        execution.baseline_output_ids
        and execution.remote_output_ids
        and execution.baseline_output_ids[0] == execution.remote_output_ids[0]
    )


def build_raw_io_failure_record(
    config: KVCRBenchConfig,
    request: NormalizedRequest | None,
    execution: ExecutionResult | None,
    failure_stage: str,
    *,
    decode_token_ids: DecodeTokenIds = decode_token_ids,
) -> dict[str, object]:
    request_id = "unknown" if request is None else request.request_id
    if execution is not None:
        record = raw_io_record(execution)
        record["failure_stage"] = failure_stage
        return record
    token_ids = () if request is None else request.prompt_token_ids
    return {
        "request_id": request_id,
        "input": {
            "text": decode_token_ids(config.model.name, token_ids),
            "token_ids": list(token_ids),
        },
        "baseline_output": None,
        "measured_output": None,
        "failure_stage": failure_stage,
    }


def failed_persistent_raw_io_record(
    config: KVCRBenchConfig,
    prepared: PreparedRequest,
    metric: RequestMetrics,
    phase: str,
    *,
    failure_stage: str = "execute",
) -> dict[str, object]:
    record = build_raw_io_failure_record(
        config,
        prepared.scenario,
        None,
        failure_stage,
    )
    record.update(
        {
            "phase": phase,
            "source_worker_id": prepared.source_worker_id,
            "target_worker_id": prepared.target_worker_id,
            "requested_remote_ratio": prepared.scenario.remote_g2_ratio,
            "achieved_remote_ratio": metric.achieved_remote_ratio,
        }
    )
    return record
