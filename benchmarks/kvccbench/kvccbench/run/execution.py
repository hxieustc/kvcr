# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from vllm.v1.core.kv_cache_utils import ExternalBlockHash

from benchmarks.kvccbench.kvccbench.run.scenario import ScenarioRequest
from benchmarks.kvccbench.kvccbench.transfer.evidence import TransferEvidence


@dataclass(frozen=True)
class PreparedRequest:
    scenario: ScenarioRequest
    prompt_token_ids: tuple[int, ...]
    prompt_text: str
    baseline_output_ids: tuple[int, ...]
    baseline_output_text: str
    full_block_hashes: tuple[ExternalBlockHash, ...]
    remote_block_hashes: tuple[ExternalBlockHash, ...]
    source_control_endpoint: str
    preparation_latency_ns: int

    @property
    def request_id(self) -> str:
        return self.scenario.request_id

    @property
    def source_worker_id(self) -> int:
        return self.scenario.schedule.source_worker_id

    @property
    def target_worker_id(self) -> int:
        return self.scenario.schedule.target_worker_id


@dataclass(frozen=True)
class ExecutionResult:
    request_id: str
    source_worker_id: int
    target_worker_id: int
    prompt_token_ids: tuple[int, ...]
    prompt_text: str
    baseline_output_ids: tuple[int, ...]
    baseline_output_text: str
    remote_output_ids: tuple[int, ...]
    remote_output_text: str
    finish_reason: str | None
    token_timestamps_ns: tuple[int, ...]
    generation_start_ns: int
    coordinator_latency_ns: int
    completion_latency_ns: int | None
    transfer_start_wall_time_ns: int | None
    transfer_completion_wall_time_ns: int | None
    evidence: TransferEvidence | None
    cacheable_prompt_blocks: int
    g1_hit_blocks: int
    local_g2_hit_blocks: int
    prepared: PreparedRequest | None = None


class ExecutionRouter(Protocol):
    def start(self) -> None:
        raise NotImplementedError

    def prepare(self, request: ScenarioRequest) -> PreparedRequest:
        raise NotImplementedError

    def validate_prepared_batch(
        self,
        prepared: Sequence[PreparedRequest],
    ) -> None:
        raise NotImplementedError

    def execute(self, request: PreparedRequest) -> ExecutionResult:
        raise NotImplementedError

    def is_healthy(self) -> bool:
        raise NotImplementedError

    def close(self) -> None:
        raise NotImplementedError
