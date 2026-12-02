# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from vllm.v1.core.kv_cache_utils import ExternalBlockHash

from benchmarks.kvcrbench.kvcrbench.config import KVCRBenchConfig
from benchmarks.kvcrbench.kvcrbench.routers.common.errors import close_all
from benchmarks.kvcrbench.kvcrbench.routers.common.prompts import (
    FILL_PROMPTS,
    eviction_prompt_token_ids,
    tokenize_fill_prompts,
)
from benchmarks.kvcrbench.kvcrbench.routers.mockrouter.config import (
    MockRouterHarnessConfig,
)
from benchmarks.kvcrbench.kvcrbench.routers.mockrouter.events import (
    KVEventSubscriber,
)
from benchmarks.kvcrbench.kvcrbench.routers.mockrouter.generation import generate
from benchmarks.kvcrbench.kvcrbench.routers.mockrouter.plan import make_router_hint
from benchmarks.kvcrbench.kvcrbench.routers.mockrouter.residency import (
    drain_kv_events,
    select_host_only_candidate,
    wait_for_host_only_prompt,
)
from benchmarks.kvcrbench.kvcrbench.routers.mockrouter.response import (
    validate_generation_response,
)
from benchmarks.kvcrbench.kvcrbench.routers.mockrouter.worker import (
    MockRouterWorker,
    start_mockrouter_worker,
    wait_for_agent,
)
from benchmarks.kvcrbench.kvcrbench.transfer.evidence import (
    TransferEvidence,
    parse_probe_records,
    validate_transfer_evidence,
)
from benchmarks.kvcrbench.kvcrbench.transfer.failures import failed_transfer_metric
from benchmarks.kvcrbench.kvcrbench.transfer.operations import (
    wait_for_operation,
)
from benchmarks.kvcrbench.kvcrbench.transfer.timing import extract_transfer_timing


@dataclass(frozen=True)
class MockRouterDependencies:
    harness_config_from_benchmark: Callable[
        [KVCRBenchConfig, object], MockRouterHarnessConfig
    ]
    kv_event_subscriber_cls: Callable[[str], Any]
    start_worker: Callable[..., MockRouterWorker]
    wait_for_agent: Callable[[MockRouterWorker], None]
    eviction_prompt_token_ids: Callable[[Sequence[int], int], tuple[int, ...]]
    wait_for_host_only_prompt: Callable[..., tuple[ExternalBlockHash, ...]]
    drain_kv_events: Callable[..., None]
    make_router_hint: Callable[
        [str, str, tuple[ExternalBlockHash, ...]], dict[str, Any]
    ]
    wait_for_operation: Callable[..., list[dict[str, Any]]]
    parse_probe_records: Callable[[str], list[dict[str, Any]]]
    validate_transfer_evidence: Callable[..., TransferEvidence]
    extract_transfer_timing: Callable[..., Any]
    tokenize_fill_prompts: Callable[[str], Sequence[list[int]]]
    fill_prompts: Sequence[str]
    select_host_only_candidate: Callable[..., tuple[int, tuple[ExternalBlockHash, ...]]]
    failed_transfer_metric: Callable[..., Any]
    close_all: Callable[[Sequence[Any]], None]
    validate_generation_response: Callable[[dict[str, Any]], None]
    generate: Callable[..., dict[str, Any]]


def default_mockrouter_dependencies() -> MockRouterDependencies:
    return MockRouterDependencies(
        harness_config_from_benchmark=MockRouterHarnessConfig.from_benchmark,
        kv_event_subscriber_cls=KVEventSubscriber,
        start_worker=start_mockrouter_worker,
        wait_for_agent=wait_for_agent,
        eviction_prompt_token_ids=eviction_prompt_token_ids,
        wait_for_host_only_prompt=wait_for_host_only_prompt,
        drain_kv_events=drain_kv_events,
        make_router_hint=make_router_hint,
        wait_for_operation=wait_for_operation,
        parse_probe_records=parse_probe_records,
        validate_transfer_evidence=validate_transfer_evidence,
        extract_transfer_timing=extract_transfer_timing,
        tokenize_fill_prompts=tokenize_fill_prompts,
        fill_prompts=FILL_PROMPTS,
        select_host_only_candidate=select_host_only_candidate,
        failed_transfer_metric=failed_transfer_metric,
        close_all=close_all,
        validate_generation_response=validate_generation_response,
        generate=generate,
    )


__all__ = (
    "MockRouterDependencies",
    "default_mockrouter_dependencies",
)
