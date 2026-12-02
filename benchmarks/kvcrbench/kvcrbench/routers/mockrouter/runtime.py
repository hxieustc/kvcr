# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

from benchmarks.kvcrbench.kvcrbench.routers.common.errors import close_all
from benchmarks.kvcrbench.kvcrbench.routers.common.prompts import (
    FILL_PROMPTS,
    eviction_prompt_token_ids,
    tokenize_fill_prompts,
)
from benchmarks.kvcrbench.kvcrbench.routers.common.runtime import (
    validate_runtime_checkout as validate_runtime_checkout,
)
from benchmarks.kvcrbench.kvcrbench.routers.mockrouter.client import (
    AgentClient as AgentClient,
)
from benchmarks.kvcrbench.kvcrbench.routers.mockrouter.config import (
    BENCHMARK_MODULE_DIR as BENCHMARK_MODULE_DIR,
)
from benchmarks.kvcrbench.kvcrbench.routers.mockrouter.config import (
    MockRouterHarnessConfig as MockRouterHarnessConfig,
)
from benchmarks.kvcrbench.kvcrbench.routers.mockrouter.errors import (
    MockRouterHarnessFailure as MockRouterHarnessFailure,
)
from benchmarks.kvcrbench.kvcrbench.routers.mockrouter.events import (
    KVEventSubscriber,
)
from benchmarks.kvcrbench.kvcrbench.routers.mockrouter.plan import (
    make_router_hint as make_router_hint,
)
from benchmarks.kvcrbench.kvcrbench.routers.mockrouter.residency import (
    drain_kv_events as _drain_kv_events,
)
from benchmarks.kvcrbench.kvcrbench.routers.mockrouter.residency import (
    drain_kv_events as drain_kv_events,
)
from benchmarks.kvcrbench.kvcrbench.routers.mockrouter.residency import (
    select_host_only_candidate as select_host_only_candidate,
)
from benchmarks.kvcrbench.kvcrbench.routers.mockrouter.residency import (
    wait_for_host_only_prompt as wait_for_host_only_prompt,
)
from benchmarks.kvcrbench.kvcrbench.routers.mockrouter.response import (
    validate_generation_response as _validate_generation_response,
)
from benchmarks.kvcrbench.kvcrbench.routers.mockrouter.response import (
    validate_generation_response as validate_generation_response,
)
from benchmarks.kvcrbench.kvcrbench.routers.mockrouter.worker import (
    MockRouterWorker as MockRouterWorker,
)
from benchmarks.kvcrbench.kvcrbench.routers.mockrouter.worker import (
    make_worker_command as make_worker_command,
)
from benchmarks.kvcrbench.kvcrbench.routers.mockrouter.worker import (
    make_worker_environment as make_worker_environment,
)
from benchmarks.kvcrbench.kvcrbench.routers.mockrouter.worker import (
    start_logged_process as start_logged_process,
)
from benchmarks.kvcrbench.kvcrbench.routers.mockrouter.worker import (
    start_mockrouter_worker as start_mockrouter_worker,
)
from benchmarks.kvcrbench.kvcrbench.routers.mockrouter.worker import (
    wait_for_agent as wait_for_agent,
)
from benchmarks.kvcrbench.kvcrbench.transfer.evidence import (
    TransferEvidence,
    parse_probe_records,
    validate_transfer_evidence,
)
from benchmarks.kvcrbench.kvcrbench.transfer.failures import (
    TransferExecutionFailure,
    failed_transfer_metric,
)
from benchmarks.kvcrbench.kvcrbench.transfer.operations import (
    wait_for_operation,
)
from benchmarks.kvcrbench.kvcrbench.transfer.timing import extract_transfer_timing

RouterlessHarnessConfig = MockRouterHarnessConfig
RouterlessHarnessFailure = MockRouterHarnessFailure
RouterlessWorker = MockRouterWorker
start_routerless_worker = start_mockrouter_worker

__all__ = (
    "AgentClient",
    "BENCHMARK_MODULE_DIR",
    "FILL_PROMPTS",
    "KVEventSubscriber",
    "MockRouterHarnessConfig",
    "MockRouterHarnessFailure",
    "MockRouterWorker",
    "RouterlessHarnessConfig",
    "RouterlessHarnessFailure",
    "RouterlessWorker",
    "TransferEvidence",
    "TransferExecutionFailure",
    "_drain_kv_events",
    "_validate_generation_response",
    "close_all",
    "drain_kv_events",
    "eviction_prompt_token_ids",
    "extract_transfer_timing",
    "failed_transfer_metric",
    "make_router_hint",
    "make_worker_command",
    "make_worker_environment",
    "parse_probe_records",
    "select_host_only_candidate",
    "start_logged_process",
    "start_mockrouter_worker",
    "start_routerless_worker",
    "tokenize_fill_prompts",
    "validate_runtime_checkout",
    "validate_generation_response",
    "validate_transfer_evidence",
    "wait_for_agent",
    "wait_for_host_only_prompt",
    "wait_for_operation",
)
