# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import threading
from collections.abc import Sequence
from typing import Any

from benchmarks.kvcrbench.kvcrbench.config import KVCRBenchConfig
from benchmarks.kvcrbench.kvcrbench.routers.common.errors import close_all
from benchmarks.kvcrbench.kvcrbench.routers.common.prompts import (
    FILL_PROMPTS,
    eviction_prompt_token_ids,
    tokenize_fill_prompts,
)
from benchmarks.kvcrbench.kvcrbench.routers.common.runtime import (
    validate_runtime_checkout,
)
from benchmarks.kvcrbench.kvcrbench.routers.mockrouter.client import AgentClient
from benchmarks.kvcrbench.kvcrbench.routers.mockrouter.config import (
    BENCHMARK_MODULE_DIR,
    MockRouterHarnessConfig,
)
from benchmarks.kvcrbench.kvcrbench.routers.mockrouter.dependencies import (
    MockRouterDependencies,
    default_mockrouter_dependencies,
)
from benchmarks.kvcrbench.kvcrbench.routers.mockrouter.errors import (
    MockRouterHarnessFailure,
)
from benchmarks.kvcrbench.kvcrbench.routers.mockrouter.events import (
    KVEventSubscriber,
)
from benchmarks.kvcrbench.kvcrbench.routers.mockrouter.legacy_execution import (
    MockRouterLegacyExecutionContext,
    execute_legacy_request,
)
from benchmarks.kvcrbench.kvcrbench.routers.mockrouter.plan import make_router_hint
from benchmarks.kvcrbench.kvcrbench.routers.mockrouter.preparation import (
    MockRouterPreparationContext,
    prepare_request,
    validate_prepared_batch,
)
from benchmarks.kvcrbench.kvcrbench.routers.mockrouter.prepared_execution import (
    MockRouterPreparedExecutionContext,
    execute_prepared_request,
)
from benchmarks.kvcrbench.kvcrbench.routers.mockrouter.residency import (
    drain_kv_events as _drain_kv_events,
)
from benchmarks.kvcrbench.kvcrbench.routers.mockrouter.residency import (
    select_host_only_candidate,
    wait_for_host_only_prompt,
)
from benchmarks.kvcrbench.kvcrbench.routers.mockrouter.response import (
    validate_generation_response as _validate_generation_response,
)
from benchmarks.kvcrbench.kvcrbench.routers.mockrouter.worker import (
    MockRouterWorker,
    make_worker_command,
    make_worker_environment,
    start_logged_process,
    start_mockrouter_worker,
    wait_for_agent,
)
from benchmarks.kvcrbench.kvcrbench.run.execution import (
    ExecutionResult,
    PreparedRequest,
)
from benchmarks.kvcrbench.kvcrbench.run.progress import (
    NullProgressReporter,
    ProgressReporter,
)
from benchmarks.kvcrbench.kvcrbench.run.scenario import ScenarioRequest
from benchmarks.kvcrbench.kvcrbench.run.workload import NormalizedRequest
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


class MockRouterExecutionRouter:
    def __init__(
        self,
        config: KVCRBenchConfig,
        artifacts: Any,
        *,
        verbosity: int = 0,
        progress: ProgressReporter | None = None,
        deps: MockRouterDependencies | None = None,
    ) -> None:
        self.deps = deps or default_mockrouter_dependencies()
        self.benchmark_config = config
        self.config = self.deps.harness_config_from_benchmark(
            config, artifacts.workers_dir
        )
        self.resources: list[Any] = []
        self.workers: dict[int, MockRouterWorker] = {}
        self.events: dict[int, KVEventSubscriber] = {}
        self.event_locks = {
            worker_id: threading.Lock()
            for worker_id in range(len(self.config.gpu_indices))
        }
        self.verbosity = verbosity
        self.progress = progress or NullProgressReporter()
        self._started = False
        self._start_failed = False
        self._closed = False
        self._health_probe_index = 0

    def start(self) -> None:
        if self._closed:
            raise MockRouterHarnessFailure("mockrouter router is closed")
        if self._start_failed:
            raise MockRouterHarnessFailure(
                "mockrouter router startup previously failed"
            )
        if self._started:
            return
        try:
            for worker_id in range(len(self.config.gpu_indices)):
                subscriber = self.deps.kv_event_subscriber_cls(
                    f"tcp://127.0.0.1:{self.config.kv_event_ports[worker_id]}"
                )
                self.events[worker_id] = subscriber
                self.resources.append(subscriber)
            for worker_id in range(len(self.config.gpu_indices)):
                self.progress.milestone(
                    "worker-startup",
                    f"starting worker {worker_id}",
                    worker_id=worker_id,
                )
                worker = self.deps.start_worker(
                    self.config,
                    worker_id,
                    f"worker-{worker_id}",
                    verbose=self.verbosity >= 1,
                )
                self.workers[worker_id] = worker
                self.resources.append(worker)
                self.deps.wait_for_agent(worker)
                self.progress.milestone(
                    "worker-startup",
                    f"worker {worker_id} ready",
                    worker_id=worker_id,
                )
        except BaseException:
            self._start_failed = True
            raise
        self._started = True

    def prepare(self, request: ScenarioRequest) -> PreparedRequest:
        self.start()
        return prepare_request(self._preparation_context(), request)

    def validate_prepared_batch(
        self,
        prepared: Sequence[PreparedRequest],
    ) -> None:
        validate_prepared_batch(self._preparation_context(), prepared)

    def _preparation_context(self) -> MockRouterPreparationContext:
        return MockRouterPreparationContext(
            config=self.config,
            benchmark_config=self.benchmark_config,
            workers=self.workers,
            events=self.events,
            deps=self.deps,
        )

    def execute(
        self,
        request: PreparedRequest | NormalizedRequest,
    ) -> ExecutionResult:
        if isinstance(request, PreparedRequest):
            return self._execute_prepared(request)
        return self._execute_legacy(request)

    def _execute_prepared(
        self,
        prepared: PreparedRequest,
    ) -> ExecutionResult:
        self.start()
        return execute_prepared_request(
            MockRouterPreparedExecutionContext(
                config=self.config,
                workers=self.workers,
                events=self.events,
                event_locks=self.event_locks,
                deps=self.deps,
            ),
            prepared,
        )

    def _execute_legacy(self, request: NormalizedRequest) -> ExecutionResult:
        return execute_legacy_request(
            MockRouterLegacyExecutionContext(
                config=self.config,
                deps=self.deps,
                resources=self.resources,
                progress=self.progress,
                verbosity=self.verbosity,
            ),
            request,
        )

    def is_healthy(self) -> bool:
        if not self._started or self._start_failed or self._closed:
            return False
        for worker_id, worker in self.workers.items():
            if worker.process.poll() is not None:
                return False
            try:
                self._health_probe_index += 1
                worker.client.request(
                    "health",
                    f"health-worker-{worker_id}-{self._health_probe_index}",
                )
            except BaseException:
                return False
        return True

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        resources, self.resources = self.resources, []
        try:
            self.deps.close_all(resources)
        finally:
            self.workers.clear()
            self.events.clear()
            self._started = False


RouterlessHarnessConfig = MockRouterHarnessConfig
RouterlessHarnessFailure = MockRouterHarnessFailure
RouterlessWorker = MockRouterWorker
start_routerless_worker = start_mockrouter_worker

__all__ = (
    "AgentClient",
    "BENCHMARK_MODULE_DIR",
    "FILL_PROMPTS",
    "KVEventSubscriber",
    "MockRouterDependencies",
    "MockRouterExecutionRouter",
    "MockRouterHarnessConfig",
    "MockRouterHarnessFailure",
    "MockRouterLegacyExecutionContext",
    "MockRouterPreparedExecutionContext",
    "MockRouterPreparationContext",
    "MockRouterWorker",
    "RouterlessHarnessConfig",
    "RouterlessHarnessFailure",
    "RouterlessWorker",
    "TransferEvidence",
    "TransferExecutionFailure",
    "_drain_kv_events",
    "_validate_generation_response",
    "close_all",
    "default_mockrouter_dependencies",
    "eviction_prompt_token_ids",
    "extract_transfer_timing",
    "failed_transfer_metric",
    "execute_prepared_request",
    "execute_legacy_request",
    "make_router_hint",
    "make_worker_command",
    "make_worker_environment",
    "parse_probe_records",
    "prepare_request",
    "select_host_only_candidate",
    "start_logged_process",
    "start_mockrouter_worker",
    "start_routerless_worker",
    "tokenize_fill_prompts",
    "validate_runtime_checkout",
    "validate_transfer_evidence",
    "validate_prepared_batch",
    "wait_for_agent",
    "wait_for_host_only_prompt",
    "wait_for_operation",
)
