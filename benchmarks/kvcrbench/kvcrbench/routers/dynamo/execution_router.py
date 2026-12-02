# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

from collections.abc import Sequence

from benchmarks.kvcrbench.kvcrbench.artifacts import RunArtifacts
from benchmarks.kvcrbench.kvcrbench.config import KVCRBenchConfig
from benchmarks.kvcrbench.kvcrbench.routers.common.errors import HarnessFailure
from benchmarks.kvcrbench.kvcrbench.routers.dynamo.dependencies import (
    DynamoRouterDependencies,
    default_dynamo_router_dependencies,
)
from benchmarks.kvcrbench.kvcrbench.routers.dynamo.legacy_execution import (
    DynamoLegacyExecutionContext,
    execute_legacy_dynamo_request,
)
from benchmarks.kvcrbench.kvcrbench.routers.dynamo.lifecycle import (
    DynamoStartupContext,
    close_persistent_dynamo_router,
    is_persistent_dynamo_router_healthy,
    start_persistent_dynamo_router,
)
from benchmarks.kvcrbench.kvcrbench.routers.dynamo.preparation import (
    DynamoPreparationContext,
    prepare_dynamo_request,
    validate_dynamo_prepared_batch,
)
from benchmarks.kvcrbench.kvcrbench.routers.dynamo.prepared_execution import (
    DynamoPreparedExecutionContext,
    execute_prepared_dynamo_request,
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


class DynamoExecutionRouter:
    def __init__(
        self,
        config: KVCRBenchConfig,
        artifacts: RunArtifacts,
        *,
        verbosity: int = 0,
        progress: ProgressReporter | None = None,
        deps: DynamoRouterDependencies | None = None,
    ) -> None:
        self.deps = deps or default_dynamo_router_dependencies()
        self.benchmark_config = config
        self.config = self.deps.harness_config_from_benchmark(
            config, artifacts.workers_dir
        )
        self.environment = self.deps.environment_cls(
            artifacts.workers_dir / "discovery"
        )
        self.resources: list[object] = []
        self.router: object | None = None
        self.worker_processes: dict[int, object] = {}
        self.router_worker_ids: dict[int, int] = {}
        self.cache_control_worker_ids: dict[int, int] = {}
        self.verbosity = verbosity
        self.progress = progress or NullProgressReporter()
        self._started = False
        self._start_failed = False
        self._closed = False

    def start(self) -> None:
        if self._closed:
            raise HarnessFailure("Dynamo router is closed")
        if self._start_failed:
            raise HarnessFailure("Dynamo router startup previously failed")
        if self._started:
            return
        try:
            self.router = start_persistent_dynamo_router(self._startup_context())
        except BaseException:
            self._start_failed = True
            raise
        self._started = True

    def prepare(self, request: ScenarioRequest) -> PreparedRequest:
        self.start()
        return prepare_dynamo_request(
            self._preparation_context(),
            request,
        )

    def validate_prepared_batch(
        self,
        prepared: Sequence[PreparedRequest],
    ) -> None:
        validate_dynamo_prepared_batch(
            self._preparation_context(),
            prepared,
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
        return execute_prepared_dynamo_request(
            self._prepared_execution_context(),
            prepared,
        )

    def _execute_legacy(self, request: NormalizedRequest) -> ExecutionResult:
        return execute_legacy_dynamo_request(
            self._legacy_execution_context(),
            request,
        )

    def _startup_context(self) -> DynamoStartupContext:
        return DynamoStartupContext(
            config=self.config,
            environment=self.environment,
            resources=self.resources,
            worker_processes=self.worker_processes,
            router_worker_ids=self.router_worker_ids,
            cache_control_worker_ids=self.cache_control_worker_ids,
            deps=self.deps,
            progress=self.progress,
            verbosity=self.verbosity,
        )

    def _preparation_context(self) -> DynamoPreparationContext:
        return DynamoPreparationContext(
            config=self.config,
            benchmark_config=self.benchmark_config,
            router=self._require_router(),
            router_worker_ids=self.router_worker_ids,
            cache_control_worker_ids=self.cache_control_worker_ids,
            deps=self.deps,
        )

    def _prepared_execution_context(self) -> DynamoPreparedExecutionContext:
        return DynamoPreparedExecutionContext(
            config=self.config,
            router=self._require_router(),
            worker_processes=self.worker_processes,
            router_worker_ids=self.router_worker_ids,
            deps=self.deps,
        )

    def _legacy_execution_context(self) -> DynamoLegacyExecutionContext:
        return DynamoLegacyExecutionContext(
            config=self.config,
            environment=self.environment,
            deps=self.deps,
            resources=self.resources,
            progress=self.progress,
            verbosity=self.verbosity,
        )

    def _require_router(self) -> object:
        if self.router is None:
            raise HarnessFailure("Dynamo router is not started")
        return self.router

    def is_healthy(self) -> bool:
        return is_persistent_dynamo_router_healthy(
            started=self._started,
            start_failed=self._start_failed,
            closed=self._closed,
            router=self.router,
            worker_processes=self.worker_processes,
            router_worker_ids=self.router_worker_ids,
            deps=self.deps,
        )

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        resources, self.resources = self.resources, []
        try:
            close_persistent_dynamo_router(
                resources=resources,
                worker_processes=self.worker_processes,
                router_worker_ids=self.router_worker_ids,
                cache_control_worker_ids=self.cache_control_worker_ids,
                close_all=self.deps.close_all,
            )
        finally:
            self.router = None
            self._started = False


__all__ = (
    "DynamoRouterDependencies",
    "DynamoExecutionRouter",
    "default_dynamo_router_dependencies",
)
