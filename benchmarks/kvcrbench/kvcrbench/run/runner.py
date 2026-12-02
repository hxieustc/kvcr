# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

from collections.abc import Callable, Sequence

from benchmarks.kvcrbench.kvcrbench.artifacts import RunArtifacts
from benchmarks.kvcrbench.kvcrbench.artifacts.results import (
    finalize_result_artifacts,
)
from benchmarks.kvcrbench.kvcrbench.artifacts.run import (
    CloseErrorCapture as _CloseErrorCapture,
)
from benchmarks.kvcrbench.kvcrbench.artifacts.run import (
    fatal_worker_log_lines,
    mark_raw_io_failure,
    write_run_metadata,
)
from benchmarks.kvcrbench.kvcrbench.artifacts.run import (
    write_failure_artifact as _run_write_failure_artifact,
)
from benchmarks.kvcrbench.kvcrbench.config import KVCRBenchConfig
from benchmarks.kvcrbench.kvcrbench.metrics import (
    RequestMetrics,
    TransferMetrics,
)
from benchmarks.kvcrbench.kvcrbench.reporting import derive_cache_capacity
from benchmarks.kvcrbench.kvcrbench.routers.dynamo.execution_router import (
    DynamoExecutionRouter as _NativeDynamoExecutionRouter,
)
from benchmarks.kvcrbench.kvcrbench.run.driver import run_with_lifecycle
from benchmarks.kvcrbench.kvcrbench.run.events import (
    write_run_end,
    write_run_start,
)
from benchmarks.kvcrbench.kvcrbench.run.execution import (
    ExecutionResult,
    ExecutionRouter,
    PreparedRequest,
)
from benchmarks.kvcrbench.kvcrbench.run.failures import (
    append_summary_failure,
    request_failure_summary,
)
from benchmarks.kvcrbench.kvcrbench.run.lifecycle import (
    RunEventLifecycle as _BaseRunEventLifecycle,
)
from benchmarks.kvcrbench.kvcrbench.run.measurements import (
    failed_request_metrics,
    metrics_for_execution,
)
from benchmarks.kvcrbench.kvcrbench.run.persistent import (
    run_persistent_benchmark_body,
)
from benchmarks.kvcrbench.kvcrbench.run.progress import (
    ProgressReporter,
)
from benchmarks.kvcrbench.kvcrbench.run.raw_io import (
    build_raw_io_failure_record as _build_raw_io_failure_record,
)
from benchmarks.kvcrbench.kvcrbench.run.raw_io import (
    decode_token_ids as _decode_token_ids,
)
from benchmarks.kvcrbench.kvcrbench.run.raw_io import (
    failed_persistent_raw_io_record,
)
from benchmarks.kvcrbench.kvcrbench.run.raw_io import (
    persistent_raw_io_record as _persistent_raw_io_record,
)
from benchmarks.kvcrbench.kvcrbench.run.raw_io import (
    raw_io_record as _raw_io_record,
)
from benchmarks.kvcrbench.kvcrbench.run.recovery import (
    recover_run_failure as _run_recover_run_failure,
)
from benchmarks.kvcrbench.kvcrbench.run.scenario import ScenarioRequest
from benchmarks.kvcrbench.kvcrbench.run.smoke import run_smoke_benchmark_body
from benchmarks.kvcrbench.kvcrbench.run.state import (
    RunResult,
)
from benchmarks.kvcrbench.kvcrbench.run.state import (
    RunState as _RunState,
)
from benchmarks.kvcrbench.kvcrbench.run.traces import (
    execution_trace_record,
)
from benchmarks.kvcrbench.kvcrbench.run.traces import (
    persistent_trace_record as _run_persistent_trace_record,
)
from benchmarks.kvcrbench.kvcrbench.run.validation import validate_execution
from benchmarks.kvcrbench.kvcrbench.run.workload import (
    NormalizedRequest,
    request_with_prompt,
)
from benchmarks.kvcrbench.kvcrbench.transfer.failures import (
    TransferExecutionFailure as TransferExecutionFailure,
)


class RunEventLifecycle(_BaseRunEventLifecycle):
    def __init__(
        self,
        artifacts: RunArtifacts,
        reporter: ProgressReporter,
    ) -> None:
        super().__init__(
            artifacts,
            reporter,
            write_start=write_run_start,
            write_end=write_run_end,
        )


class DynamoExecutionRouter(_NativeDynamoExecutionRouter):
    pass


def run_benchmark(
    config: KVCRBenchConfig,
    *,
    requests: Sequence[NormalizedRequest],
    artifacts: RunArtifacts,
    router: ExecutionRouter,
    progress: ProgressReporter | None = None,
    hardware: dict[str, object] | None = None,
    lifecycle: RunEventLifecycle | None = None,
) -> RunResult:
    return run_with_lifecycle(
        config,
        requests=requests,
        artifacts=artifacts,
        router=router,
        progress=progress,
        hardware=hardware,
        lifecycle=lifecycle,
        body=_run_benchmark_body,
        recover=_recover_run_failure,
        lifecycle_factory=RunEventLifecycle,
    )


def _run_benchmark_body(
    config: KVCRBenchConfig,
    *,
    requests: Sequence[NormalizedRequest],
    artifacts: RunArtifacts,
    router: ExecutionRouter,
    reporter: ProgressReporter,
    hardware: dict[str, object] | None,
    state: _RunState,
    finalize_artifacts: bool,
) -> RunResult:
    if (
        requests
        and isinstance(requests[0], ScenarioRequest)
        and all(
            hasattr(router, name)
            for name in ("start", "prepare", "validate_prepared_batch")
        )
    ):
        return _run_persistent_benchmark_body(
            config,
            requests=requests,
            artifacts=artifacts,
            router=router,
            reporter=reporter,
            hardware=hardware,
            state=state,
            finalize_artifacts=finalize_artifacts,
        )
    return run_smoke_benchmark_body(
        config,
        requests=requests,
        artifacts=artifacts,
        router=router,
        reporter=reporter,
        hardware=hardware,
        state=state,
        finalize_artifacts=finalize_artifacts,
        write_metadata=write_run_metadata,
        close_error_capture=_CloseErrorCapture,
        request_with_prompt_fn=_request_with_prompt,
        validate_execution_fn=_validate_execution,
        metrics_fn=_metrics,
        execution_trace_record_fn=execution_trace_record,
        raw_io_record_fn=_raw_io_record,
        raw_io_failure_record=build_raw_io_failure_record,
        write_failure_artifact_fn=_write_failure_artifact,
        failure_summary=_failure_summary,
        append_failure=_append_summary_failure,
        fatal_worker_log_lines_fn=fatal_worker_log_lines,
        mark_raw_io_failure_fn=mark_raw_io_failure,
        derive_cache_capacity_fn=derive_cache_capacity,
        finalize_results=finalize_result_artifacts,
    )


def _run_persistent_benchmark_body(
    config: KVCRBenchConfig,
    *,
    requests: Sequence[NormalizedRequest],
    artifacts: RunArtifacts,
    router: ExecutionRouter,
    reporter: ProgressReporter,
    hardware: dict[str, object] | None,
    state: _RunState,
    finalize_artifacts: bool,
) -> RunResult:
    return run_persistent_benchmark_body(
        config,
        requests=requests,
        artifacts=artifacts,
        router=router,
        reporter=reporter,
        hardware=hardware,
        state=state,
        finalize_artifacts=finalize_artifacts,
        write_metadata=write_run_metadata,
        close_error_capture=_CloseErrorCapture,
        request_with_prompt_fn=_request_with_prompt,
        validate_execution_fn=_validate_execution,
        persistent_trace_record_fn=_persistent_trace_record,
        persistent_raw_io_record_fn=_persistent_raw_io_record,
        failed_persistent_raw_io_record_fn=failed_persistent_raw_io_record,
        metrics_fn=_metrics,
        failed_request_metrics_fn=_failed_request_metrics,
        append_failure=_append_summary_failure,
        fatal_worker_log_lines_fn=fatal_worker_log_lines,
        derive_cache_capacity_fn=derive_cache_capacity,
        finalize_results=finalize_result_artifacts,
    )


def _persistent_trace_record(
    prepared: PreparedRequest,
    execution: ExecutionResult,
    phase: str,
) -> dict[str, object]:
    return _run_persistent_trace_record(prepared, execution, phase)


def _recover_run_failure(
    config: KVCRBenchConfig,
    requests: Sequence[NormalizedRequest],
    artifacts: RunArtifacts,
    router: ExecutionRouter,
    reporter: ProgressReporter,
    error: BaseException,
    exit_code: int,
    state: _RunState,
    *,
    finalize_artifacts: bool,
) -> RunResult:
    return _run_recover_run_failure(
        config,
        requests,
        artifacts,
        router,
        reporter,
        error,
        exit_code,
        state,
        finalize_artifacts=finalize_artifacts,
        failure_summary=_failure_summary,
        append_failure=_append_summary_failure,
        raw_io_failure_record=build_raw_io_failure_record,
        finalize_results=finalize_result_artifacts,
    )


def _write_failure_artifact(
    summary: dict[str, object],
    label: str,
    write: Callable[[dict[str, object]], None],
    record: dict[str, object],
    reporter: ProgressReporter,
) -> bool:
    return _run_write_failure_artifact(summary, label, write, record, reporter)


def _append_summary_failure(
    summary: dict[str, object],
    message: str,
) -> None:
    append_summary_failure(summary, message)


run_benchmark = run_benchmark


def build_raw_io_failure_record(
    config: KVCRBenchConfig,
    request: NormalizedRequest | None,
    execution: ExecutionResult | None,
    failure_stage: str,
) -> dict[str, object]:
    return _build_raw_io_failure_record(
        config,
        request,
        execution,
        failure_stage,
        decode_token_ids=_decode_token_ids,
    )


def _validate_execution(
    request: NormalizedRequest,
    execution: ExecutionResult,
    *,
    strict_scenario: bool = False,
) -> None:
    validate_execution(request, execution, strict_scenario=strict_scenario)


def _request_with_prompt(
    request: NormalizedRequest,
    prompt_token_ids: tuple[int, ...],
    block_size: int,
) -> NormalizedRequest:
    return request_with_prompt(request, prompt_token_ids, block_size=block_size)


def _metrics(
    request: NormalizedRequest,
    execution: ExecutionResult,
) -> tuple[RequestMetrics, TransferMetrics | None]:
    return metrics_for_execution(request, execution)


def _failed_request_metrics(
    prepared: PreparedRequest,
    transfer: TransferMetrics | None,
) -> RequestMetrics:
    return failed_request_metrics(prepared, transfer)


def _failure_summary(
    config: KVCRBenchConfig,
    request: NormalizedRequest | None,
    error: BaseException,
) -> dict[str, object]:
    return request_failure_summary(config, request, error)
