# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor

from benchmarks.kvccbench.kvccbench.artifacts import RunArtifacts
from benchmarks.kvccbench.kvccbench.artifacts.results import (
    finalize_result_artifacts,
)
from benchmarks.kvccbench.kvccbench.artifacts.run import (
    CloseErrorCapture,
    fatal_worker_log_lines,
    write_run_metadata,
)
from benchmarks.kvccbench.kvccbench.config import KVCCBenchConfig
from benchmarks.kvccbench.kvccbench.metrics import (
    RequestMetrics,
    TransferMetrics,
    summarize,
)
from benchmarks.kvccbench.kvccbench.reporting import derive_cache_capacity
from benchmarks.kvccbench.kvccbench.routers.common.errors import HarnessFailure
from benchmarks.kvccbench.kvccbench.run.assignment import assignment_profile_record
from benchmarks.kvccbench.kvccbench.run.execution import (
    ExecutionResult,
    ExecutionRouter,
    PreparedRequest,
)
from benchmarks.kvccbench.kvccbench.run.failures import append_summary_failure
from benchmarks.kvccbench.kvccbench.run.measurements import (
    failed_request_metrics,
    metrics_for_execution,
)
from benchmarks.kvccbench.kvccbench.run.progress import ProgressReporter
from benchmarks.kvccbench.kvccbench.run.raw_io import (
    failed_persistent_raw_io_record,
    persistent_raw_io_record,
)
from benchmarks.kvccbench.kvccbench.run.scenario import ScenarioRequest
from benchmarks.kvccbench.kvccbench.run.state import RunResult, RunState
from benchmarks.kvccbench.kvccbench.run.traces import persistent_trace_record
from benchmarks.kvccbench.kvccbench.run.validation import validate_execution
from benchmarks.kvccbench.kvccbench.run.workload import (
    NormalizedRequest,
    request_with_prompt,
)
from benchmarks.kvccbench.kvccbench.transfer.failures import TransferExecutionFailure

RequestWithPrompt = Callable[
    [NormalizedRequest, tuple[int, ...], int],
    NormalizedRequest,
]
ValidateExecution = Callable[..., None]
MetricsForExecution = Callable[
    [NormalizedRequest, ExecutionResult],
    tuple[RequestMetrics, TransferMetrics | None],
]
FailedRequestMetrics = Callable[
    [PreparedRequest, TransferMetrics | None],
    RequestMetrics,
]


def run_persistent_benchmark_body(
    config: KVCCBenchConfig,
    *,
    requests: Sequence[NormalizedRequest],
    artifacts: RunArtifacts,
    router: ExecutionRouter,
    reporter: ProgressReporter,
    hardware: dict[str, object] | None,
    state: RunState,
    finalize_artifacts: bool,
    write_metadata: Callable[..., None] = write_run_metadata,
    close_error_capture: type[CloseErrorCapture] = CloseErrorCapture,
    request_with_prompt_fn: RequestWithPrompt = request_with_prompt,
    validate_execution_fn: ValidateExecution = validate_execution,
    persistent_trace_record_fn: Callable[
        [PreparedRequest, ExecutionResult, str], dict[str, object]
    ] = persistent_trace_record,
    persistent_raw_io_record_fn: Callable[
        [PreparedRequest, ExecutionResult, str], dict[str, object]
    ] = persistent_raw_io_record,
    failed_persistent_raw_io_record_fn: Callable[
        [KVCCBenchConfig, PreparedRequest, RequestMetrics, str], dict[str, object]
    ] = failed_persistent_raw_io_record,
    metrics_fn: MetricsForExecution = metrics_for_execution,
    failed_request_metrics_fn: FailedRequestMetrics = failed_request_metrics,
    append_failure: Callable[[dict[str, object], str], None] = append_summary_failure,
    fatal_worker_log_lines_fn: Callable[[object], list[str]] = fatal_worker_log_lines,
    derive_cache_capacity_fn: Callable[..., dict[str, object]] = derive_cache_capacity,
    finalize_results: Callable[..., object] = finalize_result_artifacts,
) -> RunResult:
    write_metadata(config, artifacts, hardware=hardware)
    scenario_requests = tuple(
        request for request in requests if isinstance(request, ScenarioRequest)
    )
    if len(scenario_requests) != len(requests):
        raise ValueError("persistent runs require scenario requests")
    request_metrics: list[RequestMetrics] = []
    transfer_metrics: list[TransferMetrics] = []
    failures: list[str] = []
    warmups_completed = 0
    preparation_time_ns = 0
    online_execution_time_ns = 0
    scenario_start_ns: int | None = None
    scenario_end_ns: int | None = None
    assignment_profile: dict[str, object] | None = None
    close_errors: list[BaseException] = []
    router_close_error: BaseException | None = None
    with (
        close_error_capture(
            artifacts.open_normalized_workload(), close_errors
        ) as workload,
        close_error_capture(artifacts.open_execution_trace(), close_errors) as trace,
        close_error_capture(artifacts.open_raw_io(), close_errors) as raw_io,
    ):
        try:
            router.start()
            for phase in ("warmup", "measured"):
                phase_requests = tuple(
                    request
                    for request in scenario_requests
                    if request.schedule.phase == phase
                )
                if not phase_requests:
                    continue
                batch_size = config.workload.preparation_batch_size
                batches = tuple(
                    phase_requests[start : start + batch_size]
                    for start in range(0, len(phase_requests), batch_size)
                )
                completed = 0
                for batch_index, batch in enumerate(batches, 1):
                    stage = "warmup" if phase == "warmup" else "measurement"
                    reporter.milestone(
                        stage,
                        f"preparing batch {batch_index}/{len(batches)}",
                    )
                    preparation_started = time.monotonic_ns()
                    if phase == "measured" and scenario_start_ns is None:
                        scenario_start_ns = preparation_started
                    prepared = tuple(router.prepare(request) for request in batch)
                    if phase == "measured" and assignment_profile is None:
                        for item in prepared:
                            profile = assignment_profile_record(
                                item,
                                block_size=config.model.block_size,
                            )
                            if profile["enabled"]:
                                assignment_profile = profile
                                break
                    router.validate_prepared_batch(prepared)
                    if phase == "measured":
                        preparation_time_ns += time.monotonic_ns() - preparation_started
                    execution_started = time.monotonic_ns()
                    failed_metrics: dict[str, RequestMetrics] = {}
                    failed_transfer_metrics: dict[str, TransferMetrics] = {}
                    with ThreadPoolExecutor(
                        max_workers=config.workload.concurrency
                    ) as executor:
                        futures = tuple(
                            executor.submit(router.execute, item) for item in prepared
                        )
                        executions: list[ExecutionResult | None] = []
                        for item, future in zip(prepared, futures, strict=True):
                            try:
                                executions.append(future.result())
                            except KeyboardInterrupt:
                                raise
                            except Exception as error:
                                if phase == "warmup":
                                    raise
                                executions.append(None)
                                transfer = (
                                    error.transfer_metric
                                    if isinstance(error, TransferExecutionFailure)
                                    else None
                                )
                                failed_metrics[item.request_id] = (
                                    failed_request_metrics_fn(item, transfer)
                                )
                                if transfer is not None:
                                    failed_transfer_metrics[item.request_id] = transfer
                                failures.append(f"request={item.request_id}: {error}")
                                raw_io.write(
                                    failed_persistent_raw_io_record_fn(
                                        config,
                                        item,
                                        failed_metrics[item.request_id],
                                        phase,
                                    )
                                )
                                if not router.is_healthy():
                                    raise HarnessFailure(
                                        "worker pool became unhealthy after "
                                        f"request {item.request_id}"
                                    ) from error
                    if phase == "measured":
                        online_execution_time_ns += (
                            time.monotonic_ns() - execution_started
                        )
                        scenario_end_ns = time.monotonic_ns()
                    for item, execution in zip(prepared, executions, strict=True):
                        if execution is None:
                            metric = failed_metrics[item.request_id]
                            artifacts.append_request_metric(metric.to_csv_row())
                            request_metrics.append(metric)
                            transfer = failed_transfer_metrics.get(item.request_id)
                            if transfer is not None:
                                artifacts.append_transfer_metric(transfer.to_csv_row())
                                transfer_metrics.append(transfer)
                            continue
                        actual_request = request_with_prompt_fn(
                            item.scenario,
                            execution.prompt_token_ids,
                            config.model.block_size,
                        )
                        workload_record = actual_request.to_dict()
                        workload_record["phase"] = phase
                        workload_record["source_worker_id"] = item.source_worker_id
                        workload_record["target_worker_id"] = item.target_worker_id
                        workload.write(workload_record)
                        validate_execution_fn(
                            actual_request,
                            execution,
                            strict_scenario=True,
                        )
                        trace.write(persistent_trace_record_fn(item, execution, phase))
                        raw_io.write(
                            persistent_raw_io_record_fn(item, execution, phase)
                        )
                        completed += 1
                        if phase == "warmup":
                            warmups_completed += 1
                            continue
                        metric, transfer = metrics_fn(actual_request, execution)
                        artifacts.append_request_metric(metric.to_csv_row())
                        request_metrics.append(metric)
                        if transfer is not None:
                            artifacts.append_transfer_metric(transfer.to_csv_row())
                            transfer_metrics.append(transfer)
                    reporter.milestone(
                        stage,
                        f"completed {completed}/{len(phase_requests)}",
                    )
        finally:
            reporter.milestone("cleanup", "shutting down workers")
            state.router_close_attempted = True
            try:
                router.close()
            except BaseException as error:
                router_close_error = error
            else:
                reporter.milestone("cleanup", "complete")

    summary = summarize(
        tuple(request_metrics),
        tuple(transfer_metrics),
        requested_remote_ratio=config.workload.remote_g2_ratio,
        expected_request_count=config.workload.num_requests,
        expected_output_tokens=(config.workload.num_requests * config.workload.osl),
        online_execution_time_ns=online_execution_time_ns,
        preparation_time_ns=preparation_time_ns,
        scenario_time_ns=(
            scenario_end_ns - scenario_start_ns
            if scenario_start_ns is not None and scenario_end_ns is not None
            else None
        ),
    )
    summary["run_outcome"]["warmups"] = {
        "expected": config.workload.warmup_requests,
        "completed": warmups_completed,
    }
    if assignment_profile is not None:
        summary["assignment_profile"] = assignment_profile
    for failure in failures:
        append_failure(summary, failure)
    exit_code = 0 if summary["correctness"]["passed"] else 2
    for error in close_errors:
        label = (
            "NDJSON artifact close: interrupted"
            if isinstance(error, KeyboardInterrupt)
            else f"NDJSON artifact close: {error}"
        )
        append_failure(summary, label)
        exit_code = 130 if isinstance(error, KeyboardInterrupt) else 2
    if router_close_error is not None:
        label = (
            "cleanup: interrupted"
            if isinstance(router_close_error, KeyboardInterrupt)
            else f"cleanup: {router_close_error}"
        )
        append_failure(summary, label)
        exit_code = 130 if isinstance(router_close_error, KeyboardInterrupt) else 2
    fatal_lines = fatal_worker_log_lines_fn(artifacts.workers_dir)
    for line in fatal_lines:
        append_failure(summary, line)
        exit_code = 2
    summary["cache_capacity"] = derive_cache_capacity_fn(
        config,
        tuple(transfer_metrics),
        configured_g1_blocks=config.cache.num_gpu_blocks_override,
    )
    if finalize_artifacts:
        exit_code = finalize_results(
            artifacts,
            summary,
            tuple(transfer_metrics),
            reporter,
            exit_code,
        ).status
    return RunResult(
        exit_code,
        artifacts.run_dir,
        summary,
        tuple(request_metrics),
        tuple(transfer_metrics),
    )
