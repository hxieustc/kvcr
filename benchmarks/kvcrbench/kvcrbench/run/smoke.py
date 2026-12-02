# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

from collections.abc import Callable, Sequence

from benchmarks.kvcrbench.kvcrbench.artifacts import RunArtifacts
from benchmarks.kvcrbench.kvcrbench.artifacts.results import (
    finalize_result_artifacts,
)
from benchmarks.kvcrbench.kvcrbench.artifacts.run import (
    CloseErrorCapture,
    fatal_worker_log_lines,
    mark_raw_io_failure,
    write_failure_artifact,
    write_run_metadata,
)
from benchmarks.kvcrbench.kvcrbench.config import KVCRBenchConfig
from benchmarks.kvcrbench.kvcrbench.metrics import (
    RequestMetrics,
    TransferMetrics,
    aggregate_transfer_metrics,
    remote_g2_summary,
    summarize,
)
from benchmarks.kvcrbench.kvcrbench.reporting import derive_cache_capacity
from benchmarks.kvcrbench.kvcrbench.run.execution import (
    ExecutionResult,
    ExecutionRouter,
)
from benchmarks.kvcrbench.kvcrbench.run.failures import (
    append_summary_failure,
    request_failure_summary,
)
from benchmarks.kvcrbench.kvcrbench.run.measurements import metrics_for_execution
from benchmarks.kvcrbench.kvcrbench.run.progress import ProgressReporter
from benchmarks.kvcrbench.kvcrbench.run.raw_io import (
    build_raw_io_failure_record,
    raw_io_record,
)
from benchmarks.kvcrbench.kvcrbench.run.state import RunResult, RunState
from benchmarks.kvcrbench.kvcrbench.run.traces import execution_trace_record
from benchmarks.kvcrbench.kvcrbench.run.validation import validate_execution
from benchmarks.kvcrbench.kvcrbench.run.workload import (
    NormalizedRequest,
    request_with_prompt,
)
from benchmarks.kvcrbench.kvcrbench.transfer.failures import TransferExecutionFailure

RequestWithPrompt = Callable[
    [NormalizedRequest, tuple[int, ...], int],
    NormalizedRequest,
]
MetricsForExecution = Callable[
    [NormalizedRequest, ExecutionResult],
    tuple[RequestMetrics, TransferMetrics | None],
]


def run_smoke_benchmark_body(
    config: KVCRBenchConfig,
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
    validate_execution_fn: Callable[..., None] = validate_execution,
    metrics_fn: MetricsForExecution = metrics_for_execution,
    execution_trace_record_fn: Callable[
        [NormalizedRequest, ExecutionResult], dict[str, object]
    ] = execution_trace_record,
    raw_io_record_fn: Callable[[ExecutionResult], dict[str, object]] = raw_io_record,
    raw_io_failure_record: Callable[..., dict[str, object]] = (
        build_raw_io_failure_record
    ),
    write_failure_artifact_fn: Callable[..., bool] = write_failure_artifact,
    failure_summary: Callable[
        [KVCRBenchConfig, NormalizedRequest | None, BaseException],
        dict[str, object],
    ] = request_failure_summary,
    append_failure: Callable[[dict[str, object], str], None] = append_summary_failure,
    fatal_worker_log_lines_fn: Callable[[object], list[str]] = fatal_worker_log_lines,
    mark_raw_io_failure_fn: Callable[[object, str], None] = mark_raw_io_failure,
    derive_cache_capacity_fn: Callable[..., dict[str, object]] = derive_cache_capacity,
    finalize_results: Callable[..., object] = finalize_result_artifacts,
) -> RunResult:
    write_metadata(config, artifacts, hardware=hardware)
    summary: dict[str, object]
    exit_code = 2
    request = requests[0] if len(requests) == 1 else None
    workload_written = False
    request_metrics: tuple[RequestMetrics, ...] = ()
    transfer_metrics: tuple[TransferMetrics, ...] = ()
    fatal_lines: list[str] = []
    close_errors: list[BaseException] = []
    measured_summary = False
    late_artifact_label: str | None = None
    with (
        close_error_capture(
            artifacts.open_normalized_workload(), close_errors
        ) as workload,
        close_error_capture(artifacts.open_execution_trace(), close_errors) as trace,
        close_error_capture(artifacts.open_raw_io(), close_errors) as raw_io,
    ):
        try:
            if request is None:
                raise ValueError("functional smoke requires exactly one request")
            execution = router.execute(request)
            stage = "validate"
            reporter.milestone(
                "validation",
                "validating output and transfer evidence",
                request_id=request.request_id,
            )
            actual_request = request_with_prompt_fn(
                request, execution.prompt_token_ids, config.model.block_size
            )
            workload.write(actual_request.to_dict())
            workload_written = True
            validate_execution_fn(actual_request, execution)
            request_metric, transfer_metric = metrics_fn(actual_request, execution)
            if transfer_metric is None:
                raise RuntimeError(
                    f"request={request.request_id}: missing transfer evidence"
                )
            artifacts.append_request_metric(request_metric.to_csv_row())
            request_metrics = (request_metric,)
            artifacts.append_transfer_metric(transfer_metric.to_csv_row())
            transfer_metrics = (transfer_metric,)
            summary = summarize(
                request_metrics,
                transfer_metrics,
                requested_remote_ratio=request.remote_g2_ratio,
                expected_request_count=len(requests),
                expected_output_tokens=sum(item.max_tokens for item in requests),
            )
            measured_summary = True
            exit_code = 0 if summary["correctness"]["passed"] else 2
            stage = "execution_trace"
            late_artifact_label = "execution trace artifact"
            trace.write(execution_trace_record_fn(request, execution))
            stage = "raw_io"
            late_artifact_label = "raw I/O artifact"
            raw_io.write(raw_io_record_fn(execution))
            late_artifact_label = None
        except KeyboardInterrupt:
            reporter.failed("interrupted")
            if measured_summary:
                append_failure(
                    summary,
                    f"{late_artifact_label}: interrupted",
                )
            else:
                summary = failure_summary(config, request, RuntimeError("interrupted"))
            if (
                request is not None
                and not workload_written
                and write_failure_artifact_fn(
                    summary,
                    "normalized workload",
                    workload.write,
                    request.to_dict(),
                    reporter,
                )
            ):
                exit_code = 130
            if write_failure_artifact_fn(
                summary,
                "raw I/O",
                raw_io.write,
                raw_io_failure_record(
                    config,
                    request,
                    locals().get("execution"),
                    locals().get("stage", "execute"),
                ),
                reporter,
            ):
                exit_code = 130
            exit_code = 130
        except Exception as caught:
            reporter.failed(caught)
            if measured_summary:
                append_failure(
                    summary,
                    f"{late_artifact_label}: {caught}",
                )
                if exit_code == 0:
                    exit_code = 2
            else:
                summary = failure_summary(config, request, caught)
                if isinstance(caught, TransferExecutionFailure):
                    if caught.evidence_error is not None:
                        append_failure(
                            summary,
                            f"transfer evidence recovery: {caught.evidence_error}",
                        )
                    if caught.evidence_interrupted:
                        append_failure(
                            summary,
                            "transfer evidence recovery: interrupted",
                        )
                        exit_code = 130
                    if caught.transfer_metric is not None:
                        transfer_metrics = (caught.transfer_metric,)
                        try:
                            artifacts.append_transfer_metric(
                                caught.transfer_metric.to_csv_row()
                            )
                        except KeyboardInterrupt:
                            append_failure(
                                summary,
                                "transfer metrics artifact: interrupted",
                            )
                            reporter.failed("transfer metrics artifact interrupted")
                            exit_code = 130
                        except Exception as artifact_error:
                            append_failure(
                                summary,
                                f"transfer metrics artifact: {artifact_error}",
                            )
                            reporter.failed(artifact_error)
                        summary["transfers"] = aggregate_transfer_metrics(
                            transfer_metrics
                        )
                        summary["run_outcome"]["transfers"] = {
                            "total": 1,
                            "completed": 0,
                        }
                        summary["remote_g2"] = remote_g2_summary(
                            config.workload.remote_g2_ratio,
                            planned_blocks=(
                                caught.transfer_metric.remote_blocks_planned
                            ),
                            completed_blocks=(
                                caught.transfer_metric.remote_blocks_completed
                            ),
                            cacheable_blocks=config.workload.cacheable_prompt_blocks,
                            remote_hit_blocks=(
                                caught.transfer_metric.remote_blocks_completed
                            ),
                            successful_transfers=0,
                            attempted_transfers=1,
                        )
            if (
                request is not None
                and not workload_written
                and write_failure_artifact_fn(
                    summary,
                    "normalized workload",
                    workload.write,
                    request.to_dict(),
                    reporter,
                )
            ):
                exit_code = 130
            if write_failure_artifact_fn(
                summary,
                "raw I/O",
                raw_io.write,
                raw_io_failure_record(
                    config,
                    request,
                    locals().get("execution"),
                    locals().get("stage", "execute"),
                ),
                reporter,
            ):
                exit_code = 130
        finally:
            reporter.milestone("cleanup", "shutting down workers")
            try:
                state.router_close_attempted = True
                router.close()
            except KeyboardInterrupt:
                cleanup_error = RuntimeError("cleanup interrupted")
                append_failure(
                    summary,
                    "cleanup: interrupted",
                )
                exit_code = 130
                reporter.failed(cleanup_error)
            except Exception as close_error:
                append_failure(
                    summary,
                    f"cleanup: {close_error}",
                )
                if exit_code == 0:
                    exit_code = 2
                reporter.failed(close_error)
            else:
                reporter.milestone("cleanup", "complete")
            fatal_lines = fatal_worker_log_lines_fn(artifacts.workers_dir)
            if fatal_lines:
                correctness = summary.setdefault("correctness", {})
                if isinstance(correctness, dict):
                    correctness["passed"] = False
                    failures = correctness.setdefault("failures", [])
                    if isinstance(failures, list):
                        failures.extend(fatal_lines)
                if exit_code == 0:
                    exit_code = 2
                reporter.failed("fatal worker log detected")
            reporter.milestone("artifacts", "writing final artifacts")
    for close_error in close_errors:
        if isinstance(close_error, KeyboardInterrupt):
            append_failure(
                summary,
                "NDJSON artifact close: interrupted",
            )
            exit_code = 130
            reporter.failed("NDJSON artifact close interrupted")
        else:
            append_failure(
                summary,
                f"NDJSON artifact close: {close_error}",
            )
            if exit_code == 0:
                exit_code = 2
            reporter.failed(close_error)
    if fatal_lines:
        try:
            mark_raw_io_failure_fn(artifacts.raw_io_path, "worker_log")
        except KeyboardInterrupt:
            append_failure(
                summary,
                "raw I/O failure marking: interrupted",
            )
            exit_code = 130
            reporter.failed("raw I/O failure marking interrupted")
        except Exception as mark_error:
            append_failure(
                summary,
                f"raw I/O failure marking: {mark_error}",
            )
            if exit_code == 0:
                exit_code = 2
            reporter.failed(mark_error)
    summary["cache_capacity"] = derive_cache_capacity_fn(
        config,
        transfer_metrics,
        configured_g1_blocks=config.cache.num_gpu_blocks_override,
    )
    if finalize_artifacts:
        exit_code = finalize_results(
            artifacts,
            summary,
            transfer_metrics,
            reporter,
            exit_code,
        ).status
    return RunResult(
        exit_code,
        artifacts.run_dir,
        summary,
        request_metrics,
        transfer_metrics,
    )
