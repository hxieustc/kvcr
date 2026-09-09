# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

from collections.abc import Callable, Sequence

from benchmarks.kvccbench.kvccbench.artifacts import RunArtifacts
from benchmarks.kvccbench.kvccbench.artifacts.results import (
    finalize_result_artifacts,
)
from benchmarks.kvccbench.kvccbench.config import KVCCBenchConfig
from benchmarks.kvccbench.kvccbench.run.execution import ExecutionRouter
from benchmarks.kvccbench.kvccbench.run.failures import (
    append_summary_failure,
    request_failure_summary,
)
from benchmarks.kvccbench.kvccbench.run.progress import ProgressReporter
from benchmarks.kvccbench.kvccbench.run.raw_io import build_raw_io_failure_record
from benchmarks.kvccbench.kvccbench.run.state import RunResult, RunState
from benchmarks.kvccbench.kvccbench.run.workload import NormalizedRequest

FailureSummaryBuilder = Callable[
    [KVCCBenchConfig, NormalizedRequest | None, BaseException],
    dict[str, object],
]
AppendSummaryFailure = Callable[[dict[str, object], str], None]
RawIoFailureRecordBuilder = Callable[
    [KVCCBenchConfig, NormalizedRequest | None, object | None, str],
    dict[str, object],
]
FinalizeArtifacts = Callable[
    [RunArtifacts, dict[str, object], tuple[object, ...], ProgressReporter, int],
    object,
]


def recover_run_failure(
    config: KVCCBenchConfig,
    requests: Sequence[NormalizedRequest],
    artifacts: RunArtifacts,
    router: ExecutionRouter,
    reporter: ProgressReporter,
    error: BaseException,
    exit_code: int,
    state: RunState,
    *,
    finalize_artifacts: bool,
    failure_summary: FailureSummaryBuilder = request_failure_summary,
    append_failure: AppendSummaryFailure = append_summary_failure,
    raw_io_failure_record: RawIoFailureRecordBuilder = build_raw_io_failure_record,
    finalize_results: FinalizeArtifacts = finalize_result_artifacts,
) -> RunResult:
    request = requests[0] if len(requests) == 1 else None
    summary = failure_summary(config, request, error)
    reporter.failed(error)
    if not state.router_close_attempted:
        try:
            state.router_close_attempted = True
            router.close()
        except KeyboardInterrupt:
            exit_code = 130
            append_failure(summary, "cleanup: interrupted")
            reporter.failed("cleanup interrupted")
        except Exception as close_error:
            append_failure(summary, f"cleanup: {close_error}")
            reporter.failed(close_error)
    if not artifacts.raw_io_path.is_file():
        try:
            with artifacts.open_raw_io() as raw_io:
                raw_io.write(
                    raw_io_failure_record(
                        config,
                        request,
                        None,
                        reporter.current_stage,
                    )
                )
        except KeyboardInterrupt:
            exit_code = 130
            append_failure(
                summary,
                "raw I/O artifact: interrupted",
            )
            reporter.failed("raw I/O artifact interrupted")
        except Exception as artifact_error:
            append_failure(
                summary,
                f"raw I/O artifact: {artifact_error}",
            )
            reporter.failed(artifact_error)
    if finalize_artifacts:
        exit_code = finalize_results(
            artifacts,
            summary,
            (),
            reporter,
            exit_code,
        ).status
    return RunResult(
        exit_code,
        artifacts.run_dir,
        summary,
        (),
        (),
    )
