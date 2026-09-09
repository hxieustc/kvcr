# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

from importlib import import_module

_EXPORTS = {
    "append_summary_failure": "benchmarks.kvccbench.kvccbench.run.failures",
    "BaseRunEventLifecycle": "benchmarks.kvccbench.kvccbench.run.lifecycle",
    "build_raw_io_failure_record": "benchmarks.kvccbench.kvccbench.run.raw_io",
    "CloseErrorCapture": "benchmarks.kvccbench.kvccbench.artifacts.run",
    "decode_token_ids": "benchmarks.kvccbench.kvccbench.run.raw_io",
    "DynamoRunResult": "benchmarks.kvccbench.kvccbench.run.state",
    "execution_trace_record": "benchmarks.kvccbench.kvccbench.run.traces",
    "failed_persistent_raw_io_record": "benchmarks.kvccbench.kvccbench.run.raw_io",
    "failed_request_metrics": "benchmarks.kvccbench.kvccbench.run.measurements",
    "failure_summary": "benchmarks.kvccbench.kvccbench.run.failures",
    "fatal_worker_log_lines": "benchmarks.kvccbench.kvccbench.artifacts.run",
    "first_token_matches": "benchmarks.kvccbench.kvccbench.run.raw_io",
    "mark_raw_io_failure": "benchmarks.kvccbench.kvccbench.artifacts.run",
    "metrics_for_execution": "benchmarks.kvccbench.kvccbench.run.measurements",
    "persistent_raw_io_record": "benchmarks.kvccbench.kvccbench.run.raw_io",
    "persistent_trace_record": "benchmarks.kvccbench.kvccbench.run.traces",
    "raw_io_record": "benchmarks.kvccbench.kvccbench.run.raw_io",
    "recover_run_failure": "benchmarks.kvccbench.kvccbench.run.recovery",
    "request_failure_summary": "benchmarks.kvccbench.kvccbench.run.failures",
    "RunEventLifecycle": "benchmarks.kvccbench.kvccbench.run.runner",
    "RunResult": "benchmarks.kvccbench.kvccbench.run.state",
    "run_benchmark": "benchmarks.kvccbench.kvccbench.run.runner",
    "run_persistent_benchmark_body": "benchmarks.kvccbench.kvccbench.run.persistent",
    "run_smoke_benchmark_body": "benchmarks.kvccbench.kvccbench.run.smoke",
    "RunState": "benchmarks.kvccbench.kvccbench.run.state",
    "run_with_lifecycle": "benchmarks.kvccbench.kvccbench.run.driver",
    "validate_execution": "benchmarks.kvccbench.kvccbench.run.validation",
    "write_failure_artifact": "benchmarks.kvccbench.kvccbench.artifacts.run",
    "write_run_end": "benchmarks.kvccbench.kvccbench.run.events",
    "write_run_metadata": "benchmarks.kvccbench.kvccbench.artifacts.run",
    "write_run_start": "benchmarks.kvccbench.kvccbench.run.events",
}


def __getattr__(name: str):
    try:
        module_name = _EXPORTS[name]
    except KeyError as error:
        raise AttributeError(
            f"module {__name__!r} has no attribute {name!r}"
        ) from error
    attribute = "RunEventLifecycle" if name == "BaseRunEventLifecycle" else name
    return getattr(import_module(module_name), attribute)


__all__ = tuple(_EXPORTS)
