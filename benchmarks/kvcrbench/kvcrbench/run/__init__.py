# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

from importlib import import_module

_EXPORTS = {
    "append_summary_failure": "benchmarks.kvcrbench.kvcrbench.run.failures",
    "BaseRunEventLifecycle": "benchmarks.kvcrbench.kvcrbench.run.lifecycle",
    "build_raw_io_failure_record": "benchmarks.kvcrbench.kvcrbench.run.raw_io",
    "CloseErrorCapture": "benchmarks.kvcrbench.kvcrbench.artifacts.run",
    "decode_token_ids": "benchmarks.kvcrbench.kvcrbench.run.raw_io",
    "DynamoRunResult": "benchmarks.kvcrbench.kvcrbench.run.state",
    "execution_trace_record": "benchmarks.kvcrbench.kvcrbench.run.traces",
    "failed_persistent_raw_io_record": "benchmarks.kvcrbench.kvcrbench.run.raw_io",
    "failed_request_metrics": "benchmarks.kvcrbench.kvcrbench.run.measurements",
    "failure_summary": "benchmarks.kvcrbench.kvcrbench.run.failures",
    "fatal_worker_log_lines": "benchmarks.kvcrbench.kvcrbench.artifacts.run",
    "first_token_matches": "benchmarks.kvcrbench.kvcrbench.run.raw_io",
    "mark_raw_io_failure": "benchmarks.kvcrbench.kvcrbench.artifacts.run",
    "metrics_for_execution": "benchmarks.kvcrbench.kvcrbench.run.measurements",
    "persistent_raw_io_record": "benchmarks.kvcrbench.kvcrbench.run.raw_io",
    "persistent_trace_record": "benchmarks.kvcrbench.kvcrbench.run.traces",
    "raw_io_record": "benchmarks.kvcrbench.kvcrbench.run.raw_io",
    "recover_run_failure": "benchmarks.kvcrbench.kvcrbench.run.recovery",
    "request_failure_summary": "benchmarks.kvcrbench.kvcrbench.run.failures",
    "RunEventLifecycle": "benchmarks.kvcrbench.kvcrbench.run.runner",
    "RunResult": "benchmarks.kvcrbench.kvcrbench.run.state",
    "run_benchmark": "benchmarks.kvcrbench.kvcrbench.run.runner",
    "run_persistent_benchmark_body": "benchmarks.kvcrbench.kvcrbench.run.persistent",
    "run_smoke_benchmark_body": "benchmarks.kvcrbench.kvcrbench.run.smoke",
    "RunState": "benchmarks.kvcrbench.kvcrbench.run.state",
    "run_with_lifecycle": "benchmarks.kvcrbench.kvcrbench.run.driver",
    "validate_execution": "benchmarks.kvcrbench.kvcrbench.run.validation",
    "write_failure_artifact": "benchmarks.kvcrbench.kvcrbench.artifacts.run",
    "write_run_end": "benchmarks.kvcrbench.kvcrbench.run.events",
    "write_run_metadata": "benchmarks.kvcrbench.kvcrbench.artifacts.run",
    "write_run_start": "benchmarks.kvcrbench.kvcrbench.run.events",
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
