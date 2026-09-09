# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import io
from collections.abc import Callable, Sequence
from typing import Any

from benchmarks.kvccbench.kvccbench.artifacts import RunArtifacts
from benchmarks.kvccbench.kvccbench.config import KVCCBenchConfig
from benchmarks.kvccbench.kvccbench.run.execution import ExecutionRouter
from benchmarks.kvccbench.kvccbench.run.progress import ProgressReporter
from benchmarks.kvccbench.kvccbench.run.state import RunResult, RunState
from benchmarks.kvccbench.kvccbench.run.workload import NormalizedRequest

RunBody = Callable[..., RunResult]
RunRecovery = Callable[..., RunResult]
LifecycleFactory = Callable[[RunArtifacts, ProgressReporter], Any]


def run_with_lifecycle(
    config: KVCCBenchConfig,
    *,
    requests: Sequence[NormalizedRequest],
    artifacts: RunArtifacts,
    router: ExecutionRouter,
    body: RunBody,
    recover: RunRecovery,
    lifecycle_factory: LifecycleFactory,
    progress: ProgressReporter | None = None,
    hardware: dict[str, object] | None = None,
    lifecycle: Any | None = None,
) -> RunResult:
    if (
        lifecycle is not None
        and progress is not None
        and progress is not lifecycle.reporter
    ):
        lifecycle.finish(2)
        raise ValueError("lifecycle and progress must use the same reporter")
    reporter = (
        lifecycle.reporter
        if lifecycle is not None
        else progress or ProgressReporter(artifacts.run_id, stdout=io.StringIO())
    )
    state = RunState()
    owns_lifecycle = lifecycle is None
    active_lifecycle = lifecycle or lifecycle_factory(artifacts, reporter)
    exit_code = 2
    try:
        result = body(
            config,
            requests=requests,
            artifacts=artifacts,
            router=router,
            reporter=reporter,
            hardware=hardware,
            state=state,
            finalize_artifacts=owns_lifecycle,
        )
        exit_code = result.exit_code
        return result
    except KeyboardInterrupt:
        exit_code = 130
        result = recover(
            config,
            requests,
            artifacts,
            router,
            reporter,
            RuntimeError("interrupted"),
            exit_code,
            state,
            finalize_artifacts=owns_lifecycle,
        )
        exit_code = result.exit_code
        return result
    except Exception as error:
        result = recover(
            config,
            requests,
            artifacts,
            router,
            reporter,
            error,
            exit_code,
            state,
            finalize_artifacts=owns_lifecycle,
        )
        exit_code = result.exit_code
        return result
    finally:
        if owns_lifecycle:
            active_lifecycle.finish(exit_code)
