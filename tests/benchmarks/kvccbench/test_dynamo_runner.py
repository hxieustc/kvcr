# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import ast
import csv
import io
import json
import threading
import time
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from benchmarks.kvccbench.kvccbench.artifacts import RunArtifacts
from benchmarks.kvccbench.kvccbench.config import resolve_config
from benchmarks.kvccbench.kvccbench.metrics import (
    TransferMetrics,
    distribution_stats,
    empty_metrics,
    empty_transfer_metrics,
)
from benchmarks.kvccbench.kvccbench.routers.dynamo.errors import HarnessFailure
from benchmarks.kvccbench.kvccbench.routers.dynamo.evidence import TransferEvidence
from benchmarks.kvccbench.kvccbench.routers.dynamo.execution import (
    target_cache_hit_blocks,
)
from benchmarks.kvccbench.kvccbench.routers.dynamo.execution_router import (
    default_dynamo_router_dependencies,
)
from benchmarks.kvccbench.kvccbench.run import runner
from benchmarks.kvccbench.kvccbench.run.execution import (
    ExecutionResult,
    PreparedRequest,
)
from benchmarks.kvccbench.kvccbench.run.progress import ProgressReporter
from benchmarks.kvccbench.kvccbench.run.runner import (
    DynamoExecutionRouter,
    TransferExecutionFailure,
    run_benchmark,
)
from benchmarks.kvccbench.kvccbench.run.scenario import (
    build_scenario_requests,
    validate_scenario_config,
)
from benchmarks.kvccbench.kvccbench.run.workload import NormalizedRequest


def _request() -> NormalizedRequest:
    return NormalizedRequest(
        schema_version=1,
        request_id="request-000000",
        session_id="client-0",
        arrival_time_ms=0.0,
        isl=49,
        osl=3,
        logical_hash_ids=("a", "b", "c"),
        prompt_token_ids=tuple(range(49)),
        target_worker_policy="fixed_pair",
        remote_g2_ratio=1.0,
        sampling_seed=0,
        replay_policy="concurrency",
        client_slot=0,
        temperature=0.0,
        ignore_eos=True,
        max_tokens=3,
    )


def _validated_scenario_config(config):
    return validate_scenario_config(
        replace(
            config,
            cache=replace(config.cache, num_gpu_blocks_override=512),
            workload=replace(
                config.workload,
                isl=272,
                shared_prefix_ratio=0.0,
                concurrency=min(config.workload.concurrency, len(config.workers)),
                preparation_batch_size=len(config.workers),
            ),
        )
    )


class FakeRouter:
    def __init__(
        self,
        error: BaseException | None = None,
        selected_prompt: tuple[int, ...] | None = None,
        completion_latency_ns: int | None = 300,
        close_error: BaseException | None = None,
    ) -> None:
        self.error = error
        self.selected_prompt = selected_prompt
        self.completion_latency_ns = completion_latency_ns
        self.close_error = close_error
        self.closed = False
        self.close_calls = 0

    def execute(self, request: NormalizedRequest) -> ExecutionResult:
        if self.error is not None:
            raise self.error
        return ExecutionResult(
            request_id=request.request_id,
            source_worker_id=101,
            target_worker_id=202,
            prompt_token_ids=self.selected_prompt or request.prompt_token_ids,
            prompt_text="input text",
            baseline_output_ids=(7, 8, 9),
            baseline_output_text="baseline text",
            remote_output_ids=(7, 8, 9),
            remote_output_text="measured text",
            finish_reason="length",
            token_timestamps_ns=(120, 150, 210),
            generation_start_ns=100,
            coordinator_latency_ns=500,
            completion_latency_ns=self.completion_latency_ns,
            transfer_start_wall_time_ns=1_000,
            transfer_completion_wall_time_ns=1_020,
            evidence=TransferEvidence(
                request_id="engine-request-1",
                planned_blocks=3,
                completed_blocks=3,
                transferred_bytes=12,
                checksums_match=True,
                plan={"block_hashes": [1, 2, 3]},
            ),
            cacheable_prompt_blocks=3,
            g1_hit_blocks=0,
            local_g2_hit_blocks=0,
        )

    def close(self) -> None:
        self.close_calls += 1
        self.closed = True
        if self.close_error is not None:
            raise self.close_error


def test_zero_ratio_metrics_do_not_create_transfer_record() -> None:
    request = replace(_request(), remote_g2_ratio=0.0)
    execution = replace(FakeRouter().execute(request), evidence=None)

    metric, transfer = runner._metrics(request, execution)

    assert transfer is None
    assert metric.requested_remote_ratio == 0.0
    assert metric.achieved_remote_ratio == 0.0
    assert metric.remote_blocks_planned == 0


def test_run_measurements_build_completed_request_metrics() -> None:
    from benchmarks.kvccbench.kvccbench.run.measurements import (
        metrics_for_execution,
    )

    request = _request()
    execution = FakeRouter().execute(request)

    metric, transfer = metrics_for_execution(request, execution)

    assert metric.request_id == request.request_id
    assert metric.worker_ttft_ns == 20
    assert metric.inter_token_latencies_ns == (30, 60)
    assert metric.first_token_matches is True
    assert metric.remote_blocks_completed == 3
    assert transfer is not None
    assert transfer.transfer_bytes == 12
    assert transfer.status == "completed"


def test_run_measurements_build_failed_request_metrics() -> None:
    from benchmarks.kvccbench.kvccbench.run.measurements import (
        failed_request_metrics,
    )

    config = _validated_scenario_config(
        resolve_config(
            cli={
                "num_requests": 1,
                "warmup_requests": 0,
                "osl": 3,
                "remote_g2_ratio": 0.5,
            },
            environ={},
        )
    )
    scenario = build_scenario_requests(config, range(1000, 2000))[0]
    prepared = PreparedRequest(
        scenario=scenario,
        prompt_token_ids=scenario.prompt_token_ids,
        prompt_text="prompt",
        baseline_output_ids=(1, 2, 3),
        baseline_output_text="baseline",
        full_block_hashes=(1, 2, 3, 4),
        remote_block_hashes=(1, 2),
        source_control_endpoint="tcp://source",
        preparation_latency_ns=10,
    )
    transfer = TransferMetrics(
        plan_id="plan",
        request_id=scenario.request_id,
        source_worker_id=scenario.schedule.source_worker_id,
        target_worker_id=scenario.schedule.target_worker_id,
        remote_blocks_planned=2,
        remote_blocks_completed=1,
        transfer_bytes=64,
        start_wall_time_ns=None,
        completion_wall_time_ns=None,
        completion_latency_ns=None,
        checksum_matches=None,
        status="failed",
    )

    metric = failed_request_metrics(prepared, transfer)

    assert metric.request_id == scenario.request_id
    assert metric.status == "failed"
    assert metric.remote_blocks_planned == scenario.schedule.remote_block_count
    assert metric.remote_blocks_completed == 1
    assert metric.transfer_bytes == 64
    assert metric.output_tokens == 0
    assert metric.achieved_remote_ratio == 0.25


def test_scenario_validation_rejects_local_hits() -> None:
    config = _validated_scenario_config(
        resolve_config(
            cli={
                "num_requests": 1,
                "warmup_requests": 0,
                "osl": 3,
                "remote_g2_ratio": 0.5,
            },
            environ={},
        )
    )
    request = build_scenario_requests(config, range(1000, 2000))[0]
    execution = replace(
        FakeRouter().execute(request),
        request_id=request.request_id,
        prompt_token_ids=request.prompt_token_ids,
        g1_hit_blocks=1,
        local_g2_hit_blocks=0,
        cacheable_prompt_blocks=16,
        evidence=TransferEvidence(
            request.request_id,
            8,
            8,
            32,
            True,
            {"block_hashes": list(range(8))},
        ),
    )

    with pytest.raises(RuntimeError, match="unexpected target cache hits"):
        runner._validate_execution(
            request,
            execution,
            strict_scenario=True,
        )


def test_run_validation_helper_is_importable() -> None:
    from benchmarks.kvccbench.kvccbench.run.validation import validate_execution

    assert callable(validate_execution)


def test_run_validation_rejects_wrong_request_id() -> None:
    from benchmarks.kvccbench.kvccbench.run.validation import validate_execution

    request = _request()
    execution = replace(FakeRouter().execute(request), request_id="other-request")

    with pytest.raises(RuntimeError, match="execution returned wrong request ID"):
        validate_execution(request, execution)


def test_run_traces_builds_persistent_trace_record() -> None:
    from benchmarks.kvccbench.kvccbench.run.traces import persistent_trace_record

    config = _validated_scenario_config(
        resolve_config(
            cli={
                "num_requests": 1,
                "warmup_requests": 0,
                "osl": 3,
                "remote_g2_ratio": 0.5,
            },
            environ={},
        )
    )
    scenario = build_scenario_requests(config, range(1000, 2000))[0]
    prepared = PreparedRequest(
        scenario=scenario,
        prompt_token_ids=scenario.prompt_token_ids,
        prompt_text="prompt",
        baseline_output_ids=(7, 8, 9),
        baseline_output_text="baseline",
        full_block_hashes=tuple(range(16)),
        remote_block_hashes=tuple(range(8)),
        source_control_endpoint="tcp://source",
        preparation_latency_ns=10,
    )
    execution = FakeRouter().execute(scenario)

    record = persistent_trace_record(prepared, execution, "measured")

    assert record["phase"] == "measured"
    assert record["request_id"] == scenario.request_id
    assert record["requested_remote_ratio"] == 0.5
    assert record["achieved_remote_ratio"] == 1.0
    assert record["router_hint"] == {"block_hashes": [1, 2, 3]}
    assert record["remote_g2_hit_blocks"] == 3
    assert record["first_token_matches"] is True


def test_run_traces_builds_execution_trace_record() -> None:
    from benchmarks.kvccbench.kvccbench.run.traces import execution_trace_record

    request = _request()
    execution = FakeRouter().execute(request)

    record = execution_trace_record(request, execution)

    assert record == {
        "schema_version": 1,
        "request_id": request.request_id,
        "source_worker_id": execution.source_worker_id,
        "target_worker_id": execution.target_worker_id,
        "router_hint": {"block_hashes": [1, 2, 3]},
        "remote_blocks_completed": 3,
        "cache_hits": {
            "cacheable_prompt_blocks": 3,
            "g1_hit_blocks": 0,
            "local_g2_hit_blocks": 0,
            "remote_g2_hit_blocks": 3,
        },
        "outputs_match": True,
        "first_token_matches": True,
    }


def test_run_raw_io_builds_persistent_record() -> None:
    from benchmarks.kvccbench.kvccbench.run.raw_io import persistent_raw_io_record

    config = _validated_scenario_config(
        resolve_config(
            cli={
                "num_requests": 1,
                "warmup_requests": 0,
                "osl": 3,
                "remote_g2_ratio": 0.5,
            },
            environ={},
        )
    )
    scenario = build_scenario_requests(config, range(1000, 2000))[0]
    prepared = PreparedRequest(
        scenario=scenario,
        prompt_token_ids=scenario.prompt_token_ids,
        prompt_text="prompt",
        baseline_output_ids=(7, 8, 9),
        baseline_output_text="baseline",
        full_block_hashes=tuple(range(16)),
        remote_block_hashes=tuple(range(8)),
        source_control_endpoint="tcp://source",
        preparation_latency_ns=10,
    )
    execution = FakeRouter().execute(scenario)

    record = persistent_raw_io_record(prepared, execution, "measured")

    assert record["phase"] == "measured"
    assert record["source_worker_id"] == prepared.source_worker_id
    assert record["target_worker_id"] == prepared.target_worker_id
    assert record["requested_remote_ratio"] == 0.5
    assert record["achieved_remote_ratio"] == 1.0
    assert record["cache_hits"] == {
        "cacheable_prompt_blocks": 3,
        "g1_hit_blocks": 0,
        "local_g2_hit_blocks": 0,
        "remote_g2_hit_blocks": 3,
        "miss_blocks": 0,
    }


def test_assignment_profile_is_recorded_in_persistent_artifacts() -> None:
    from benchmarks.kvccbench.kvccbench.run.raw_io import persistent_raw_io_record
    from benchmarks.kvccbench.kvccbench.run.scenario import (
        ScenarioRequest,
        ScheduledRequest,
    )
    from benchmarks.kvccbench.kvccbench.run.traces import persistent_trace_record

    request = ScenarioRequest.from_request(
        replace(
            _request(),
            isl=9 * 32,
            logical_hash_ids=tuple(range(9)),
            prompt_token_ids=tuple(range(9 * 32)),
            remote_g2_ratio=0.25,
        ),
        ScheduledRequest(
            request_index=0,
            phase="measured",
            source_worker_id=0,
            target_worker_id=1,
            remote_block_count=2,
            local_tier="g1",
            local_block_count=4,
            remote_block_start=4,
            assignment_group_id="g",
            assignment_enabled=True,
        ),
    )
    prepared = PreparedRequest(
        scenario=request,
        prompt_token_ids=request.prompt_token_ids,
        prompt_text="prompt",
        baseline_output_ids=(7, 8, 9),
        baseline_output_text="baseline",
        full_block_hashes=tuple(range(8)),
        remote_block_hashes=(4, 5),
        source_control_endpoint="tcp://source",
        preparation_latency_ns=10,
    )
    execution = replace(
        FakeRouter().execute(request),
        request_id=request.request_id,
        source_worker_id=0,
        target_worker_id=1,
        prompt_token_ids=request.prompt_token_ids,
        evidence=TransferEvidence(
            request.request_id,
            2,
            2,
            64,
            True,
            {"block_hashes": [4, 5]},
        ),
        cacheable_prompt_blocks=8,
        g1_hit_blocks=4,
        local_g2_hit_blocks=0,
    )
    expected = {
        "enabled": True,
        "group_id": "g",
        "source_worker_id": 0,
        "target_worker_id": 1,
        "local_tier": "g1",
        "local_blocks": 4,
        "remote_blocks": 2,
        "miss_blocks": 2,
        "remote_block_start": 4,
        "cacheable_prompt_blocks": 8,
        "block_size": 32,
    }

    raw_record = persistent_raw_io_record(prepared, execution, "measured")
    trace_record = persistent_trace_record(prepared, execution, "measured")

    assert raw_record["assignment_profile"] == expected
    assert trace_record["assignment_profile"] == expected


def test_run_raw_io_builds_failed_persistent_record() -> None:
    from benchmarks.kvccbench.kvccbench.run.measurements import (
        failed_request_metrics,
    )
    from benchmarks.kvccbench.kvccbench.run.raw_io import (
        failed_persistent_raw_io_record,
    )

    config = _validated_scenario_config(
        resolve_config(
            cli={
                "num_requests": 1,
                "warmup_requests": 0,
                "osl": 3,
                "remote_g2_ratio": 0.5,
            },
            environ={},
        )
    )
    scenario = build_scenario_requests(config, range(1000, 2000))[0]
    prepared = PreparedRequest(
        scenario=scenario,
        prompt_token_ids=scenario.prompt_token_ids,
        prompt_text="prompt",
        baseline_output_ids=(7, 8, 9),
        baseline_output_text="baseline",
        full_block_hashes=tuple(range(16)),
        remote_block_hashes=tuple(range(8)),
        source_control_endpoint="tcp://source",
        preparation_latency_ns=10,
    )
    metric = failed_request_metrics(prepared, None)

    record = failed_persistent_raw_io_record(config, prepared, metric, "measured")

    assert record["phase"] == "measured"
    assert record["source_worker_id"] == prepared.source_worker_id
    assert record["target_worker_id"] == prepared.target_worker_id
    assert record["requested_remote_ratio"] == 0.5
    assert record["achieved_remote_ratio"] == 0.0
    assert record["failure_stage"] == "execute"
    assert record["baseline_output"] is None
    assert record["measured_output"] is None


def test_run_recovery_helper_closes_router_and_returns_failure_result(
    tmp_path: Path,
) -> None:
    from benchmarks.kvccbench.kvccbench.run.recovery import recover_run_failure
    from benchmarks.kvccbench.kvccbench.run.state import RunState

    config = resolve_config(
        cli={"output_dir": str(tmp_path), "num_requests": 1, "osl": 3},
        environ={},
    )
    artifacts = RunArtifacts.create(config.run.output_dir, config.run.name)
    artifacts.raw_io_path.write_text("{}\n", encoding="utf-8")
    router = FakeRouter()
    reporter = ProgressReporter(artifacts.run_id, stdout=io.StringIO())
    state = RunState()

    result = recover_run_failure(
        config,
        (_request(),),
        artifacts,
        router,
        reporter,
        RuntimeError("setup failed"),
        2,
        state,
        finalize_artifacts=False,
    )

    assert result.exit_code == 2
    assert result.request_metrics == ()
    assert result.transfer_metrics == ()
    assert router.close_calls == 1
    assert state.router_close_attempted is True
    assert result.summary["correctness"]["failures"] == [
        "request=request-000000 source=unknown target=unknown: setup failed"
    ]


def test_run_driver_finishes_owned_lifecycle_on_success(tmp_path: Path) -> None:
    from benchmarks.kvccbench.kvccbench.run.driver import run_with_lifecycle
    from benchmarks.kvccbench.kvccbench.run.state import RunResult, RunState

    config = resolve_config(
        cli={"output_dir": str(tmp_path), "num_requests": 1, "osl": 3},
        environ={},
    )
    artifacts = RunArtifacts.create(config.run.output_dir, config.run.name)
    calls: list[tuple[str, object]] = []

    class Lifecycle:
        def __init__(self, artifacts: RunArtifacts, reporter: ProgressReporter):
            self.reporter = reporter

        def finish(self, exit_code: int) -> None:
            calls.append(("finish", exit_code))

    def body(
        config,
        *,
        requests,
        artifacts,
        router,
        reporter,
        hardware,
        state: RunState,
        finalize_artifacts: bool,
    ) -> RunResult:
        assert finalize_artifacts is True
        assert state.router_close_attempted is False
        return RunResult(0, artifacts.run_dir, {"ok": True}, (), ())

    def recover(*args, **kwargs) -> RunResult:
        raise AssertionError("recovery should not run")

    result = run_with_lifecycle(
        config,
        requests=(_request(),),
        artifacts=artifacts,
        router=FakeRouter(),
        body=body,
        recover=recover,
        lifecycle_factory=Lifecycle,
    )

    assert result.exit_code == 0
    assert calls == [("finish", 0)]


def test_persistent_runner_body_is_importable_from_run_package() -> None:
    from benchmarks.kvccbench.kvccbench.run.persistent import (
        run_persistent_benchmark_body,
    )

    assert callable(run_persistent_benchmark_body)


def test_smoke_runner_body_is_importable_from_run_package() -> None:
    from benchmarks.kvccbench.kvccbench.run.smoke import run_smoke_benchmark_body

    assert callable(run_smoke_benchmark_body)


def test_dynamo_router_module_owns_native_router_implementation() -> None:
    from benchmarks.kvccbench.kvccbench.routers.dynamo.execution_router import (
        DynamoExecutionRouter as NativeRouter,
    )

    assert NativeRouter.__name__ == "DynamoExecutionRouter"
    assert NativeRouter.__module__.endswith(".routers.dynamo.execution_router")
    assert NativeRouter is not runner.DynamoExecutionRouter
    assert runner.DynamoExecutionRouter.__mro__[1] is NativeRouter


def test_runner_router_adapter_uses_native_router_defaults() -> None:
    runner_path = (
        Path(__file__).parents[3] / "benchmarks/kvccbench/kvccbench/run/runner.py"
    )
    tree = ast.parse(runner_path.read_text())
    function_names = {
        node.name for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)
    }
    imported_names = {
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom)
        for alias in node.names
    }

    assert "_dynamo_router_dependencies" not in function_names
    assert "DynamoRouterDependencies" not in imported_names


class RecordingProgress:
    def __init__(self) -> None:
        self.stages: list[tuple[str, str]] = []

    def milestone(self, stage: str, message: str, **fields: object) -> None:
        self.stages.append((stage, message))


class NoopDynamoEnvironment:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.closed = 0

    def start(self) -> None:
        pass

    def close(self) -> None:
        self.closed += 1


def _dynamo_deps(**overrides):
    return replace(default_dynamo_router_dependencies(), **overrides)


def _run(tmp_path: Path, router: FakeRouter):
    config = resolve_config(
        cli={"output_dir": str(tmp_path), "num_requests": 1, "osl": 3},
        environ={},
    )
    config = replace(
        config,
        cache=replace(config.cache, num_gpu_blocks_override=19),
    )
    artifacts = RunArtifacts.create(config.run.output_dir, config.run.name)
    return run_benchmark(
        config,
        requests=(_request(),),
        artifacts=artifacts,
        router=router,
    )


def _assert_event_envelope(run_dir: Path, expected_exit_code: int) -> None:
    events = [
        json.loads(line)
        for line in (run_dir / "events.ndjson").read_text().splitlines()
    ]
    event_names = [event["event"] for event in events]
    assert event_names[0] == "kvccbench.run.start"
    assert event_names[-1] == "kvccbench.run.end"
    assert event_names.count("kvccbench.run.start") == 1
    assert event_names.count("kvccbench.run.end") == 1
    complete_index = next(
        index
        for index, event in enumerate(events)
        if event["event"] == "kvccbench.progress"
        and event["fields"]["stage"] == "complete"
    )
    assert complete_index < len(events) - 1
    assert events[-1]["exit_code"] == expected_exit_code


def _failed_transfer() -> TransferMetrics:
    return TransferMetrics(
        plan_id="failed-plan",
        request_id="request-000000",
        source_worker_id=101,
        target_worker_id=202,
        remote_blocks_planned=3,
        remote_blocks_completed=2,
        transfer_bytes=8,
        start_wall_time_ns=1_000,
        completion_wall_time_ns=1_020,
        completion_latency_ns=20,
        checksum_matches=False,
        status="failed",
    )


def test_runner_materializes_router_transfer_failure(tmp_path: Path) -> None:
    failure = TransferExecutionFailure(
        RuntimeError("transfer validation failed"),
        _failed_transfer(),
    )

    result = _run(tmp_path, FakeRouter(error=failure))

    assert result.exit_code == 2
    assert "transfer validation failed" in result.summary["correctness"]["failures"][0]
    assert result.transfer_metrics == (_failed_transfer(),)
    assert result.summary["run_outcome"]["transfers"] == {
        "total": 1,
        "completed": 0,
    }
    assert result.summary["transfers"]["transfer_count"] == {
        "total": 1,
        "completed": 0,
        "failed": 1,
    }
    assert result.summary["remote_g2"]["achieved_ratio"] == pytest.approx(2 / 16)
    assert result.summary["remote_g2"]["success_rate"] == 0.0
    payload = json.loads((result.run_dir / "transfer_metrics.json").read_text())
    assert payload["transfers"] == [_failed_transfer().to_dict()]
    assert payload["aggregate"] == result.summary["transfers"]


def test_failed_transfer_csv_interrupt_preserves_primary_and_metric(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        RunArtifacts,
        "append_transfer_metric",
        lambda *args: (_ for _ in ()).throw(KeyboardInterrupt()),
    )
    failure = TransferExecutionFailure(
        RuntimeError("transfer validation failed"),
        _failed_transfer(),
    )

    result = _run(tmp_path, FakeRouter(error=failure))

    assert result.exit_code == 130
    assert result.transfer_metrics == (_failed_transfer(),)
    failures = result.summary["correctness"]["failures"]
    assert "transfer validation failed" in failures[0]
    assert failures[1] == "transfer metrics artifact: interrupted"
    payload = json.loads((result.run_dir / "transfer_metrics.json").read_text())
    assert payload["transfers"] == [_failed_transfer().to_dict()]


def test_runner_preserves_primary_when_failure_evidence_read_fails(
    tmp_path: Path,
) -> None:
    failure = TransferExecutionFailure(
        RuntimeError("transfer timed out"),
        None,
        evidence_error=OSError("worker log unavailable"),
    )

    result = _run(tmp_path, FakeRouter(error=failure))

    assert result.exit_code == 2
    assert result.transfer_metrics == ()
    failures = result.summary["correctness"]["failures"]
    assert "transfer timed out" in failures[0]
    assert failures[1] == "transfer evidence recovery: worker log unavailable"


def test_runner_evidence_recovery_interrupt_preserves_primary_and_returns_130(
    tmp_path: Path,
) -> None:
    failure = TransferExecutionFailure(
        RuntimeError("transfer timed out"),
        None,
        evidence_interrupted=True,
    )

    result = _run(tmp_path, FakeRouter(error=failure))

    assert result.exit_code == 130
    assert result.transfer_metrics == ()
    failures = result.summary["correctness"]["failures"]
    assert "transfer timed out" in failures[0]
    assert failures[1] == "transfer evidence recovery: interrupted"


@pytest.mark.parametrize(
    ("opener_name", "failure_label"),
    [
        ("open_normalized_workload", "normalized workload"),
        ("open_raw_io", "raw I/O"),
    ],
)
def test_runner_secondary_failure_write_interrupt_preserves_primary(
    tmp_path: Path,
    monkeypatch,
    opener_name: str,
    failure_label: str,
) -> None:
    original_opener = getattr(RunArtifacts, opener_name)

    class InterruptSecondWrite:
        def __init__(self, artifacts: RunArtifacts) -> None:
            self.writer = original_opener(artifacts)
            self.calls = 0

        def __enter__(self):
            self.writer.__enter__()
            return self

        def __exit__(self, *args):
            return self.writer.__exit__(*args)

        def write(self, record):
            self.calls += 1
            if self.calls == 1:
                raise KeyboardInterrupt
            self.writer.write(record)

    monkeypatch.setattr(
        RunArtifacts,
        opener_name,
        lambda artifacts: InterruptSecondWrite(artifacts),
    )

    result = _run(tmp_path, FakeRouter(error=RuntimeError("primary failed")))

    assert result.exit_code == 130
    failures = result.summary["correctness"]["failures"]
    assert "primary failed" in failures[0]
    assert failures[1] == f"{failure_label} artifact: interrupted"
    assert result.transfer_metrics == ()


def test_runner_early_failure_summary_has_stable_schema(tmp_path: Path) -> None:
    result = _run(tmp_path, FakeRouter(error=RuntimeError("early failure")))

    assert set(result.summary["requests"]) == {
        "worker_ttft_ns",
        "coordinator_latency_ns",
        "inter_token_latency_ns",
    }
    assert result.summary["requests"]["worker_ttft_ns"] == distribution_stats([])
    assert "cache_capacity" in result.summary
    assert result.summary["cache_capacity"]["resolved_bytes_per_block"] is None
    assert {
        worker["configured_g1_blocks"]
        for worker in result.summary["cache_capacity"]["workers"]
    } == {19}


def test_runner_writes_correctness_artifacts_and_real_itl(tmp_path: Path) -> None:
    router = FakeRouter()

    result = _run(tmp_path, router)

    assert result.exit_code == 0
    assert router.closed
    assert result.summary["correctness"]["passed"] is True
    assert result.summary["requests"]["inter_token_latency_ns"]["count"] == 2
    assert result.summary["metrics"]["ttft_ms"]["avg"] == 0.00002
    assert result.summary["metrics"]["tpot_ms"]["avg"] == 0.000045
    assert len(result.request_metrics) == 1
    assert result.request_metrics[0].request_id == "request-000000"
    assert result.request_metrics[0].tpot_ns == 45.0
    assert result.request_metrics[0].remote_blocks_completed == 3
    assert len(result.transfer_metrics) == 1
    assert result.transfer_metrics[0].request_id == "request-000000"
    assert result.transfer_metrics[0].remote_blocks_completed == 3
    assert result.transfer_metrics[0].start_wall_time_ns == 1_000
    assert result.transfer_metrics[0].completion_wall_time_ns == 1_020
    assert result.transfer_metrics[0].bandwidth_bytes_per_second == 40_000_000.0
    expected_files = {
        "config.effective.toml",
        "manifest.json",
        "summary.json",
        "normalized_workload.ndjson",
        "execution_trace.ndjson",
        "events.ndjson",
        "request_metrics.csv",
        "transfer_metrics.csv",
        "transfer_metrics.json",
        "raw_io.ndjson",
    }
    assert expected_files <= {path.name for path in result.run_dir.iterdir()}
    with (result.run_dir / "request_metrics.csv").open(newline="") as stream:
        row = next(csv.DictReader(stream))
    assert float(row["itl_mean_ns"]) == 45.0
    assert row["tpot_ns"] == "45.0"
    assert row["cacheable_prompt_blocks"] == "3"
    with (result.run_dir / "transfer_metrics.csv").open(newline="") as stream:
        transfer_row = next(csv.DictReader(stream))
    assert transfer_row["bandwidth_bytes_per_second"] == "40000000.0"
    assert transfer_row["start_wall_time_ns"] == "1000"
    assert transfer_row["completion_wall_time_ns"] == "1020"
    trace = json.loads(
        (result.run_dir / "execution_trace.ndjson").read_text().splitlines()[0]
    )
    assert trace["router_hint"]["block_hashes"] == [1, 2, 3]
    assert trace["cache_hits"] == {
        "cacheable_prompt_blocks": 3,
        "g1_hit_blocks": 0,
        "local_g2_hit_blocks": 0,
        "remote_g2_hit_blocks": 3,
    }
    raw_io = json.loads((result.run_dir / "raw_io.ndjson").read_text())
    assert raw_io == {
        "request_id": "request-000000",
        "input": {
            "text": "input text",
            "token_ids": list(_request().prompt_token_ids),
        },
        "baseline_output": {"text": "baseline text", "token_ids": [7, 8, 9]},
        "measured_output": {"text": "measured text", "token_ids": [7, 8, 9]},
        "outputs_match": True,
        "first_token_matches": True,
        "failure_stage": None,
    }
    transfer_payload = json.loads(
        (result.run_dir / "transfer_metrics.json").read_text()
    )
    assert transfer_payload["transfers"] == [result.transfer_metrics[0].to_dict()]
    assert transfer_payload["aggregate"] == result.summary["transfers"]
    _assert_event_envelope(result.run_dir, 0)


def test_runner_mirrors_validation_cleanup_and_artifact_progress(
    tmp_path: Path,
) -> None:
    config = resolve_config(
        cli={"output_dir": str(tmp_path), "num_requests": 1, "osl": 3},
        environ={},
    )
    artifacts = RunArtifacts.create(config.run.output_dir, config.run.name)
    stdout = io.StringIO()
    reporter = ProgressReporter(artifacts.run_id, stdout=stdout)
    reporter.milestone("setup", "run initialized")

    result = run_benchmark(
        config,
        requests=(_request(),),
        artifacts=artifacts,
        router=FakeRouter(),
        progress=reporter,
    )

    assert result.exit_code == 0
    progress_events = [
        json.loads(line)
        for line in artifacts.events_path.read_text().splitlines()
        if json.loads(line)["event"] == "kvccbench.progress"
    ]
    stages = [event["fields"]["stage"] for event in progress_events]
    assert stages == [
        "setup",
        "validation",
        "cleanup",
        "cleanup",
        "artifacts",
        "complete",
    ]
    assert "validation: validating output and transfer evidence" in stdout.getvalue()
    assert "cleanup: complete" in stdout.getvalue()
    assert reporter.has_sink is False


def test_runner_failure_is_contextual_and_always_closes_router(
    tmp_path: Path,
) -> None:
    router = FakeRouter(RuntimeError("router unavailable"))

    result = _run(tmp_path, router)

    assert result.exit_code == 2
    assert router.closed
    failures = result.summary["correctness"]["failures"]
    assert failures == [
        "request=request-000000 source=unknown target=unknown: router unavailable"
    ]
    assert result.summary["run_outcome"] == {
        "requests": {"expected": 1, "completed": 0},
        "transfers": {"total": 0, "completed": 0},
        "output_tokens": {"expected": 3, "completed": 0},
    }
    assert result.summary["transfers"]["transfer_count"] == {
        "total": 0,
        "completed": 0,
        "failed": 0,
    }
    assert result.summary["metrics"] == empty_metrics()
    assert result.request_metrics == ()
    assert result.transfer_metrics == ()
    assert (result.run_dir / "events.ndjson").is_file()
    assert (result.run_dir / "summary.json").is_file()
    transfer_payload = json.loads(
        (result.run_dir / "transfer_metrics.json").read_text()
    )
    assert transfer_payload == {
        "schema_version": 1,
        "run_id": result.run_dir.name,
        "transfers": [],
        "aggregate": empty_transfer_metrics(),
    }
    assert transfer_payload["aggregate"] == result.summary["transfers"]
    raw_io = json.loads((result.run_dir / "raw_io.ndjson").read_text())
    assert raw_io["request_id"] == "request-000000"
    assert raw_io["input"]["token_ids"] == list(_request().prompt_token_ids)
    assert isinstance(raw_io["input"]["text"], str)
    assert raw_io["baseline_output"] is None
    assert raw_io["measured_output"] is None
    assert raw_io["failure_stage"] == "execute"
    _assert_event_envelope(result.run_dir, 2)


def test_runner_records_interruption_before_returning(tmp_path: Path) -> None:
    router = FakeRouter(KeyboardInterrupt())

    result = _run(tmp_path, router)

    assert result.exit_code == 130
    assert router.closed
    assert (result.run_dir / "summary.json").is_file()
    _assert_event_envelope(result.run_dir, 130)


def test_runner_metadata_failure_closes_event_envelope(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        runner,
        "write_run_metadata",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("metadata failed")),
    )
    router = FakeRouter()

    result = _run(tmp_path, router)

    assert result.exit_code == 2
    assert router.closed
    assert (result.run_dir / "summary.json").is_file()
    assert any(
        "metadata failed" in failure
        for failure in result.summary["correctness"]["failures"]
    )
    transfer_payload = json.loads(
        (result.run_dir / "transfer_metrics.json").read_text()
    )
    assert transfer_payload["transfers"] == []
    assert transfer_payload["aggregate"] == result.summary["transfers"]
    _assert_event_envelope(result.run_dir, 2)


def test_runner_transfer_write_failure_preserves_interrupt_status(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        RunArtifacts,
        "write_transfer_metrics",
        lambda *args: (_ for _ in ()).throw(OSError("transfer disk failed")),
    )

    result = _run(tmp_path, FakeRouter(KeyboardInterrupt()))

    assert result.exit_code == 130
    assert result.summary["correctness"]["passed"] is False
    assert result.summary["correctness"]["failures"][-1] == (
        "transfer metrics artifact: transfer disk failed"
    )
    persisted_summary = json.loads((result.run_dir / "summary.json").read_text())
    assert persisted_summary == result.summary
    _assert_event_envelope(result.run_dir, 130)


def test_runner_reports_recovery_cleanup_failure(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        runner,
        "write_run_metadata",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("metadata failed")),
    )
    router = FakeRouter(close_error=RuntimeError("close failed"))

    result = _run(tmp_path, router)

    failures = result.summary["correctness"]["failures"]
    assert "metadata failed" in failures[0]
    assert any("cleanup: close failed" in failure for failure in failures[1:])
    assert router.close_calls == 1
    _assert_event_envelope(result.run_dir, 2)


def test_runner_recovery_cleanup_interruption_updates_envelope_status(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        runner,
        "write_run_metadata",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("metadata failed")),
    )
    router = FakeRouter(close_error=KeyboardInterrupt())

    result = _run(tmp_path, router)

    assert result.exit_code == 130
    assert router.close_calls == 1
    assert any(
        "cleanup: interrupted" in failure
        for failure in result.summary["correctness"]["failures"]
    )
    _assert_event_envelope(result.run_dir, 130)


def test_runner_recovery_retries_one_shot_summary_failure(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        runner,
        "write_run_metadata",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("metadata failed")),
    )
    original_write_summary = RunArtifacts.write_summary
    calls = 0

    def fail_once(artifacts, summary):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise OSError("summary disk failed")
        original_write_summary(artifacts, summary)

    monkeypatch.setattr(RunArtifacts, "write_summary", fail_once)

    result = _run(tmp_path, FakeRouter())

    assert result.exit_code == 2
    assert calls == 2
    persisted_summary = json.loads((result.run_dir / "summary.json").read_text())
    assert persisted_summary == result.summary
    assert result.summary["correctness"]["failures"][-1] == (
        "summary artifact: summary disk failed"
    )
    transfer_payload = json.loads(
        (result.run_dir / "transfer_metrics.json").read_text()
    )
    assert transfer_payload["transfers"] == []
    assert transfer_payload["aggregate"] == result.summary["transfers"]
    _assert_event_envelope(result.run_dir, 2)


def test_runner_recovery_reports_repeated_summary_failure_without_raising(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        runner,
        "write_run_metadata",
        lambda *args, **kwargs: (_ for _ in ()).throw(KeyboardInterrupt()),
    )
    calls = 0

    def always_fail(*args):
        nonlocal calls
        calls += 1
        raise OSError("summary disk failed")

    monkeypatch.setattr(RunArtifacts, "write_summary", always_fail)

    result = _run(tmp_path, FakeRouter())

    assert result.exit_code == 130
    assert calls == 2
    assert result.summary["correctness"]["failures"][-2:] == [
        "summary artifact: summary disk failed",
        "summary artifact retry: summary disk failed",
    ]
    assert not (result.run_dir / "summary.json").exists()
    transfer_payload = json.loads(
        (result.run_dir / "transfer_metrics.json").read_text()
    )
    assert transfer_payload["transfers"] == []
    assert transfer_payload["aggregate"] == result.summary["transfers"]
    _assert_event_envelope(result.run_dir, 130)


def test_runner_summary_failure_does_not_close_router_twice(
    tmp_path: Path,
    monkeypatch,
) -> None:
    original_write_summary = RunArtifacts.write_summary
    calls = 0

    def fail_once(artifacts, summary):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("summary write failed")
        original_write_summary(artifacts, summary)

    monkeypatch.setattr(RunArtifacts, "write_summary", fail_once)
    router = FakeRouter()

    result = _run(tmp_path, router)

    assert result.exit_code == 2
    assert router.close_calls == 1
    assert (result.run_dir / "summary.json").is_file()
    assert any(
        "summary write failed" in failure
        for failure in result.summary["correctness"]["failures"]
    )
    assert len(result.transfer_metrics) == 1
    transfer_payload = json.loads(
        (result.run_dir / "transfer_metrics.json").read_text()
    )
    assert transfer_payload["transfers"] == [result.transfer_metrics[0].to_dict()]
    assert transfer_payload["aggregate"] == result.summary["transfers"]
    assert transfer_payload["aggregate"]["transfer_count"]["total"] == 1
    assert transfer_payload["aggregate"]["transferred_bytes"] == 12
    _assert_event_envelope(result.run_dir, 2)


@pytest.mark.parametrize(
    ("writer_name", "secondary_label"),
    [
        ("open_normalized_workload", "normalized workload"),
        ("open_raw_io", "raw I/O"),
    ],
)
def test_runner_preserves_primary_error_when_failure_artifact_write_fails(
    tmp_path: Path,
    monkeypatch,
    writer_name: str,
    secondary_label: str,
) -> None:
    class FailingWriter:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def write(self, record):
            raise OSError("artifact disk failed")

    monkeypatch.setattr(
        RunArtifacts,
        writer_name,
        lambda self: FailingWriter(),
    )

    result = _run(tmp_path, FakeRouter(RuntimeError("router unavailable")))

    failures = result.summary["correctness"]["failures"]
    assert "router unavailable" in failures[0]
    assert any(
        secondary_label in failure and "artifact disk failed" in failure
        for failure in failures[1:]
    )
    _assert_event_envelope(result.run_dir, 2)


@pytest.mark.parametrize(
    ("close_error", "expected_status", "failure_text"),
    [
        (RuntimeError("close failed"), 2, "cleanup: close failed"),
        (KeyboardInterrupt(), 130, "cleanup: interrupted"),
    ],
)
def test_runner_cleanup_failure_preserves_measured_transfer_summary(
    tmp_path: Path,
    close_error: BaseException,
    expected_status: int,
    failure_text: str,
) -> None:
    router = FakeRouter(close_error=close_error)

    result = _run(tmp_path, router)

    assert result.exit_code == expected_status
    assert router.close_calls == 1
    assert failure_text in result.summary["correctness"]["failures"]
    assert result.summary["correctness"]["passed"] is False
    assert result.summary["metrics"]["remote_g2_transfer"]["transferred_bytes"] == 12
    assert len(result.transfer_metrics) == 1
    transfer_payload = json.loads(
        (result.run_dir / "transfer_metrics.json").read_text()
    )
    assert transfer_payload["transfers"] == [result.transfer_metrics[0].to_dict()]
    assert transfer_payload["aggregate"] == result.summary["transfers"]
    assert transfer_payload["aggregate"]["transfer_count"] == {
        "total": 1,
        "completed": 1,
        "failed": 0,
    }
    assert transfer_payload["aggregate"]["transferred_bytes"] == 12
    _assert_event_envelope(result.run_dir, expected_status)


def test_runner_with_preattached_reporter_still_owns_artifact_envelope(
    tmp_path: Path,
) -> None:
    class RecordingSink:
        def __init__(self) -> None:
            self.records: list[dict[str, object]] = []

        def write(self, record: dict[str, object]) -> None:
            self.records.append(record)

    config = resolve_config(
        cli={"output_dir": str(tmp_path), "num_requests": 1, "osl": 3},
        environ={},
    )
    artifacts = RunArtifacts.create(config.run.output_dir, config.run.name)
    reporter = ProgressReporter(artifacts.run_id, stdout=io.StringIO())
    reporter.attach(RecordingSink())

    result = run_benchmark(
        config,
        requests=(_request(),),
        artifacts=artifacts,
        router=FakeRouter(),
        progress=reporter,
    )

    assert result.exit_code == 0
    _assert_event_envelope(result.run_dir, 0)


@pytest.mark.parametrize("failure", ["start", "attach", "complete", "end"])
def test_lifecycle_control_failure_does_not_mask_result(
    tmp_path: Path,
    monkeypatch,
    failure: str,
) -> None:
    config = resolve_config(
        cli={"output_dir": str(tmp_path), "num_requests": 1, "osl": 3},
        environ={},
    )
    artifacts = RunArtifacts.create(config.run.output_dir, config.run.name)

    class FaultReporter(ProgressReporter):
        def attach(self, sink) -> None:
            if failure == "attach":
                raise OSError("attach failed")
            super().attach(sink)

        def milestone(self, stage, message, **fields) -> None:
            if failure == "complete" and stage == "complete":
                raise OSError("complete failed")
            super().milestone(stage, message, **fields)

    if failure == "start":
        monkeypatch.setattr(
            runner,
            "write_run_start",
            lambda *args: (_ for _ in ()).throw(OSError("start failed")),
        )
    if failure == "end":
        monkeypatch.setattr(
            runner,
            "write_run_end",
            lambda *args: (_ for _ in ()).throw(OSError("end failed")),
        )
    reporter = FaultReporter(artifacts.run_id, stdout=io.StringIO())

    result = run_benchmark(
        config,
        requests=(_request(),),
        artifacts=artifacts,
        router=FakeRouter(),
        progress=reporter,
    )

    assert result.exit_code == 0
    assert result.summary["correctness"]["passed"] is True
    assert (result.run_dir / "summary.json").is_file()


@pytest.mark.parametrize("failure", ["flush", "close"])
def test_lifecycle_event_writer_failure_does_not_mask_result(
    tmp_path: Path,
    monkeypatch,
    failure: str,
) -> None:
    original_open_events = RunArtifacts.open_events

    class FaultWriter:
        def __init__(self, writer) -> None:
            self.writer = writer

        def write(self, record) -> None:
            self.writer.write(record)

        def flush(self) -> None:
            if failure == "flush":
                raise OSError("flush failed")
            self.writer.flush()

        def close(self) -> None:
            if failure == "close":
                self.writer.close()
                raise OSError("close failed")
            self.writer.close()

    monkeypatch.setattr(
        RunArtifacts,
        "open_events",
        lambda self: FaultWriter(original_open_events(self)),
    )

    result = _run(tmp_path, FakeRouter())

    assert result.exit_code == 0
    assert result.summary["correctness"]["passed"] is True


def test_lifecycle_closes_event_sink_exactly_once(
    tmp_path: Path,
    monkeypatch,
) -> None:
    original_open_events = RunArtifacts.open_events
    close_calls = 0

    class CountingWriter:
        def __init__(self, writer) -> None:
            self.writer = writer

        def write(self, record) -> None:
            self.writer.write(record)

        def flush(self) -> None:
            self.writer.flush()

        def close(self) -> None:
            nonlocal close_calls
            close_calls += 1
            self.writer.close()

    monkeypatch.setattr(
        RunArtifacts,
        "open_events",
        lambda self: CountingWriter(original_open_events(self)),
    )

    result = _run(tmp_path, FakeRouter())

    assert result.exit_code == 0
    assert close_calls == 1


def test_runner_rejects_mismatched_lifecycle_reporter(
    tmp_path: Path,
) -> None:
    config = resolve_config(
        cli={"output_dir": str(tmp_path), "num_requests": 1, "osl": 3},
        environ={},
    )
    artifacts = RunArtifacts.create(config.run.output_dir, config.run.name)
    lifecycle_reporter = ProgressReporter(
        artifacts.run_id,
        stdout=io.StringIO(),
    )
    lifecycle = runner.RunEventLifecycle(
        artifacts,
        lifecycle_reporter,
    )
    other_reporter = ProgressReporter(artifacts.run_id, stdout=io.StringIO())

    with pytest.raises(
        ValueError,
        match="lifecycle and progress must use the same reporter",
    ):
        run_benchmark(
            config,
            requests=(_request(),),
            artifacts=artifacts,
            router=FakeRouter(),
            progress=other_reporter,
            lifecycle=lifecycle,
        )

    _assert_event_envelope(artifacts.run_dir, 2)
    assert lifecycle_reporter.has_sink is False


def test_request_csv_failure_does_not_publish_unpersisted_transfer(
    tmp_path: Path,
    monkeypatch,
) -> None:
    config = resolve_config(
        cli={"output_dir": str(tmp_path), "num_requests": 1, "osl": 3},
        environ={},
    )
    artifacts = RunArtifacts.create(config.run.output_dir, config.run.name)

    def fail_request_metric(artifacts: RunArtifacts, row: dict[str, object]) -> None:
        raise RuntimeError("disk full")

    monkeypatch.setattr(
        RunArtifacts,
        "append_request_metric",
        fail_request_metric,
    )

    result = run_benchmark(
        config,
        requests=(_request(),),
        artifacts=artifacts,
        router=FakeRouter(),
    )

    assert result.exit_code == 2
    assert result.request_metrics == ()
    assert result.transfer_metrics == ()
    transfer_payload = json.loads(
        (result.run_dir / "transfer_metrics.json").read_text()
    )
    assert transfer_payload["transfers"] == []
    assert transfer_payload["aggregate"] == empty_transfer_metrics()
    assert transfer_payload["aggregate"] == result.summary["transfers"]
    assert result.summary["correctness"]["failures"][0].endswith("disk full")


def test_transfer_csv_failure_does_not_publish_unpersisted_transfer(
    tmp_path: Path,
    monkeypatch,
) -> None:
    def fail_transfer_metric(artifacts: RunArtifacts, row: dict[str, object]) -> None:
        raise RuntimeError("transfer disk full")

    monkeypatch.setattr(
        RunArtifacts,
        "append_transfer_metric",
        fail_transfer_metric,
    )

    result = _run(tmp_path, FakeRouter())

    assert result.exit_code == 2
    assert len(result.request_metrics) == 1
    assert result.transfer_metrics == ()
    with (result.run_dir / "request_metrics.csv").open(newline="") as stream:
        assert len(list(csv.DictReader(stream))) == 1
    assert not (result.run_dir / "transfer_metrics.csv").exists()
    transfer_payload = json.loads(
        (result.run_dir / "transfer_metrics.json").read_text()
    )
    assert transfer_payload["transfers"] == []
    assert transfer_payload["aggregate"] == empty_transfer_metrics()
    assert transfer_payload["aggregate"] == result.summary["transfers"]
    assert result.summary["correctness"]["failures"][0].endswith("transfer disk full")


@pytest.mark.parametrize(
    ("opener_name", "failure_label"),
    [
        ("open_execution_trace", "execution trace artifact"),
        ("open_raw_io", "raw I/O artifact"),
    ],
)
def test_late_ndjson_write_failure_preserves_measured_summary(
    tmp_path: Path,
    monkeypatch,
    opener_name: str,
    failure_label: str,
) -> None:
    original_opener = getattr(RunArtifacts, opener_name)

    class FailFirstWrite:
        def __init__(self, artifacts: RunArtifacts) -> None:
            self.writer = original_opener(artifacts)
            self.calls = 0

        def __enter__(self):
            self.writer.__enter__()
            return self

        def __exit__(self, *args):
            return self.writer.__exit__(*args)

        def write(self, record):
            self.calls += 1
            if self.calls == 1:
                raise OSError("late disk failed")
            self.writer.write(record)

    monkeypatch.setattr(
        RunArtifacts,
        opener_name,
        lambda artifacts: FailFirstWrite(artifacts),
    )

    result = _run(tmp_path, FakeRouter())

    assert result.exit_code == 2
    assert result.summary["correctness"]["failures"] == [
        f"{failure_label}: late disk failed"
    ]
    assert result.summary["run_outcome"]["requests"]["completed"] == 1
    assert result.summary["run_outcome"]["transfers"]["completed"] == 1
    assert result.summary["remote_g2"]["completed_blocks"] == 3
    assert result.summary["requests"]["worker_ttft_ns"]["count"] == 1
    assert (
        result.summary["metrics"]["target_generation"]["request_latency_ms"]["count"]
        == 1
    )
    assert result.summary["transfers"]["transfer_count"]["total"] == 1
    with (result.run_dir / "request_metrics.csv").open(newline="") as stream:
        assert len(list(csv.DictReader(stream))) == 1
    with (result.run_dir / "transfer_metrics.csv").open(newline="") as stream:
        assert len(list(csv.DictReader(stream))) == 1
    transfer_payload = json.loads(
        (result.run_dir / "transfer_metrics.json").read_text()
    )
    assert transfer_payload["transfers"] == [result.transfer_metrics[0].to_dict()]
    assert transfer_payload["aggregate"] == result.summary["transfers"]
    _assert_event_envelope(result.run_dir, 2)


@pytest.mark.parametrize(
    ("close_error", "expected_status", "failure"),
    [
        (OSError("raw close failed"), 2, "NDJSON artifact close: raw close failed"),
        (KeyboardInterrupt(), 130, "NDJSON artifact close: interrupted"),
    ],
)
def test_runner_preserves_measurement_when_ndjson_close_fails(
    tmp_path: Path,
    monkeypatch,
    close_error: BaseException,
    expected_status: int,
    failure: str,
) -> None:
    original_open_raw_io = RunArtifacts.open_raw_io

    class FailOnExit:
        def __init__(self, artifacts: RunArtifacts) -> None:
            self.writer = original_open_raw_io(artifacts)

        def __enter__(self):
            return self.writer.__enter__()

        def __exit__(self, *args):
            self.writer.__exit__(*args)
            raise close_error

    monkeypatch.setattr(
        RunArtifacts,
        "open_raw_io",
        lambda artifacts: FailOnExit(artifacts),
    )
    router = FakeRouter()

    result = _run(tmp_path, router)

    assert result.exit_code == expected_status
    assert router.close_calls == 1
    assert len(result.transfer_metrics) == 1
    assert result.summary["correctness"]["failures"] == [failure]
    transfer_payload = json.loads(
        (result.run_dir / "transfer_metrics.json").read_text()
    )
    assert transfer_payload["transfers"] == [result.transfer_metrics[0].to_dict()]
    assert transfer_payload["aggregate"] == result.summary["transfers"]
    _assert_event_envelope(result.run_dir, expected_status)


def test_runner_does_not_swallow_system_exit_from_artifact_close(
    tmp_path: Path,
    monkeypatch,
) -> None:
    original_open_raw_io = RunArtifacts.open_raw_io

    class ExitOnClose:
        def __init__(self, artifacts: RunArtifacts) -> None:
            self.writer = original_open_raw_io(artifacts)

        def __enter__(self):
            return self.writer.__enter__()

        def __exit__(self, *args):
            self.writer.__exit__(*args)
            raise SystemExit("stop")

    monkeypatch.setattr(
        RunArtifacts,
        "open_raw_io",
        lambda artifacts: ExitOnClose(artifacts),
    )
    router = FakeRouter()

    with pytest.raises(SystemExit, match="stop"):
        _run(tmp_path, router)

    assert router.close_calls == 1


def test_runner_preserves_fatal_context_when_raw_failure_marking_fails(
    tmp_path: Path,
    monkeypatch,
) -> None:
    config = resolve_config(
        cli={"output_dir": str(tmp_path), "num_requests": 1, "osl": 3},
        environ={},
    )
    artifacts = RunArtifacts.create(config.run.output_dir, config.run.name)
    (artifacts.workers_dir / "worker-0.log").write_text(
        "engine core initialization failed\n"
    )
    monkeypatch.setattr(
        runner,
        "mark_raw_io_failure",
        lambda *args: (_ for _ in ()).throw(OSError("raw mark failed")),
    )

    result = run_benchmark(
        config,
        requests=(_request(),),
        artifacts=artifacts,
        router=FakeRouter(),
    )

    assert result.exit_code == 2
    assert len(result.transfer_metrics) == 1
    assert "fatal worker log" in result.summary["correctness"]["failures"][0]
    assert result.summary["correctness"]["failures"][1] == (
        "raw I/O failure marking: raw mark failed"
    )
    transfer_payload = json.loads(
        (result.run_dir / "transfer_metrics.json").read_text()
    )
    assert transfer_payload["transfers"] == [result.transfer_metrics[0].to_dict()]
    assert transfer_payload["aggregate"] == result.summary["transfers"]


def test_runner_raw_failure_marking_interrupt_preserves_measurement(
    tmp_path: Path,
    monkeypatch,
) -> None:
    config = resolve_config(
        cli={"output_dir": str(tmp_path), "num_requests": 1, "osl": 3},
        environ={},
    )
    artifacts = RunArtifacts.create(config.run.output_dir, config.run.name)
    (artifacts.workers_dir / "worker-0.log").write_text(
        "engine core initialization failed\n"
    )
    monkeypatch.setattr(
        runner,
        "mark_raw_io_failure",
        lambda *args: (_ for _ in ()).throw(KeyboardInterrupt()),
    )
    router = FakeRouter()

    result = run_benchmark(
        config,
        requests=(_request(),),
        artifacts=artifacts,
        router=router,
    )

    assert result.exit_code == 130
    assert router.close_calls == 1
    failures = result.summary["correctness"]["failures"]
    assert "fatal worker log" in failures[0]
    assert failures[1] == "raw I/O failure marking: interrupted"
    assert len(result.transfer_metrics) == 1
    _assert_event_envelope(result.run_dir, 130)


@pytest.mark.parametrize(
    ("writer", "repeated", "expected_failures"),
    [
        (
            "transfer",
            False,
            ("transfer metrics artifact: interrupted",),
        ),
        (
            "summary",
            False,
            ("summary artifact: interrupted",),
        ),
        (
            "summary",
            True,
            (
                "summary artifact: interrupted",
                "summary artifact retry: interrupted",
            ),
        ),
    ],
)
def test_runner_artifact_publication_interrupt_returns_130(
    tmp_path: Path,
    monkeypatch,
    writer: str,
    repeated: bool,
    expected_failures: tuple[str, ...],
) -> None:
    calls = 0

    if writer == "transfer":
        monkeypatch.setattr(
            RunArtifacts,
            "write_transfer_metrics",
            lambda *args: (_ for _ in ()).throw(KeyboardInterrupt()),
        )
    else:
        original_write_summary = RunArtifacts.write_summary

        def interrupt_summary(artifacts, summary):
            nonlocal calls
            calls += 1
            if repeated or calls == 1:
                raise KeyboardInterrupt
            original_write_summary(artifacts, summary)

        monkeypatch.setattr(
            RunArtifacts,
            "write_summary",
            interrupt_summary,
        )
    router = FakeRouter()

    result = _run(tmp_path, router)

    assert result.exit_code == 130
    assert router.close_calls == 1
    assert tuple(result.summary["correctness"]["failures"]) == expected_failures
    assert len(result.transfer_metrics) == 1
    if writer == "summary":
        transfer_payload = json.loads(
            (result.run_dir / "transfer_metrics.json").read_text()
        )
        assert transfer_payload["transfers"] == [result.transfer_metrics[0].to_dict()]
    _assert_event_envelope(result.run_dir, 130)


@pytest.mark.parametrize("failure_mode", ["create", "close"])
def test_runner_recovery_raw_io_interrupt_returns_130(
    tmp_path: Path,
    monkeypatch,
    failure_mode: str,
) -> None:
    monkeypatch.setattr(
        runner,
        "write_run_metadata",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("metadata failed")),
    )

    class InterruptOnClose:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            raise KeyboardInterrupt

        def write(self, record):
            pass

    if failure_mode == "create":
        monkeypatch.setattr(
            RunArtifacts,
            "open_raw_io",
            lambda *args: (_ for _ in ()).throw(KeyboardInterrupt()),
        )
    else:
        monkeypatch.setattr(
            RunArtifacts,
            "open_raw_io",
            lambda *args: InterruptOnClose(),
        )
    router = FakeRouter()

    result = _run(tmp_path, router)

    assert result.exit_code == 130
    assert router.close_calls == 1
    failures = result.summary["correctness"]["failures"]
    assert "metadata failed" in failures[0]
    assert failures[1] == "raw I/O artifact: interrupted"
    transfer_payload = json.loads(
        (result.run_dir / "transfer_metrics.json").read_text()
    )
    assert transfer_payload["transfers"] == []
    assert transfer_payload["aggregate"] == result.summary["transfers"]
    _assert_event_envelope(result.run_dir, 130)


def test_runner_fatal_log_preserves_cleanup_interrupt_status(
    tmp_path: Path,
) -> None:
    config = resolve_config(
        cli={"output_dir": str(tmp_path), "num_requests": 1, "osl": 3},
        environ={},
    )
    artifacts = RunArtifacts.create(config.run.output_dir, config.run.name)
    (artifacts.workers_dir / "worker-0.log").write_text(
        "engine core initialization failed\n"
    )
    router = FakeRouter(close_error=KeyboardInterrupt())

    result = run_benchmark(
        config,
        requests=(_request(),),
        artifacts=artifacts,
        router=router,
    )

    assert result.exit_code == 130
    assert router.close_calls == 1
    failures = result.summary["correctness"]["failures"]
    assert failures[0] == "cleanup: interrupted"
    assert "fatal worker log" in failures[1]
    transfer_payload = json.loads(
        (result.run_dir / "transfer_metrics.json").read_text()
    )
    assert transfer_payload["transfers"] == [result.transfer_metrics[0].to_dict()]
    assert transfer_payload["aggregate"] == result.summary["transfers"]
    raw_io = json.loads((result.run_dir / "raw_io.ndjson").read_text())
    assert raw_io["failure_stage"] == "worker_log"
    _assert_event_envelope(result.run_dir, 130)


@pytest.mark.parametrize("completion_latency_ns", [None, 0, -1])
def test_runner_leaves_unmeasured_transfer_bandwidth_blank(
    tmp_path: Path,
    completion_latency_ns: int | None,
) -> None:
    result = _run(
        tmp_path,
        FakeRouter(completion_latency_ns=completion_latency_ns),
    )

    with (result.run_dir / "transfer_metrics.csv").open(newline="") as stream:
        row = next(csv.DictReader(stream))
    assert row["bandwidth_bytes_per_second"] == ""


def test_runner_records_the_prompt_selected_by_residency(tmp_path: Path) -> None:
    selected = tuple(range(100, 158))

    result = _run(tmp_path, FakeRouter(selected_prompt=selected))

    workload = json.loads((result.run_dir / "normalized_workload.ndjson").read_text())
    assert workload["prompt_token_ids"] == list(selected)
    assert workload["isl"] == len(selected)


@pytest.mark.parametrize(
    ("verbosity", "stream_logs"),
    [(0, False), (1, True), (2, True)],
)
def test_dynamo_router_streams_both_workers_at_verbose_levels(
    tmp_path: Path,
    verbosity: int,
    stream_logs: bool,
) -> None:
    config = resolve_config(
        cli={"vllm_dir": str(Path(__file__).parents[3])},
        environ={},
    )
    launches = []
    source = SimpleNamespace()
    target_launch = RuntimeError("stop after target launch")

    class Environment:
        def __init__(self, path: Path) -> None:
            self.path = path

        def start(self) -> None:
            pass

    def start_worker(harness_config, worker_index, label, *, verbose=False):
        launches.append((worker_index, label, verbose))
        if worker_index == 1:
            raise target_launch
        return source

    deps = replace(
        default_dynamo_router_dependencies(),
        environment_cls=Environment,
        build_router=lambda block_size: object(),
        worker_ids=lambda router: set(),
        start_worker=start_worker,
        wait_for_worker_ids=lambda router, count, workers: {101},
        wait_for_endpoint_instance_ids=lambda router, endpoint, count, workers: {201},
        tokenize_fill_prompts=lambda model: ([1],),
        generate=lambda config, router, prompt, worker_id: ((7,), [], (), 0),
        wait_for_host_only_candidate=lambda router, candidates, worker_id: ([1], {}),
    )

    router = DynamoExecutionRouter(
        config,
        SimpleNamespace(workers_dir=tmp_path / "workers"),
        verbosity=verbosity,
        deps=deps,
    )

    assert router.verbosity == verbosity
    with pytest.raises(RuntimeError, match="stop after target launch"):
        router.execute(_request())

    assert launches == [(0, "A", stream_logs), (1, "B", stream_logs)]


def test_dynamo_execution_helpers_parse_generation_and_overlap() -> None:
    from benchmarks.kvccbench.kvccbench.routers.dynamo.execution import (
        finish_reason,
        target_cache_hit_blocks,
    )

    assert (
        finish_reason(
            [
                {"finish_reason": "stop"},
                {"finish_reason": None},
                {"finish_reason": "length"},
            ]
        )
        == "length"
    )
    assert finish_reason([{"finish_reason": None}]) is None
    assert target_cache_hit_blocks(
        {"device_blocks": 1, "host_pinned_extension_blocks": 2}
    ) == (1, 2)


def test_target_cache_hit_blocks_accepts_nonnegative_integer_fields() -> None:
    assert target_cache_hit_blocks(
        {"device_blocks": 1, "host_pinned_extension_blocks": 2}
    ) == (1, 2)


@pytest.mark.parametrize(
    ("row", "field"),
    [
        ({"host_pinned_extension_blocks": 0}, "device_blocks"),
        ({"device_blocks": 0}, "host_pinned_extension_blocks"),
        (
            {"device_blocks": True, "host_pinned_extension_blocks": 0},
            "device_blocks",
        ),
        (
            {"device_blocks": 0.5, "host_pinned_extension_blocks": 0},
            "device_blocks",
        ),
        (
            {"device_blocks": -1, "host_pinned_extension_blocks": 0},
            "device_blocks",
        ),
    ],
)
def test_target_cache_hit_blocks_rejects_invalid_overlap_fields(
    row: dict[str, object],
    field: str,
) -> None:
    with pytest.raises(HarnessFailure, match=field):
        target_cache_hit_blocks(row)


@pytest.mark.parametrize(
    "failure_mode",
    ["none", "validation", "evidence", "interrupt", "generate"],
)
def test_dynamo_router_attaches_target_cache_evidence(
    tmp_path: Path,
    failure_mode: str,
) -> None:
    key_a = "01" * 32
    key_b = "02" * 32
    planned_hashes = [
        72_340_172_838_076_673,
        144_680_345_676_153_346,
        217_020_518_514_230_019,
    ]
    config = resolve_config(
        cli={"vllm_dir": str(Path(__file__).parents[3])},
        environ={},
    )
    source = SimpleNamespace(log_text=lambda: "source")

    def target_log_text():
        if failure_mode == "evidence":
            raise OSError("target log unavailable")
        if failure_mode == "interrupt":
            raise KeyboardInterrupt
        if failure_mode == "generate":
            return "pretransfer"
        return "target"

    target = SimpleNamespace(log_text=target_log_text)
    launches = iter((source, target))
    worker_sets = iter(({101}, {101, 202}))
    prompt = list(range(49))
    generations: Iterator[
        tuple[tuple[int, ...], list[dict[str, str]], tuple[int, ...], int]
    ] = iter(
        (
            ((7, 8, 9), [], (), 0),
            ((7, 8, 9), [{"finish_reason": "length"}], (120, 150, 210), 100),
        )
    )

    generation_count = 0

    def generate(*args):
        nonlocal generation_count
        generation_count += 1
        if failure_mode == "generate" and generation_count == 2:
            raise RuntimeError("target generation failed")
        return next(generations)

    target_records = [
        {"operation": "deliver", "ts_ns": 10, "wall_time_ns": 1_000},
        {
            "operation": "poll_completed",
            "ts_ns": 25,
            "wall_time_ns": 1_020,
        },
    ]
    failure_records = [
        {
            "operation": "router_decision",
            "plan": {"block_hashes": planned_hashes},
        },
        {
            "operation": "deliver",
            "op_handle": "op-1",
            "blocks": [
                {"key": key_a, "size": 4},
                {"key": key_b, "size": 6},
            ],
            "ts_ns": 10,
            "wall_time_ns": 1_000,
        },
        {
            "operation": "poll_completed",
            "results": [
                {
                    "op_handle": "op-1",
                    "entries": {key_a: True, key_b: False},
                }
            ],
            "ts_ns": 25,
            "wall_time_ns": 1_020,
        },
    ]

    def validate(*args, **kwargs):
        if failure_mode not in {"none", "generate"}:
            raise HarnessFailure("checksum evidence does not match")
        return TransferEvidence(
            "request-0",
            3,
            3,
            16,
            True,
            {"block_hashes": planned_hashes},
        )

    deps = _dynamo_deps(
        environment_cls=NoopDynamoEnvironment,
        build_router=lambda block_size: object(),
        worker_ids=lambda router: set(),
        start_worker=lambda *args, **kwargs: next(launches),
        wait_for_worker_ids=lambda *args: next(worker_sets),
        tokenize_fill_prompts=lambda model: (prompt,),
        generate=generate,
        wait_for_host_only_candidate=lambda *args: (prompt, {}),
        overlap_scores=lambda *args: object(),
        worker_overlap=lambda scores, worker_id: (
            {"device_blocks": 0, "host_pinned_extension_blocks": 3}
            if worker_id == 101
            else {"device_blocks": 0, "host_pinned_extension_blocks": 0}
        ),
        wait_for_operation=lambda *args, **kwargs: target_records,
        parse_probe_records=lambda text: (
            failure_records
            if text == "target"
            else ([failure_records[0]] if text == "pretransfer" else [])
        ),
        validate_transfer_evidence=validate,
        decode_token_ids=lambda model, token_ids: "decoded",
    )

    progress = RecordingProgress()
    router = DynamoExecutionRouter(
        config,
        SimpleNamespace(workers_dir=tmp_path / "workers"),
        progress=progress,
        deps=deps,
    )
    if failure_mode == "generate":
        with pytest.raises(RuntimeError, match="target generation failed"):
            router.execute(_request())
        return
    if failure_mode != "none":
        with pytest.raises(
            TransferExecutionFailure,
            match="checksum evidence does not match",
        ) as raised:
            router.execute(_request())
        if failure_mode == "interrupt":
            assert raised.value.transfer_metric is None
            assert raised.value.evidence_interrupted is True
            return
        if failure_mode == "evidence":
            assert raised.value.transfer_metric is None
            assert isinstance(raised.value.evidence_error, OSError)
            assert str(raised.value.evidence_error) == "target log unavailable"
            return
        metric = raised.value.transfer_metric
        assert metric.status == "failed"
        assert metric.remote_blocks_planned == 3
        assert metric.remote_blocks_completed == 1
        assert metric.transfer_bytes == 4
        assert metric.completion_latency_ns == 15
        return

    result = router.execute(_request())

    assert result.cacheable_prompt_blocks == 3
    assert result.g1_hit_blocks == 0
    assert result.local_g2_hit_blocks == 0
    assert result.completion_latency_ns == 15
    assert result.transfer_start_wall_time_ns == 1_000
    assert result.transfer_completion_wall_time_ns == 1_020
    assert [stage for stage, _ in progress.stages] == [
        "setup",
        "source-startup",
        "source-startup",
        "source-cache",
        "source-cache",
        "target-startup",
        "target-startup",
        "target-cache",
        "execution",
        "execution",
    ]


@pytest.mark.parametrize(
    ("remote_ratio", "remote_blocks"),
    [(0.0, 0), (0.5, 8)],
)
def test_dynamo_router_reuses_four_worker_pool_and_maps_runtime_ids(
    tmp_path: Path,
    remote_ratio: float,
    remote_blocks: int,
) -> None:
    config = resolve_config(
        cli={
            "vllm_dir": str(Path(__file__).parents[3]),
            "osl": 2,
            "num_workers": 4,
            "worker_gpus": "0,1,2,3",
            "num_requests": 2,
            "warmup_requests": 0,
            "remote_g2_ratio": remote_ratio,
        },
        environ={},
    )
    config = _validated_scenario_config(config)
    requests = build_scenario_requests(config, range(1000, 2000))
    runtime_ids = (101, 202, 303, 404)
    registered: set[int] = set()
    wait_results = iter(tuple(set(runtime_ids[:count]) for count in range(1, 5)))
    starts: list[int] = []
    resources = []
    prompt_sources: dict[tuple[int, ...], int] = {}

    class Resource:
        def __init__(self, worker_id=None):
            self.worker_id = worker_id
            self.label = "router" if worker_id is None else f"worker-{worker_id}"
            self.process = SimpleNamespace(poll=lambda: None)
            self.closed = 0
            resources.append(self)

        def log_text(self):
            return ""

        def close(self):
            self.closed += 1

    dynamo_router_resource = Resource()

    def start_worker(config, worker_id, label, *, verbose=False):
        starts.append(worker_id)
        return Resource(worker_id)

    def wait_for_ids(router, expected_count, workers):
        ids = next(wait_results)
        registered.clear()
        registered.update(ids)
        return ids

    def generate(
        config,
        router,
        token_ids,
        worker_id,
        *,
        extra_args=None,
        seed=0,
    ):
        if extra_args is None and tuple(token_ids) not in prompt_sources:
            prompt_sources[tuple(token_ids)] = worker_id
        return (7, 8), [{"finish_reason": "length"}], (120, 150), 100

    def scores(router, token_ids):
        source = prompt_sources[tuple(token_ids)]
        return {
            worker_id: {
                "device_blocks": 0,
                "host_pinned_extension_blocks": (16 if worker_id == source else 0),
            }
            for worker_id in runtime_ids
        }

    def wait_for_control_ids(router, endpoint_name, expected_count, workers):
        return set(runtime_ids[:expected_count])

    def wait_for_router_plan(worker, **kwargs):
        return {
            "source_control_endpoint": kwargs["source_endpoint"],
            "block_hashes": list(range(kwargs["expected_blocks"])),
            "target_cached_prefix_blocks": 0,
        }

    def validate_transfer(*args, expected_plan=None, **kwargs):
        return TransferEvidence(
            "request",
            len(expected_plan["block_hashes"]),
            len(expected_plan["block_hashes"]),
            64,
            True,
            expected_plan,
        )

    deps = _dynamo_deps(
        environment_cls=NoopDynamoEnvironment,
        build_router=lambda block_size: dynamo_router_resource,
        worker_ids=lambda current_router: set(registered),
        start_worker=start_worker,
        wait_for_worker_ids=wait_for_ids,
        wait_for_endpoint_instance_ids=wait_for_control_ids,
        clear_worker_cache=lambda router, worker_id: None,
        compute_router_block_hashes=lambda token_ids, block_size: tuple(range(17)),
        generate=generate,
        wait_for_host_only=lambda router, token_ids, worker_id: {
            "device_blocks": 0,
            "host_pinned_extension_blocks": 16,
        },
        overlap_scores=scores,
        worker_overlap=lambda rows, worker_id: rows[worker_id],
        wait_for_operation=lambda *args, **kwargs: [
            {"operation": "deliver", "ts_ns": 10, "wall_time_ns": 1_000},
            {
                "operation": "poll_completed",
                "ts_ns": 25,
                "wall_time_ns": 1_020,
            },
        ],
        wait_for_router_plan=wait_for_router_plan,
        parse_probe_records=lambda text: [],
        validate_transfer_evidence=validate_transfer,
        decode_token_ids=lambda model, token_ids: "decoded",
    )

    router = DynamoExecutionRouter(
        config,
        SimpleNamespace(workers_dir=tmp_path / "workers"),
        deps=deps,
    )
    router.start()
    router.start()
    prepared = tuple(router.prepare(request) for request in requests)
    router.validate_prepared_batch(prepared)
    results = tuple(router.execute(request) for request in prepared)

    assert starts == [0, 1, 2, 3]
    assert set(router.router_worker_ids) == {0, 1, 2, 3}
    assert set(router.router_worker_ids.values()) == set(runtime_ids)
    assert all(
        len(result.prepared.remote_block_hashes) == remote_blocks for result in results
    )
    assert all((result.evidence is None) is (remote_blocks == 0) for result in results)
    assert router.is_healthy()

    router.close()
    router.close()
    assert [resource.closed for resource in resources] == [1] * len(resources)


def test_runner_executes_warmups_and_measurements_with_bounded_concurrency(
    tmp_path: Path,
) -> None:
    config = resolve_config(
        cli={
            "vllm_dir": str(Path(__file__).parents[3]),
            "output_dir": str(tmp_path),
            "osl": 2,
            "num_requests": 100,
            "warmup_requests": 10,
            "concurrency": 8,
            "remote_g2_ratio": 0.5,
        },
        environ={},
    )
    config = _validated_scenario_config(config)
    requests = build_scenario_requests(config, range(1000, 2000))
    artifacts = RunArtifacts.create(tmp_path, "multi")

    class Router:
        def __init__(self):
            self.start_calls = 0
            self.close_calls = 0
            self.prepared = []
            self.active = 0
            self.maximum_active = 0
            self.lock = threading.Lock()

        def start(self):
            self.start_calls += 1

        def prepare(self, request):
            prepared = PreparedRequest(
                scenario=request,
                prompt_token_ids=request.prompt_token_ids,
                prompt_text="prompt",
                baseline_output_ids=(7, 8),
                baseline_output_text="baseline",
                full_block_hashes=tuple(range(16)),
                remote_block_hashes=tuple(range(8)),
                source_control_endpoint="tcp://127.0.0.1:23280",
                preparation_latency_ns=10,
            )
            self.prepared.append(prepared)
            return prepared

        def validate_prepared_batch(self, prepared):
            assert len(self.prepared) >= len(prepared)

        def execute(self, prepared):
            with self.lock:
                self.active += 1
                self.maximum_active = max(self.maximum_active, self.active)
            time.sleep(0.002)
            with self.lock:
                self.active -= 1
            schedule = prepared.scenario.schedule
            return ExecutionResult(
                request_id=prepared.request_id,
                source_worker_id=schedule.source_worker_id,
                target_worker_id=schedule.target_worker_id,
                prompt_token_ids=prepared.prompt_token_ids,
                prompt_text=prepared.prompt_text,
                baseline_output_ids=prepared.baseline_output_ids,
                baseline_output_text=prepared.baseline_output_text,
                remote_output_ids=prepared.baseline_output_ids,
                remote_output_text="measured",
                finish_reason="length",
                token_timestamps_ns=(120, 150),
                generation_start_ns=100,
                coordinator_latency_ns=50,
                completion_latency_ns=15,
                transfer_start_wall_time_ns=1_000,
                transfer_completion_wall_time_ns=1_020,
                evidence=TransferEvidence(
                    prepared.request_id,
                    8,
                    8,
                    64,
                    True,
                    {
                        "source_control_endpoint": (prepared.source_control_endpoint),
                        "block_hashes": list(prepared.remote_block_hashes),
                    },
                ),
                cacheable_prompt_blocks=16,
                g1_hit_blocks=0,
                local_g2_hit_blocks=0,
                prepared=prepared,
            )

        def is_healthy(self):
            return True

        def close(self):
            self.close_calls += 1

    router = Router()

    result = run_benchmark(
        config,
        requests=requests,
        artifacts=artifacts,
        router=router,
    )

    assert result.exit_code == 0
    assert router.start_calls == 1
    assert router.close_calls == 1
    assert len(router.prepared) == 110
    assert len(result.request_metrics) == 100
    assert router.maximum_active == 2
    assert all(
        metric.request_id.startswith("request-") for metric in result.request_metrics
    )
    assert all(
        metric.phase == "measured"
        and metric.requested_remote_ratio == 0.5
        and metric.achieved_remote_ratio == 0.5
        for metric in result.request_metrics
    )
    assert result.summary["timing"]["preparation_time_ns"] > 0
    assert result.summary["timing"]["online_execution_time_ns"] > 0
    assert result.summary["timing"]["scenario_time_ns"] > 0
    assert set(result.summary["worker_metrics"]) == {"0", "1"}
    assert set(result.summary["pair_metrics"]) == {"0->1", "1->0"}
    assert result.summary["run_outcome"]["warmups"] == {
        "expected": 10,
        "completed": 10,
    }
    request_rows = list(
        csv.DictReader(artifacts.request_metrics_path.open(encoding="utf-8"))
    )
    assert len(request_rows) == 100
    assert {row["phase"] for row in request_rows} == {"measured"}
    trace_record = json.loads(
        artifacts.execution_trace_path.read_text(encoding="utf-8").splitlines()[0]
    )
    assert trace_record["phase"] == "warmup"
    assert trace_record["cacheable_prompt_blocks"] == 16
    assert trace_record["requested_remote_ratio"] == 0.5
    raw_record = json.loads(
        artifacts.raw_io_path.read_text(encoding="utf-8").splitlines()[0]
    )
    assert raw_record["source_worker_id"] in {0, 1}
    assert raw_record["target_worker_id"] in {0, 1}
    assert raw_record["requested_remote_ratio"] == 0.5
    assert raw_record["cache_hits"] == {
        "cacheable_prompt_blocks": 16,
        "g1_hit_blocks": 0,
        "local_g2_hit_blocks": 0,
        "remote_g2_hit_blocks": 8,
        "miss_blocks": 8,
    }


def test_persistent_runner_summary_records_assignment_profile(tmp_path: Path) -> None:
    config = _validated_scenario_config(
        resolve_config(
            cli={
                "vllm_dir": str(Path(__file__).parents[3]),
                "output_dir": str(tmp_path),
                "osl": 2,
                "num_requests": 1,
                "warmup_requests": 0,
                "concurrency": 1,
                "remote_g2_ratio": 0.0,
            },
            environ={},
        )
    )
    config = validate_scenario_config(
        replace(
            config,
            workload=replace(
                config.workload,
                assignment_enabled=True,
                assignment_group_id="g",
                assignment_source_worker_id=0,
                assignment_target_worker_id=1,
                assignment_local_tier="g1",
                assignment_local_blocks=4,
                assignment_remote_blocks=2,
            ),
        )
    )
    requests = build_scenario_requests(config, range(1000, 2000))
    artifacts = RunArtifacts.create(tmp_path, "assignment-summary")

    class Router:
        def start(self) -> None:
            pass

        def prepare(self, request) -> PreparedRequest:
            full_hashes = tuple(range(config.workload.cacheable_prompt_blocks))
            start = request.schedule.remote_block_start
            end = start + request.schedule.remote_block_count
            return PreparedRequest(
                scenario=request,
                prompt_token_ids=request.prompt_token_ids,
                prompt_text="prompt",
                baseline_output_ids=(7, 8),
                baseline_output_text="baseline",
                full_block_hashes=full_hashes,
                remote_block_hashes=full_hashes[start:end],
                source_control_endpoint="tcp://127.0.0.1:23280",
                preparation_latency_ns=10,
            )

        def validate_prepared_batch(self, prepared) -> None:
            pass

        def execute(self, prepared) -> ExecutionResult:
            schedule = prepared.scenario.schedule
            return ExecutionResult(
                request_id=prepared.request_id,
                source_worker_id=schedule.source_worker_id,
                target_worker_id=schedule.target_worker_id,
                prompt_token_ids=prepared.prompt_token_ids,
                prompt_text=prepared.prompt_text,
                baseline_output_ids=prepared.baseline_output_ids,
                baseline_output_text=prepared.baseline_output_text,
                remote_output_ids=prepared.baseline_output_ids,
                remote_output_text="measured",
                finish_reason="length",
                token_timestamps_ns=(120, 150),
                generation_start_ns=100,
                coordinator_latency_ns=50,
                completion_latency_ns=15,
                transfer_start_wall_time_ns=1_000,
                transfer_completion_wall_time_ns=1_020,
                evidence=TransferEvidence(
                    prepared.request_id,
                    2,
                    2,
                    64,
                    True,
                    {"block_hashes": list(prepared.remote_block_hashes)},
                ),
                cacheable_prompt_blocks=config.workload.cacheable_prompt_blocks,
                g1_hit_blocks=4,
                local_g2_hit_blocks=0,
                prepared=prepared,
            )

        def is_healthy(self) -> bool:
            return True

        def close(self) -> None:
            pass

    result = run_benchmark(
        config,
        requests=requests,
        artifacts=artifacts,
        router=Router(),
    )

    assert result.exit_code == 0
    assert result.summary["assignment_profile"] == {
        "enabled": True,
        "group_id": "g",
        "source_worker_id": 0,
        "target_worker_id": 1,
        "local_tier": "g1",
        "local_blocks": 4,
        "remote_blocks": 2,
        "miss_blocks": 10,
        "remote_block_start": 4,
        "cacheable_prompt_blocks": 16,
        "block_size": 16,
    }


@pytest.mark.parametrize("worker_count", (2, 4))
def test_runner_uses_exact_batches_independent_of_worker_count(
    tmp_path: Path,
    worker_count: int,
) -> None:
    config = resolve_config(
        cli={
            "vllm_dir": str(Path(__file__).parents[3]),
            "output_dir": str(tmp_path),
            "osl": 2,
            "num_requests": 5,
            "warmup_requests": 0,
            "concurrency": 2,
            "remote_g2_ratio": 0.5,
            "num_workers": worker_count,
            "worker_gpus": ",".join(str(index) for index in range(worker_count)),
        },
        environ={},
    )
    config = _validated_scenario_config(config)
    config = validate_scenario_config(
        replace(
            config,
            workload=replace(config.workload, preparation_batch_size=2),
        )
    )
    requests = build_scenario_requests(config, range(1000, 2000))

    class Router:
        def __init__(self) -> None:
            self.validated_batch_sizes: list[int] = []

        def start(self) -> None:
            pass

        def prepare(self, request) -> PreparedRequest:
            return PreparedRequest(
                scenario=request,
                prompt_token_ids=request.prompt_token_ids,
                prompt_text="prompt",
                baseline_output_ids=(7, 8),
                baseline_output_text="baseline",
                full_block_hashes=tuple(range(16)),
                remote_block_hashes=tuple(range(8)),
                source_control_endpoint="tcp://127.0.0.1:23280",
                preparation_latency_ns=10,
            )

        def validate_prepared_batch(self, prepared) -> None:
            self.validated_batch_sizes.append(len(prepared))

        def execute(self, prepared) -> ExecutionResult:
            raise RuntimeError(f"expected test failure for {prepared.request_id}")

        def is_healthy(self) -> bool:
            return True

        def close(self) -> None:
            pass

    router = Router()
    result = run_benchmark(
        config,
        requests=requests,
        artifacts=RunArtifacts.create(tmp_path, f"batch-{worker_count}"),
        router=router,
    )

    assert result.exit_code == 2
    assert router.validated_batch_sizes == [2, 2, 1]


def test_persistent_runner_records_recoverable_measured_failure(
    tmp_path: Path,
) -> None:
    config = _validated_scenario_config(
        resolve_config(
            cli={
                "vllm_dir": str(Path(__file__).parents[3]),
                "output_dir": str(tmp_path),
                "osl": 2,
                "num_requests": 2,
                "warmup_requests": 0,
                "concurrency": 2,
                "remote_g2_ratio": 0.5,
            },
            environ={},
        )
    )
    requests = build_scenario_requests(config, range(1000, 2000))
    artifacts = RunArtifacts.create(tmp_path, "recoverable")

    class Router:
        def __init__(self):
            self.executed = []

        def start(self):
            pass

        def prepare(self, request):
            return PreparedRequest(
                scenario=request,
                prompt_token_ids=request.prompt_token_ids,
                prompt_text="prompt",
                baseline_output_ids=(7, 8),
                baseline_output_text="baseline",
                full_block_hashes=tuple(range(16)),
                remote_block_hashes=tuple(range(8)),
                source_control_endpoint="tcp://127.0.0.1:23280",
                preparation_latency_ns=10,
            )

        def validate_prepared_batch(self, prepared):
            pass

        def execute(self, prepared):
            self.executed.append(prepared.request_id)
            if prepared.request_id == "request-000000":
                raise RuntimeError("request failed")
            schedule = prepared.scenario.schedule
            return ExecutionResult(
                request_id=prepared.request_id,
                source_worker_id=schedule.source_worker_id,
                target_worker_id=schedule.target_worker_id,
                prompt_token_ids=prepared.prompt_token_ids,
                prompt_text=prepared.prompt_text,
                baseline_output_ids=prepared.baseline_output_ids,
                baseline_output_text=prepared.baseline_output_text,
                remote_output_ids=prepared.baseline_output_ids,
                remote_output_text="measured",
                finish_reason="length",
                token_timestamps_ns=(120, 150),
                generation_start_ns=100,
                coordinator_latency_ns=50,
                completion_latency_ns=15,
                transfer_start_wall_time_ns=1_000,
                transfer_completion_wall_time_ns=1_020,
                evidence=TransferEvidence(
                    prepared.request_id,
                    8,
                    8,
                    64,
                    True,
                    {
                        "source_control_endpoint": (prepared.source_control_endpoint),
                        "block_hashes": list(prepared.remote_block_hashes),
                    },
                ),
                cacheable_prompt_blocks=16,
                g1_hit_blocks=0,
                local_g2_hit_blocks=0,
                prepared=prepared,
            )

        def is_healthy(self):
            return True

        def close(self):
            pass

    router = Router()

    result = run_benchmark(
        config,
        requests=requests,
        artifacts=artifacts,
        router=router,
    )

    assert result.exit_code == 2
    assert set(router.executed) == {
        "request-000000",
        "request-000001",
    }
    assert [metric.status for metric in result.request_metrics] == [
        "failed",
        "completed",
    ]
    assert (
        sum(
            group["assigned_requests"]
            for group in result.summary["worker_metrics"].values()
        )
        == 2
    )
    assert (
        sum(
            group["failed_requests"]
            for group in result.summary["worker_metrics"].values()
        )
        == 1
    )
    failed_raw = json.loads(
        artifacts.raw_io_path.read_text(encoding="utf-8").splitlines()[0]
    )
    assert failed_raw["phase"] == "measured"
    assert failed_raw["source_worker_id"] == 0
    assert failed_raw["target_worker_id"] == 1
