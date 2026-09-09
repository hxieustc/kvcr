# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from benchmarks.kvccbench.kvccbench import cli
from benchmarks.kvccbench.kvccbench.commands import run as run_command
from benchmarks.kvccbench.kvccbench.metrics import (
    empty_metrics,
    empty_transfer_metrics,
)
from benchmarks.kvccbench.kvccbench.reporting import render_summary
from benchmarks.kvccbench.kvccbench.routers.common.evidence import TransferEvidence
from benchmarks.kvccbench.kvccbench.run import runner
from benchmarks.kvccbench.kvccbench.run.runner import ExecutionResult
from benchmarks.kvccbench.kvccbench.worker.hardware import GPUInfo, HardwareInventory


class FakeRouter:
    instances: list[FakeRouter] = []
    execute_error: BaseException | None = None
    mismatch = False
    fatal_line: str | None = None
    selected_routers: list[str] = []
    init_error: BaseException | None = None

    def __init__(self, config, artifacts, *, verbosity: int = 0, progress=None) -> None:
        if self.init_error is not None:
            raise self.init_error
        self.config = config
        self.artifacts = artifacts
        self.verbosity = verbosity
        self.progress = progress
        self.closed = False
        type(self).instances.append(self)
        if self.fatal_line is not None:
            (artifacts.workers_dir / "worker-0.log").write_text(self.fatal_line)

    def execute(self, request) -> ExecutionResult:
        if self.execute_error is not None:
            raise self.execute_error
        output = tuple(range(request.max_tokens))
        remote = (999,) + output[1:] if self.mismatch else output
        return ExecutionResult(
            request_id=request.request_id,
            source_worker_id=1,
            target_worker_id=2,
            prompt_token_ids=request.prompt_token_ids,
            prompt_text="fake input",
            baseline_output_ids=output,
            baseline_output_text="fake baseline",
            remote_output_ids=remote,
            remote_output_text="fake measured",
            finish_reason="length",
            token_timestamps_ns=tuple(
                200 + index * 10 for index in range(request.max_tokens)
            ),
            generation_start_ns=100,
            coordinator_latency_ns=500,
            completion_latency_ns=50,
            transfer_start_wall_time_ns=1_000,
            transfer_completion_wall_time_ns=1_020,
            evidence=TransferEvidence(
                request_id="engine-request",
                planned_blocks=1,
                completed_blocks=1,
                transferred_bytes=4,
                checksums_match=True,
                plan={"block_hashes": [1]},
            ),
            cacheable_prompt_blocks=3,
            g1_hit_blocks=1,
            local_g2_hit_blocks=1,
        )

    def close(self) -> None:
        self.closed = True


@pytest.fixture(autouse=True)
def fake_router(monkeypatch):
    FakeRouter.instances = []
    FakeRouter.execute_error = None
    FakeRouter.mismatch = False
    FakeRouter.fatal_line = None
    FakeRouter.selected_routers = []
    FakeRouter.init_error = None

    def load_router(name):
        FakeRouter.selected_routers.append(name)
        return FakeRouter

    monkeypatch.setattr(run_command, "_load_router_class", load_router)
    monkeypatch.setattr(
        run_command,
        "probe_gpu_inventory",
        lambda indices: HardwareInventory(
            gpus=tuple(GPUInfo(index, "Fake GPU", 24 * 1024**3) for index in indices),
            available=True,
        ),
    )


def _args(tmp_path: Path) -> list[str]:
    config_path = tmp_path / "config.toml"
    config_path.write_text(
        """
[model]
max_model_len = 288

[cache]
num_gpu_blocks_override = 19

[workload]
shared_prefix_ratio = 0.0
cacheable_prompt_blocks = 16
preparation_batch_size = 1
""".lstrip()
    )
    return [
        "run",
        "--config",
        str(config_path),
        "--output-dir",
        str(tmp_path),
        "--isl",
        "272",
        "--osl",
        "2",
        "--num-requests",
        "1",
        "--warmup-requests",
        "0",
        "--concurrency",
        "1",
        "--remote-g2-ratio",
        "1.0",
    ]


def _only_run_dir(output_dir: Path) -> Path:
    run_dirs = sorted(path for path in output_dir.iterdir() if path.is_dir())
    assert len(run_dirs) == 1
    return run_dirs[0]


def _assert_no_serialized_result(output: str) -> None:
    result_keys = {"metrics", "correctness"}
    for line in output.splitlines():
        if not line.strip():
            continue
        try:
            candidate = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(candidate, dict):
            assert result_keys.isdisjoint(candidate)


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


@pytest.mark.parametrize(
    "output",
    (
        "{status} preparing dashboard",
        'Human-readable "metrics" and "correctness" labels',
        '["metrics", "correctness"]',
        '{"status": "ok"}',
    ),
)
def test_stdout_guard_accepts_non_result_text(output: str) -> None:
    _assert_no_serialized_result(output)


def test_stdout_guard_rejects_json_before_summary(
    tmp_path: Path, capsys, monkeypatch
) -> None:
    original_render_summary = run_command.render_summary

    def render_summary_with_json(run_dir, summary):
        serialized = json.dumps({"metrics": {}, "correctness": {}})
        return f"{serialized}\n{original_render_summary(run_dir, summary)}"

    monkeypatch.setattr(run_command, "render_summary", render_summary_with_json)

    assert cli.main(_args(tmp_path)) == 0
    output = capsys.readouterr().out.rstrip()
    with pytest.raises(AssertionError):
        _assert_no_serialized_result(output)


@pytest.mark.parametrize(
    ("flags", "expected_verbosity", "has_details"),
    [([], 0, False), (["-v"], 1, False), (["-vv"], 2, True)],
)
def test_run_prints_details_by_level_then_same_summary_and_writes_artifacts(
    tmp_path: Path,
    capsys,
    flags: list[str],
    expected_verbosity: int,
    has_details: bool,
) -> None:
    assert cli.main(_args(tmp_path) + flags) == 0

    router = FakeRouter.instances[0]
    assert router.config.workload.isl == 272
    assert FakeRouter.selected_routers == ["mockrouter"]
    assert router.verbosity == expected_verbosity
    assert router.closed
    output = capsys.readouterr().out.rstrip()
    run_dir = _only_run_dir(tmp_path)
    summary = json.loads((run_dir / "summary.json").read_text())
    assert output.endswith(render_summary(run_dir, summary))
    final_dashboard = output[output.rindex("KVCCBENCH RESULT:") :]
    assert final_dashboard == render_summary(run_dir, summary)
    assert not final_dashboard.startswith("{")
    assert '"metrics"' not in final_dashboard
    assert '"correctness"' not in final_dashboard
    _assert_no_serialized_result(output)
    has_request_table = "\nRequests\n" in output or output.startswith("Requests\n")
    assert has_request_table is has_details
    assert ("\nTransfers\n" in output) is has_details
    if has_details:
        assert (
            output.index("KVCCBENCH RUN\n")
            < output.index("Requests\n")
            < output.index("\nTransfers\n")
            < output.index("KVCCBENCH RESULT:")
        )
    assert "KVCCBENCH RUN\n" in output
    assert "WORKERS AND CONFIGURED CACHE\n" in output
    assert "KVCCBENCH RESULT: PASSED\n" in output
    assert "RUN OUTCOME\n" in output
    assert "TARGET GENERATION\n" in output
    assert "CACHE EFFECTIVENESS\n" in output
    assert "REMOTE G2 TRANSFER\n" in output
    assert "BOTTLENECK INDICATORS\n" in output
    assert "RESOLVED CACHE CAPACITY\n" in output
    assert output.endswith("=" * 96)
    assert "setup: loading mockrouter router" in output
    assert "source-startup" not in output
    assert "[kvccbench" in output
    assert "metrics:" not in output
    assert "raw_io:" not in output

    raw_io = json.loads((run_dir / "raw_io.ndjson").read_text())
    assert raw_io["input"]["text"] == "fake input"
    assert len(raw_io["input"]["token_ids"]) == 272
    assert raw_io["baseline_output"]["token_ids"] == [0, 1]
    assert raw_io["measured_output"]["token_ids"] == [0, 1]
    assert summary["correctness"]["passed"] is True
    assert summary["cache_capacity"]["resolved_bytes_per_block"] == 4
    assert {
        worker["configured_g1_blocks"]
        for worker in summary["cache_capacity"]["workers"]
    } == {19}
    assert "19 blocks" in output
    assert "512 blocks" not in output
    manifest = json.loads((run_dir / "manifest.json").read_text())
    assert manifest["hardware"]["available"] is True
    assert manifest["hardware"]["configured_gpu_indices"] == [0, 1]
    assert manifest["worker_assignments"] == [
        {"worker_id": 0, "gpus": [0], "tensor_parallel_size": 1},
        {"worker_id": 1, "gpus": [1], "tensor_parallel_size": 1},
    ]
    _assert_event_envelope(run_dir, 0)

    with (run_dir / "request_metrics.csv").open(newline="") as request_file:
        request_rows = list(csv.DictReader(request_file))
    assert len(request_rows) == 1
    request_fields = {
        key: request_rows[0][key]
        for key in (
            "request_id",
            "worker_ttft_ns",
            "tpot_ns",
            "output_tokens",
            "outputs_match",
            "cacheable_prompt_blocks",
            "g1_hit_blocks",
            "local_g2_hit_blocks",
            "remote_g2_hit_blocks",
            "aggregated_g2_hit_blocks",
            "status",
        )
    }
    assert request_fields == {
        "request_id": "request-000000",
        "worker_ttft_ns": "100",
        "tpot_ns": "10.0",
        "output_tokens": "2",
        "outputs_match": "True",
        "cacheable_prompt_blocks": "3",
        "g1_hit_blocks": "1",
        "local_g2_hit_blocks": "1",
        "remote_g2_hit_blocks": "1",
        "aggregated_g2_hit_blocks": "2",
        "status": "completed",
    }
    with (run_dir / "transfer_metrics.csv").open(newline="") as transfer_file:
        transfer_rows = list(csv.DictReader(transfer_file))
    assert len(transfer_rows) == 1
    transfer_fields = {
        key: transfer_rows[0][key]
        for key in (
            "request_id",
            "remote_blocks_planned",
            "remote_blocks_completed",
            "transfer_bytes",
            "bandwidth_bytes_per_second",
            "checksum_matches",
            "status",
        )
    }
    assert transfer_fields == {
        "request_id": "request-000000",
        "remote_blocks_planned": "1",
        "remote_blocks_completed": "1",
        "transfer_bytes": "4",
        "bandwidth_bytes_per_second": "80000000.0",
        "checksum_matches": "True",
        "status": "completed",
    }
    transfer_payload = json.loads((run_dir / "transfer_metrics.json").read_text())
    assert transfer_payload == {
        "schema_version": 1,
        "run_id": run_dir.name,
        "transfers": [
            {
                "plan_id": (
                    "4841f84279f4a02b85c3e20c29a423eb42428935e82dada65c808dcfa34970f9"
                ),
                "request_id": "request-000000",
                "source_worker_id": 1,
                "target_worker_id": 2,
                "status": "completed",
                "remote_blocks_planned": 1,
                "remote_blocks_completed": 1,
                "transfer_bytes": 4,
                "start_wall_time_ns": 1_000,
                "completion_wall_time_ns": 1_020,
                "completion_latency_ns": 50,
                "bandwidth_bytes_per_second": 80_000_000.0,
                "checksum_matches": True,
            }
        ],
        "aggregate": summary["transfers"],
    }
    assert transfer_payload["aggregate"] == summary["transfers"]


@pytest.mark.parametrize(
    ("flags", "expected"),
    [
        (["--verbose"], 1),
        (["--verbose", "--verbose"], 2),
        (["-vvv"], 2),
    ],
)
def test_explicit_dynamo_router_receives_capped_verbosity(
    tmp_path: Path, flags: list[str], expected: int
) -> None:
    assert cli.main(_args(tmp_path) + ["--router", "dynamo", *flags]) == 0

    assert FakeRouter.selected_routers == ["dynamo"]
    assert FakeRouter.instances[0].verbosity == expected
    effective_config = _only_run_dir(tmp_path) / "config.effective.toml"
    assert "verbose" not in effective_config.read_text()


def test_invalid_config_returns_two_without_launch(tmp_path: Path, capsys) -> None:
    assert cli.main(_args(tmp_path) + ["--num-workers", "1"]) == 2
    assert FakeRouter.instances == []
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.startswith("kvccbench configuration error:")
    assert "Run directory:" not in captured.err


def test_external_mode_fails_before_launch_and_partial_ratio_runs(
    tmp_path: Path,
) -> None:
    config_path = tmp_path / "external.toml"
    config_path.write_text('[run]\nmode = "external"\n')

    assert cli.main(_args(tmp_path) + ["--config", str(config_path)]) == 2
    assert FakeRouter.instances == []
    assert cli.main(_args(tmp_path) + ["--remote-g2-ratio", "0.5"]) == 0
    assert len(FakeRouter.instances) == 1


@pytest.mark.parametrize(
    ("error", "status"),
    [(RuntimeError("launch failed"), 2), (KeyboardInterrupt(), 130)],
)
def test_execution_failure_preserves_summary_and_cleanup(
    tmp_path: Path, capsys, error: BaseException, status: int
) -> None:
    FakeRouter.execute_error = error

    assert cli.main(_args(tmp_path) + ["-vv"]) == status

    assert FakeRouter.instances[0].closed
    run_dir = _only_run_dir(tmp_path)
    summary = json.loads((run_dir / "summary.json").read_text())
    assert summary["correctness"]["passed"] is False
    output = capsys.readouterr().out.rstrip()
    assert output.endswith(render_summary(run_dir, summary))
    failures = summary["correctness"]["failures"]
    assert "KVCCBENCH RESULT: FAILED\n" in output
    assert f"FAILURES ({len(failures)})\n" in output
    assert all(
        f"{index}. {failure}" in output for index, failure in enumerate(failures, 1)
    )
    assert "n/a" in output
    assert "cleanup: shutting down workers" in output
    assert "complete: run failed" in output
    assert "Requests\n" not in output
    assert "Transfers\n" not in output
    _assert_no_serialized_result(output)
    _assert_event_envelope(run_dir, status)


def test_router_initialization_failure_prints_readable_final_summary(
    tmp_path: Path,
    capsys,
) -> None:
    FakeRouter.init_error = RuntimeError("init failed")

    assert cli.main(_args(tmp_path) + ["-vv"]) == 2

    output = capsys.readouterr().out.rstrip()
    run_dir = _only_run_dir(tmp_path)
    summary = json.loads((run_dir / "summary.json").read_text())
    manifest = json.loads((run_dir / "manifest.json").read_text())
    assert output.endswith(render_summary(run_dir, summary))
    assert "setup: failed: init failed" in output
    assert "complete: run failed" in output
    failures = summary["correctness"]["failures"]
    assert "KVCCBENCH RESULT: FAILED\n" in output
    assert f"FAILURES ({len(failures)})\n" in output
    assert all(
        f"{index}. {failure}" in output for index, failure in enumerate(failures, 1)
    )
    assert "n/a" in output
    assert "Requests\n" not in output
    assert "Transfers\n" not in output
    _assert_no_serialized_result(output)

    raw_io = json.loads((run_dir / "raw_io.ndjson").read_text())
    assert raw_io["request_id"] == "request-000000"
    assert len(raw_io["input"]["token_ids"]) == 272
    assert isinstance(raw_io["input"]["text"], str)
    assert raw_io["baseline_output"] is None
    assert raw_io["measured_output"] is None
    assert raw_io["failure_stage"] == "router_init"
    assert summary["metrics"] == empty_metrics()
    transfer_payload = json.loads((run_dir / "transfer_metrics.json").read_text())
    assert transfer_payload == {
        "schema_version": 1,
        "run_id": run_dir.name,
        "transfers": [],
        "aggregate": empty_transfer_metrics(),
    }
    assert transfer_payload["aggregate"] == summary["transfers"]
    assert manifest["hardware"]["configured_gpu_indices"] == [0, 1]
    assert manifest["worker_assignments"][0]["worker_id"] == 0
    assert (run_dir / "config.effective.toml").is_file()
    _assert_event_envelope(run_dir, 2)


def test_cli_preserves_router_error_when_raw_failure_write_fails(
    tmp_path: Path,
    monkeypatch,
) -> None:
    class FailingWriter:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def write(self, record):
            raise OSError("raw disk failed")

    FakeRouter.init_error = RuntimeError("init failed")
    monkeypatch.setattr(
        run_command.RunArtifacts,
        "open_raw_io",
        lambda self: FailingWriter(),
    )

    assert cli.main(_args(tmp_path)) == 2

    summary = json.loads((_only_run_dir(tmp_path) / "summary.json").read_text())
    failures = summary["correctness"]["failures"]
    assert "init failed" in failures[0]
    assert any(
        "raw I/O artifact" in failure and "raw disk failed" in failure
        for failure in failures[1:]
    )


def test_cli_secondary_raw_failure_interrupt_preserves_primary(
    tmp_path: Path,
    monkeypatch,
) -> None:
    class InterruptingWriter:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def write(self, record):
            raise KeyboardInterrupt

    FakeRouter.init_error = RuntimeError("router init failed")
    monkeypatch.setattr(
        run_command.RunArtifacts,
        "open_raw_io",
        lambda self: InterruptingWriter(),
    )

    assert cli.main(_args(tmp_path)) == 130

    summary = json.loads((_only_run_dir(tmp_path) / "summary.json").read_text())
    failures = summary["correctness"]["failures"]
    assert failures[0] == "router init failed"
    assert failures[1] == "raw I/O artifact: interrupted"


def test_cli_setup_failure_summary_has_runner_schema(
    tmp_path: Path,
) -> None:
    FakeRouter.init_error = RuntimeError("router init failed")

    assert cli.main(_args(tmp_path)) == 2

    summary = json.loads((_only_run_dir(tmp_path) / "summary.json").read_text())
    assert set(summary["requests"]) == {
        "worker_ttft_ns",
        "coordinator_latency_ns",
        "inter_token_latency_ns",
    }
    assert summary["requests"]["worker_ttft_ns"]["count"] == 0
    assert "cache_capacity" in summary
    assert summary["cache_capacity"]["resolved_bytes_per_block"] is None


def test_post_artifact_setup_failure_closes_event_envelope(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        run_command,
        "write_run_metadata",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("metadata failed")),
    )

    assert cli.main(_args(tmp_path)) == 2

    run_dir = _only_run_dir(tmp_path)
    summary = json.loads((run_dir / "summary.json").read_text())
    assert summary["correctness"]["passed"] is False
    assert any(
        "metadata failed" in failure for failure in summary["correctness"]["failures"]
    )
    _assert_event_envelope(run_dir, 2)


@pytest.mark.parametrize("failure", ["start", "attach"])
def test_lifecycle_construction_failure_does_not_mask_cli_result(
    tmp_path: Path,
    monkeypatch,
    failure: str,
) -> None:
    if failure == "start":
        monkeypatch.setattr(
            runner,
            "write_run_start",
            lambda *args: (_ for _ in ()).throw(OSError("start failed")),
        )
    else:
        monkeypatch.setattr(
            run_command.ProgressReporter,
            "attach",
            lambda *args: (_ for _ in ()).throw(OSError("attach failed")),
        )

    assert cli.main(_args(tmp_path)) == 0

    run_dir = _only_run_dir(tmp_path)
    summary = json.loads((run_dir / "summary.json").read_text())
    assert summary["correctness"]["passed"] is True


def test_fail_once_summary_write_returns_failure_with_closed_envelope(
    tmp_path: Path,
    monkeypatch,
) -> None:
    original_write_summary = run_command.RunArtifacts.write_summary
    calls = 0

    def fail_final_write_once(artifacts, summary):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("summary write failed")
        original_write_summary(artifacts, summary)

    monkeypatch.setattr(
        run_command.RunArtifacts,
        "write_summary",
        fail_final_write_once,
    )

    assert cli.main(_args(tmp_path)) == 2

    run_dir = _only_run_dir(tmp_path)
    summary = json.loads((run_dir / "summary.json").read_text())
    assert summary["correctness"]["passed"] is False
    assert any(
        "summary write failed" in failure
        for failure in summary["correctness"]["failures"]
    )
    transfer_payload = json.loads((run_dir / "transfer_metrics.json").read_text())
    assert len(transfer_payload["transfers"]) == 1
    assert transfer_payload["aggregate"] == summary["transfers"]
    assert transfer_payload["aggregate"]["transfer_count"]["total"] == 1
    assert transfer_payload["aggregate"]["transferred_bytes"] == 4
    assert calls == 2
    _assert_event_envelope(run_dir, 2)


def test_transfer_metrics_write_failure_changes_success_to_reported_failure(
    tmp_path: Path,
    capsys,
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        run_command.RunArtifacts,
        "write_transfer_metrics",
        lambda *args: (_ for _ in ()).throw(OSError("transfer disk failed")),
    )

    assert cli.main(_args(tmp_path)) == 2

    run_dir = _only_run_dir(tmp_path)
    summary = json.loads((run_dir / "summary.json").read_text())
    assert summary["correctness"]["passed"] is False
    assert summary["correctness"]["failures"] == [
        "transfer metrics artifact: transfer disk failed"
    ]
    output = capsys.readouterr().out
    assert "artifacts: failed: transfer disk failed" in output
    _assert_no_serialized_result(output)
    _assert_event_envelope(run_dir, 2)


def test_correctness_failure_returns_two(tmp_path: Path) -> None:
    FakeRouter.mismatch = True

    assert cli.main(_args(tmp_path)) == 2

    assert FakeRouter.instances[0].closed


def test_fatal_worker_log_changes_success_to_reported_failure(
    tmp_path: Path, capsys
) -> None:
    FakeRouter.fatal_line = "engine core initialization failed\n"

    assert cli.main(_args(tmp_path)) == 2

    run_dir = _only_run_dir(tmp_path)
    summary = json.loads((run_dir / "summary.json").read_text())
    output = capsys.readouterr().out.rstrip()
    assert output.endswith(render_summary(run_dir, summary))
    failures = summary["correctness"]["failures"]
    assert "KVCCBENCH RESULT: FAILED\n" in output
    assert f"FAILURES ({len(failures)})\n" in output
    assert all(
        f"{index}. {failure}" in output for index, failure in enumerate(failures, 1)
    )
    assert "complete: run failed" in output
    _assert_no_serialized_result(output)
    assert any(
        "worker-0.log" in failure for failure in summary["correctness"]["failures"]
    )
    raw_io = json.loads((run_dir / "raw_io.ndjson").read_text())
    assert raw_io["failure_stage"] == "worker_log"
    _assert_event_envelope(run_dir, 2)


def test_cli_preserves_measurement_when_ndjson_close_fails(
    tmp_path: Path,
    monkeypatch,
) -> None:
    original_open_raw_io = run_command.RunArtifacts.open_raw_io

    class FailOnExit:
        def __init__(self, artifacts) -> None:
            self.writer = original_open_raw_io(artifacts)

        def __enter__(self):
            return self.writer.__enter__()

        def __exit__(self, *args):
            self.writer.__exit__(*args)
            raise OSError("raw close failed")

    monkeypatch.setattr(
        run_command.RunArtifacts,
        "open_raw_io",
        lambda artifacts: FailOnExit(artifacts),
    )

    assert cli.main(_args(tmp_path)) == 2

    run_dir = _only_run_dir(tmp_path)
    summary = json.loads((run_dir / "summary.json").read_text())
    assert summary["correctness"]["failures"] == [
        "NDJSON artifact close: raw close failed"
    ]
    transfer_payload = json.loads((run_dir / "transfer_metrics.json").read_text())
    assert len(transfer_payload["transfers"]) == 1
    assert transfer_payload["aggregate"] == summary["transfers"]
    _assert_event_envelope(run_dir, 2)


def test_cli_records_raw_failure_marking_error_after_fatal_context(
    tmp_path: Path,
    monkeypatch,
) -> None:
    class FatalInitRouter:
        def __init__(self, config, artifacts, **kwargs) -> None:
            (artifacts.workers_dir / "worker-0.log").write_text(
                "engine core initialization failed\n"
            )
            raise RuntimeError("init failed")

    monkeypatch.setattr(
        run_command,
        "_load_router_class",
        lambda name: FatalInitRouter,
    )
    monkeypatch.setattr(
        run_command,
        "mark_raw_io_failure",
        lambda *args: (_ for _ in ()).throw(OSError("raw mark failed")),
    )

    assert cli.main(_args(tmp_path)) == 2

    run_dir = _only_run_dir(tmp_path)
    summary = json.loads((run_dir / "summary.json").read_text())
    failures = summary["correctness"]["failures"]
    assert failures[0] == "init failed"
    assert "fatal worker log" in failures[1]
    assert failures[2] == "raw I/O failure marking: raw mark failed"
    transfer_payload = json.loads((run_dir / "transfer_metrics.json").read_text())
    assert transfer_payload["transfers"] == []
    assert transfer_payload["aggregate"] == summary["transfers"]
    _assert_event_envelope(run_dir, 2)


def test_cli_fatal_log_preserves_cleanup_interrupt_status(
    tmp_path: Path,
    monkeypatch,
) -> None:
    close_calls = 0

    def interrupt_close(router: FakeRouter) -> None:
        nonlocal close_calls
        close_calls += 1
        router.closed = True
        raise KeyboardInterrupt

    FakeRouter.fatal_line = "engine core initialization failed\n"
    monkeypatch.setattr(FakeRouter, "close", interrupt_close)

    assert cli.main(_args(tmp_path)) == 130

    assert close_calls == 1
    run_dir = _only_run_dir(tmp_path)
    summary = json.loads((run_dir / "summary.json").read_text())
    failures = summary["correctness"]["failures"]
    assert failures[0] == "cleanup: interrupted"
    assert "fatal worker log" in failures[1]
    transfer_payload = json.loads((run_dir / "transfer_metrics.json").read_text())
    assert len(transfer_payload["transfers"]) == 1
    assert transfer_payload["aggregate"] == summary["transfers"]
    raw_io = json.loads((run_dir / "raw_io.ndjson").read_text())
    assert raw_io["failure_stage"] == "worker_log"
    _assert_event_envelope(run_dir, 130)


def test_cli_raw_failure_marking_interrupt_returns_130(
    tmp_path: Path,
    monkeypatch,
) -> None:
    def fail_metadata(config, artifacts, **kwargs) -> None:
        with artifacts.open_raw_io() as raw_io:
            raw_io.write({"failure_stage": None})
        raise RuntimeError("metadata failed")

    monkeypatch.setattr(run_command, "write_run_metadata", fail_metadata)
    monkeypatch.setattr(
        run_command,
        "mark_raw_io_failure",
        lambda *args: (_ for _ in ()).throw(KeyboardInterrupt()),
    )

    assert cli.main(_args(tmp_path)) == 130

    run_dir = _only_run_dir(tmp_path)
    summary = json.loads((run_dir / "summary.json").read_text())
    failures = summary["correctness"]["failures"]
    assert failures[0] == "metadata failed"
    assert failures[1] == "raw I/O failure marking: interrupted"
    _assert_event_envelope(run_dir, 130)
