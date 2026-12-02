# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import csv
import io
import json
import os
from pathlib import Path

import pytest
import tomllib

from benchmarks.kvcrbench.kvcrbench.artifacts import RunArtifacts, build_manifest
from benchmarks.kvcrbench.kvcrbench.artifacts import paths as artifacts_module
from benchmarks.kvcrbench.kvcrbench.artifacts.events import (
    EventRecord,
    NDJSONWriter,
    monotonic_ns,
    wall_time_ns,
)
from benchmarks.kvcrbench.kvcrbench.config import resolve_config
from benchmarks.kvcrbench.kvcrbench.metrics import (
    TransferMetrics,
    empty_metrics,
    empty_transfer_metrics,
)


def test_event_record_serializes_canonical_schema() -> None:
    event = EventRecord(
        schema_version=1,
        ts_ns=1,
        wall_time_ns=2,
        process_id=3,
        clock_id="linux-clock-monotonic",
        run_id="run-0",
        worker_id=1,
        request_id="req-0",
        transfer_id="transfer-0",
        op_handle="op-0",
        event="kvcr.deliver.end",
        duration_ns=4,
        fields={"blocks": 3},
    )

    assert event.to_dict() == {
        "schema_version": 1,
        "ts_ns": 1,
        "wall_time_ns": 2,
        "process_id": 3,
        "clock_id": "linux-clock-monotonic",
        "run_id": "run-0",
        "worker_id": 1,
        "request_id": "req-0",
        "transfer_id": "transfer-0",
        "op_handle": "op-0",
        "event": "kvcr.deliver.end",
        "duration_ns": 4,
        "fields": {"blocks": 3},
    }


def test_run_event_helpers_are_importable_from_run_package() -> None:
    from benchmarks.kvcrbench.kvcrbench.run.events import (
        write_run_end,
        write_run_start,
    )

    assert callable(write_run_start)
    assert callable(write_run_end)


def test_run_artifact_helpers_are_importable_from_run_package() -> None:
    from benchmarks.kvcrbench.kvcrbench.artifacts.run import (
        CloseErrorCapture,
        fatal_worker_log_lines,
        mark_raw_io_failure,
        write_failure_artifact,
        write_run_metadata,
    )

    assert callable(CloseErrorCapture)
    assert callable(write_run_metadata)
    assert callable(fatal_worker_log_lines)
    assert callable(mark_raw_io_failure)
    assert callable(write_failure_artifact)


def test_close_error_capture_records_exit_error() -> None:
    from benchmarks.kvcrbench.kvcrbench.artifacts.run import CloseErrorCapture

    class Writer:
        def __enter__(self) -> str:
            return "writer"

        def __exit__(self, *args: object) -> None:
            raise RuntimeError("close failed")

    errors: list[BaseException] = []

    with CloseErrorCapture(Writer(), errors) as writer:
        assert writer == "writer"

    assert len(errors) == 1
    assert str(errors[0]) == "close failed"


def test_write_failure_artifact_records_interrupt() -> None:
    from benchmarks.kvcrbench.kvcrbench.artifacts.run import write_failure_artifact

    summary = {"correctness": {"passed": True, "failures": []}}
    failures = []

    def write(record: dict[str, object]) -> None:
        assert record == {"request_id": "request-0"}
        raise KeyboardInterrupt

    reporter = type(
        "Reporter",
        (),
        {"failed": lambda self, message: failures.append(message)},
    )()

    interrupted = write_failure_artifact(
        summary,
        "raw I/O",
        write,
        {"request_id": "request-0"},
        reporter,
    )

    assert interrupted is True
    assert summary["correctness"] == {
        "passed": False,
        "failures": ["raw I/O artifact: interrupted"],
    }
    assert failures == ["raw I/O artifact interrupted"]


def test_run_lifecycle_is_importable_from_run_package() -> None:
    from benchmarks.kvcrbench.kvcrbench.run.lifecycle import RunEventLifecycle

    assert callable(RunEventLifecycle)


def test_run_state_types_are_importable_from_run_package() -> None:
    from benchmarks.kvcrbench.kvcrbench.run.state import RunResult, RunState

    assert callable(RunResult)
    assert RunState().router_close_attempted is False


def test_run_lifecycle_accepts_event_writer_dependencies(tmp_path: Path) -> None:
    from benchmarks.kvcrbench.kvcrbench.run.lifecycle import RunEventLifecycle
    from benchmarks.kvcrbench.kvcrbench.run.progress import ProgressReporter

    artifacts = RunArtifacts.create(tmp_path, "lifecycle")
    calls: list[tuple[object, ...]] = []

    def write_start(events, run_id: str) -> None:
        calls.append(("start", run_id))
        events.write(
            {
                "schema_version": 1,
                "event": "custom.start",
                "run_id": run_id,
            }
        )

    def write_end(events, run_id: str, exit_code: int) -> None:
        calls.append(("end", run_id, exit_code))
        events.write(
            {
                "schema_version": 1,
                "event": "custom.end",
                "run_id": run_id,
                "exit_code": exit_code,
            }
        )

    lifecycle = RunEventLifecycle(
        artifacts,
        ProgressReporter(artifacts.run_id, stdout=io.StringIO()),
        write_start=write_start,
        write_end=write_end,
    )
    lifecycle.finish(3)

    assert calls == [
        ("start", artifacts.run_id),
        ("end", artifacts.run_id, 3),
    ]
    events = [
        json.loads(line)
        for line in artifacts.events_path.read_text(encoding="utf-8").splitlines()
    ]
    assert events[0]["event"] == "custom.start"
    assert events[-1]["event"] == "custom.end"
    assert events[-1]["exit_code"] == 3


def test_raw_io_failure_record_uses_injected_decoder() -> None:
    from benchmarks.kvcrbench.kvcrbench.run.raw_io import (
        build_raw_io_failure_record,
    )
    from benchmarks.kvcrbench.kvcrbench.run.workload import NormalizedRequest

    request = NormalizedRequest(
        schema_version=1,
        request_id="request-0",
        session_id=None,
        arrival_time_ms=0.0,
        isl=2,
        osl=1,
        logical_hash_ids=("hash-0",),
        prompt_token_ids=(7, 11),
        target_worker_policy="round_robin",
        remote_g2_ratio=0.0,
        sampling_seed=0,
        replay_policy="concurrency",
        client_slot=None,
        temperature=0.0,
        ignore_eos=True,
        max_tokens=1,
    )

    record = build_raw_io_failure_record(
        resolve_config(cli={"model": "test/model"}, environ={}),
        request,
        None,
        "execute",
        decode_token_ids=lambda model, token_ids: f"{model}:{list(token_ids)}",
    )

    assert record["request_id"] == "request-0"
    assert record["input"] == {
        "text": "test/model:[7, 11]",
        "token_ids": [7, 11],
    }
    assert record["baseline_output"] is None
    assert record["measured_output"] is None
    assert record["failure_stage"] == "execute"


def test_run_failure_helpers_are_importable_from_run_package() -> None:
    from benchmarks.kvcrbench.kvcrbench.run.failures import (
        append_summary_failure,
        failure_summary,
        request_failure_summary,
    )

    assert callable(append_summary_failure)
    assert callable(failure_summary)
    assert callable(request_failure_summary)


def test_run_failure_summary_has_stable_schema() -> None:
    from benchmarks.kvcrbench.kvcrbench.run.failures import failure_summary

    config = resolve_config(cli={"num_requests": 2, "osl": 3}, environ={})

    summary = failure_summary(config, "setup failed")

    assert summary["correctness"] == {
        "passed": False,
        "failures": ["setup failed"],
    }
    assert summary["run_outcome"]["requests"] == {
        "expected": 2,
        "completed": 0,
    }
    assert summary["run_outcome"]["output_tokens"] == {
        "expected": 6,
        "completed": 0,
    }
    assert summary["requests"]["worker_ttft_ns"]["count"] == 0
    assert summary["transfers"] == empty_transfer_metrics()
    assert summary["metrics"] == empty_metrics()
    assert summary["cache_capacity"]["resolved_bytes_per_block"] is None


def test_request_failure_summary_adds_request_context() -> None:
    from benchmarks.kvcrbench.kvcrbench.run.failures import (
        append_summary_failure,
        request_failure_summary,
    )
    from benchmarks.kvcrbench.kvcrbench.run.workload import NormalizedRequest

    request = NormalizedRequest(
        schema_version=1,
        request_id="request-1",
        session_id=None,
        arrival_time_ms=0.0,
        isl=1,
        osl=1,
        logical_hash_ids=("hash-0",),
        prompt_token_ids=(7,),
        target_worker_policy="round_robin",
        remote_g2_ratio=0.0,
        sampling_seed=0,
        replay_policy="concurrency",
        client_slot=None,
        temperature=0.0,
        ignore_eos=True,
        max_tokens=1,
    )

    summary = request_failure_summary(
        resolve_config(environ={}),
        request,
        RuntimeError("execute failed"),
    )
    append_summary_failure(summary, "cleanup failed")

    assert summary["correctness"]["failures"] == [
        "request=request-1 source=unknown target=unknown: execute failed",
        "cleanup failed",
    ]
    assert summary["correctness"]["passed"] is False


def test_event_record_rejects_negative_duration() -> None:
    with pytest.raises(ValueError, match="duration_ns must be nonnegative"):
        EventRecord(
            schema_version=1,
            ts_ns=1,
            wall_time_ns=2,
            process_id=os.getpid(),
            clock_id="monotonic",
            run_id="run-0",
            worker_id=None,
            request_id=None,
            transfer_id=None,
            op_handle=None,
            event="coordinator.error",
            duration_ns=-1,
        )


def test_timestamp_helpers_return_positive_nanoseconds() -> None:
    assert monotonic_ns() > 0
    assert wall_time_ns() > 0


def test_ndjson_writer_buffers_until_explicit_flush(tmp_path: Path) -> None:
    path = tmp_path / "events.ndjson"
    writer = NDJSONWriter(path)
    writer.write({"event": "buffered"})

    assert path.read_text() == ""

    writer.flush()
    assert json.loads(path.read_text()) == {"event": "buffered"}
    writer.close()


def test_ndjson_context_manager_flushes_on_exception(tmp_path: Path) -> None:
    path = tmp_path / "events.ndjson"

    with (
        pytest.raises(RuntimeError, match="injected failure"),
        NDJSONWriter(path) as writer,
    ):
        writer.write({"event": "coordinator.partial"})
        raise RuntimeError("injected failure")

    assert json.loads(path.read_text()) == {"event": "coordinator.partial"}


@pytest.mark.parametrize("invalid_value", [float("nan"), float("inf"), -float("inf")])
def test_ndjson_rejects_nonfinite_values_without_changing_file(
    tmp_path: Path,
    invalid_value: float,
) -> None:
    path = tmp_path / "events.ndjson"
    writer = NDJSONWriter(path)
    writer.write({"event": "valid"})
    writer.flush()
    original_content = path.read_bytes()

    with pytest.raises(ValueError, match="Out of range float values"):
        writer.write({"event": "invalid", "value": invalid_value})
    writer.flush()
    writer.close()

    assert path.read_bytes() == original_content


def test_ndjson_enter_reuses_lazily_opened_handle(tmp_path: Path) -> None:
    path = tmp_path / "events.ndjson"
    writer = NDJSONWriter(path)
    writer.write({"event": "before-enter"})
    lazy_handle = writer._file

    with writer as entered_writer:
        assert entered_writer._file is lazy_handle
        entered_writer.write({"event": "inside-context"})

    assert [json.loads(line)["event"] for line in path.read_text().splitlines()] == [
        "before-enter",
        "inside-context",
    ]


def test_run_artifacts_create_distinct_complete_layout(tmp_path: Path) -> None:
    first = RunArtifacts.create(tmp_path, "Smoke / Test")
    second = RunArtifacts.create(tmp_path, "Smoke / Test")

    assert first.run_id.startswith("smoke---test-")
    assert first.run_id != second.run_id
    assert first.run_dir.is_dir()
    assert first.workers_dir.is_dir()
    assert {
        first.config_path.name,
        first.manifest_path.name,
        first.events_path.name,
        first.normalized_workload_path.name,
        first.execution_trace_path.name,
        first.request_metrics_path.name,
        first.transfer_metrics_path.name,
        first.transfer_metrics_json_path.name,
        first.raw_io_path.name,
        first.summary_path.name,
    } == {
        "config.effective.toml",
        "manifest.json",
        "events.ndjson",
        "normalized_workload.ndjson",
        "execution_trace.ndjson",
        "request_metrics.csv",
        "transfer_metrics.csv",
        "transfer_metrics.json",
        "raw_io.ndjson",
        "summary.json",
    }


def test_artifacts_write_parseable_config_json_and_ndjson(tmp_path: Path) -> None:
    artifacts = RunArtifacts.create(tmp_path, "smoke")
    config = resolve_config(cli={"model": "test/model", "isl": 1024})
    effective_config = config.to_toml_dict()

    artifacts.write_effective_config(effective_config)
    artifacts.write_manifest({"run_id": artifacts.run_id})
    artifacts.write_summary({"ok": True})
    with artifacts.open_events() as writer:
        writer.write({"event": "coordinator.start"})
    with artifacts.open_normalized_workload() as writer:
        writer.write({"request_id": "req-0"})
    with artifacts.open_execution_trace() as writer:
        writer.write({"request_id": "req-0", "kv_block_hash": 123})

    with artifacts.config_path.open("rb") as config_file:
        assert tomllib.load(config_file) == effective_config
    assert json.loads(artifacts.manifest_path.read_text()) == {
        "run_id": artifacts.run_id
    }
    assert json.loads(artifacts.summary_path.read_text()) == {"ok": True}
    assert json.loads(artifacts.events_path.read_text())["event"] == (
        "coordinator.start"
    )
    assert json.loads(artifacts.normalized_workload_path.read_text()) == {
        "request_id": "req-0"
    }
    assert json.loads(artifacts.execution_trace_path.read_text()) == {
        "kv_block_hash": 123,
        "request_id": "req-0",
    }


def test_manifest_persists_hardware_inventory_and_assignments() -> None:
    config = resolve_config(environ={})
    hardware = {
        "available": True,
        "warning": None,
        "gpus": [
            {"index": 0, "name": "GPU A", "memory_total_bytes": 1024},
        ],
        "configured_gpu_indices": [0, 1],
    }

    manifest = build_manifest(
        config,
        run_id="run-1",
        hardware=hardware,
    )

    assert manifest["hardware"] == hardware
    assert manifest["worker_assignments"] == [
        {"worker_id": 0, "gpus": [0], "tensor_parallel_size": 1},
        {"worker_id": 1, "gpus": [1], "tensor_parallel_size": 1},
    ]


def test_effective_config_round_trips_non_bmp_unicode(tmp_path: Path) -> None:
    artifacts = RunArtifacts.create(tmp_path, "unicode")
    effective_config = {"run": {"name": "emoji-🚀"}}

    artifacts.write_effective_config(effective_config)

    assert "🚀" in artifacts.config_path.read_text()
    with artifacts.config_path.open("rb") as config_file:
        assert tomllib.load(config_file) == effective_config


def test_effective_config_escapes_del_and_round_trips(tmp_path: Path) -> None:
    artifacts = RunArtifacts.create(tmp_path, "del")
    effective_config = {"run": {"name": "before\x7fafter"}}

    artifacts.write_effective_config(effective_config)

    contents = artifacts.config_path.read_text()
    assert "\\u007f" in contents
    assert "\x7f" not in contents
    with artifacts.config_path.open("rb") as config_file:
        assert tomllib.load(config_file) == effective_config


@pytest.mark.parametrize("invalid_value", [float("nan"), float("inf"), -float("inf")])
def test_json_artifacts_reject_nonfinite_values_without_changing_file(
    tmp_path: Path,
    invalid_value: float,
) -> None:
    artifacts = RunArtifacts.create(tmp_path, "json")
    artifacts.write_summary({"status": "partial"})
    original_content = artifacts.summary_path.read_bytes()

    with pytest.raises(ValueError, match="Out of range float values"):
        artifacts.write_summary({"value": invalid_value})

    assert artifacts.summary_path.read_bytes() == original_content


def test_transfer_metrics_json_preserves_exact_schema_and_native_types(
    tmp_path: Path,
) -> None:
    artifacts = RunArtifacts.create(tmp_path, "json")
    transfers = (
        TransferMetrics(
            plan_id="plan-0",
            request_id="req-0",
            source_worker_id=1,
            target_worker_id=2,
            remote_blocks_planned=3,
            remote_blocks_completed=3,
            transfer_bytes=12,
            start_wall_time_ns=1_000,
            completion_wall_time_ns=1_020,
            completion_latency_ns=50,
            checksum_matches=True,
            status="completed",
        ),
        TransferMetrics(
            plan_id="plan-1",
            request_id="req-1",
            source_worker_id=2,
            target_worker_id=3,
            remote_blocks_planned=1,
            remote_blocks_completed=0,
            transfer_bytes=0,
            start_wall_time_ns=None,
            completion_wall_time_ns=None,
            completion_latency_ns=None,
            checksum_matches=None,
            status="failed",
        ),
    )
    aggregate = empty_transfer_metrics()

    artifacts.write_transfer_metrics(transfers, aggregate)

    payload = json.loads(artifacts.transfer_metrics_json_path.read_text())
    assert payload == {
        "schema_version": 1,
        "run_id": artifacts.run_id,
        "transfers": [transfer.to_dict() for transfer in transfers],
        "aggregate": aggregate,
    }
    assert payload["transfers"][0]["checksum_matches"] is True
    assert payload["transfers"][1]["checksum_matches"] is None
    assert isinstance(payload["transfers"][0]["start_wall_time_ns"], int)
    assert isinstance(payload["transfers"][0]["completion_latency_ns"], int)
    assert isinstance(payload["transfers"][0]["bandwidth_bytes_per_second"], float)


@pytest.mark.parametrize("invalid_value", [float("nan"), float("inf"), -float("inf")])
def test_transfer_metrics_json_rejects_nonfinite_without_changing_file(
    tmp_path: Path,
    invalid_value: float,
) -> None:
    artifacts = RunArtifacts.create(tmp_path, "json")
    artifacts.write_transfer_metrics((), empty_transfer_metrics())
    original_content = artifacts.transfer_metrics_json_path.read_bytes()

    with pytest.raises(ValueError, match="Out of range float values"):
        artifacts.write_transfer_metrics((), {"invalid": invalid_value})

    assert artifacts.transfer_metrics_json_path.read_bytes() == original_content


def test_csv_headers_remain_stable_across_appends(tmp_path: Path) -> None:
    artifacts = RunArtifacts.create(tmp_path, "smoke")
    artifacts.append_request_metric({"request_id": "req-0", "latency_ms": 1})
    artifacts.append_request_metric({"latency_ms": 2, "request_id": "req-1"})
    artifacts.append_transfer_metric({"transfer_id": "tx-0", "bytes": 16})

    with artifacts.request_metrics_path.open(newline="") as metrics_file:
        reader = csv.DictReader(metrics_file)
        assert reader.fieldnames == ["request_id", "latency_ms"]
        assert list(reader) == [
            {"request_id": "req-0", "latency_ms": "1"},
            {"request_id": "req-1", "latency_ms": "2"},
        ]
    with artifacts.transfer_metrics_path.open(newline="") as metrics_file:
        reader = csv.DictReader(metrics_file)
        assert reader.fieldnames == ["transfer_id", "bytes"]

    with pytest.raises(ValueError, match="CSV fields do not match"):
        artifacts.append_request_metric({"request_id": "req-2", "ttft_ms": 3})


def test_manifest_includes_exact_reproducibility_fields(tmp_path: Path) -> None:
    config = resolve_config(cli={"model": "test/model"})
    env = {
        "CUDA_VISIBLE_DEVICES": "0,1",
        "NVIDIA_VISIBLE_DEVICES": "all",
        "KVCR_FOO": "bar",
        "VLLM_KVCR_TRANSPORT": "nixl",
        "NIXL_TRANSPORT": "tcp",
        "VLLM_NIXL_SIDE_CHANNEL_HOST": "127.0.0.1",
        "VLLM_NIXL_SIDE_CHANNEL_PORT": "5555",
        "VLLM_NIXL_EP_MAX_NUM_RANKS": "8",
        "PYTHONHASHSEED": "7",
        "VLLM_KV_EVENTS_USE_INT_BLOCK_HASHES": "1",
        "CUDAISH": "excluded",
        "KVCRBENCHMARK": "excluded",
        "NIXLEAK": "excluded",
        "VLLM_NIXLEAK": "excluded",
        "UNRELATED": "ignored",
    }

    manifest = build_manifest(
        config,
        run_id="run-0",
        repo_root=tmp_path,
        environ=env,
        tokenizer_revision="tokenizer-rev",
        prefix_cache_hash_algorithm="sha256_cbor",
        resolved_block_sizes={"tokens": 16, "bytes": 131072},
    )

    assert manifest["run_id"] == "run-0"
    assert manifest["model"]["name"] == "test/model"
    assert manifest["model"]["revision"] is None
    assert manifest["model"]["tokenizer_revision"] == "tokenizer-rev"
    assert manifest["hashing"] == {
        "python_hash_seed": "7",
        "use_integer_block_hashes": "1",
        "prefix_cache_hash_algorithm": "sha256_cbor",
    }
    assert manifest["resolved_block_sizes"] == {
        "bytes": 131072,
        "tokens": 16,
    }
    assert manifest["vllm_git"] == {"branch": None, "sha": None}
    assert manifest["cuda_env"] == {
        "CUDA_VISIBLE_DEVICES": "0,1",
        "NVIDIA_VISIBLE_DEVICES": "all",
    }
    assert manifest["kvcr_env"] == {
        "KVCR_FOO": "bar",
        "VLLM_KVCR_TRANSPORT": "nixl",
    }
    assert manifest["nixl_env"] == {
        "NIXL_TRANSPORT": "tcp",
        "VLLM_NIXL_EP_MAX_NUM_RANKS": "8",
        "VLLM_NIXL_SIDE_CHANNEL_HOST": "127.0.0.1",
        "VLLM_NIXL_SIDE_CHANNEL_PORT": "5555",
    }
    assert manifest["python"]["version"]
    assert manifest["host"]["name"]


@pytest.mark.parametrize(
    "error",
    [OSError("git unavailable"), artifacts_module.subprocess.TimeoutExpired("git", 5)],
)
def test_git_output_tolerates_process_failures(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    error: BaseException,
) -> None:
    def fail_run(*args: object, **kwargs: object) -> None:
        assert kwargs["timeout"] == 5
        raise error

    monkeypatch.setattr(artifacts_module.subprocess, "run", fail_run)

    assert artifacts_module._git_output(tmp_path, "rev-parse", "HEAD") is None
