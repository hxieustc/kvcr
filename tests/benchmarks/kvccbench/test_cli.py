# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from benchmarks.kvccbench.kvccbench import __version__
from benchmarks.kvccbench.kvccbench.cli import build_parser, main
from benchmarks.kvccbench.kvccbench.commands import run as run_command
from benchmarks.kvccbench.kvccbench.config import resolve_config

REPO_ROOT = Path(__file__).resolve().parents[3]


def _write_valid_scenario_config(tmp_path: Path) -> Path:
    config_path = tmp_path / "scenario.toml"
    config_path.write_text(
        """
[model]
max_model_len = 304
block_size = 16

[cache]
num_gpu_blocks_override = 19

[workload]
isl = 272
osl = 8
concurrency = 2
preparation_batch_size = 2
shared_prefix_ratio = 0.0
""",
        encoding="utf-8",
    )
    return config_path


def test_package_exposes_initial_version() -> None:
    assert __version__ == "0.1.0"


def test_module_help_imports_package_and_lists_commands() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "benchmarks.kvccbench.kvccbench",
            "--help",
        ],
        cwd=REPO_ROOT,
        check=False,
        text=True,
        capture_output=True,
    )

    assert result.returncode == 0
    assert "run" in result.stdout
    assert "replay" in result.stdout
    assert "inspect" in result.stdout
    assert "analyze" in result.stdout


def test_top_level_help_lists_commands(capsys) -> None:
    assert main(["--help"]) == 0

    output = capsys.readouterr().out
    assert "run" in output
    assert "replay" in output
    assert "inspect" in output
    assert "analyze" in output


def test_run_command_parses_core_options() -> None:
    parser = build_parser()

    args = parser.parse_args(
        [
            "run",
            "--config",
            "benchmarks/kvccbench/examples/local_2workers.toml",
            "--output-dir",
            "/tmp/kvccbench",
            "--log-level",
            "DEBUG",
            "--dry-run",
            "--verbose",
            "--router",
            "dynamo",
            "--num-workers",
            "4",
            "--worker-gpus",
            "0,1,2,3",
            "--model",
            "Qwen/Qwen3-0.6B-FP8",
            "--vllm-dir",
            "/runtime/vllm",
            "--isl",
            "8192",
            "--osl",
            "256",
            "--num-requests",
            "100",
            "--warmup-requests",
            "8",
            "--concurrency",
            "16",
            "--remote-g2-ratio",
            "0.75",
            "--checksum",
            "sample",
            "--checksum-sample-blocks",
            "2",
            "--operation-timeout-ms",
            "6000",
            "--trace-path",
            "/traces/workload.jsonl",
            "--trace-format",
            "mooncake",
            "--replay-policy",
            "concurrency",
        ]
    )

    assert args.command == "run"
    assert args.config == "benchmarks/kvccbench/examples/local_2workers.toml"
    assert args.output_dir == "/tmp/kvccbench"
    assert args.log_level == "DEBUG"
    assert args.dry_run is True
    assert args.verbose == 1
    assert args.router == "dynamo"
    assert args.num_workers == 4
    assert args.worker_gpus == "0,1,2,3"
    assert args.model == "Qwen/Qwen3-0.6B-FP8"
    assert args.vllm_dir == "/runtime/vllm"
    assert args.isl == 8192
    assert args.osl == 256
    assert args.num_requests == 100
    assert args.warmup_requests == 8
    assert args.concurrency == 16
    assert args.remote_g2_ratio == 0.75
    assert args.checksum == "sample"
    assert args.checksum_sample_blocks == 2
    assert args.operation_timeout_ms == 6000
    assert args.trace_path == "/traces/workload.jsonl"
    assert args.trace_format == "mooncake"
    assert args.replay_policy == "concurrency"


@pytest.mark.parametrize(
    ("flags", "expected"),
    [
        ([], 0),
        (["-v"], 1),
        (["--verbose"], 1),
        (["-vv"], 2),
        (["-v", "-v"], 2),
        (["--verbose", "--verbose"], 2),
        (["-vvv"], 3),
    ],
)
def test_run_parses_verbosity_count(flags: list[str], expected: int) -> None:
    args = build_parser().parse_args(["run", *flags])

    assert args.verbose == expected


@pytest.mark.parametrize(
    ("value", "expected"),
    [(-1, 0), (0, 0), (1, 1), (2, 2), (3, 2)],
)
def test_runtime_verbosity_is_capped(value: int, expected: int) -> None:
    assert run_command._verbosity(SimpleNamespace(verbose=value)) == expected


def test_run_router_choices_are_fail_closed() -> None:
    parser = build_parser()

    assert parser.parse_args(["run", "--router", "mockrouter"]).router == "mockrouter"
    with pytest.raises(SystemExit):
        parser.parse_args(["run", "--router", "other"])


def test_run_router_help_uses_router_name(capsys) -> None:
    parser = build_parser()

    with pytest.raises(SystemExit):
        parser.parse_args(["run", "--help"])
    output = capsys.readouterr().out

    assert "--router {mockrouter,dynamo}" in output
    assert "--backend" not in output
    assert "routerless" not in output


def test_mockrouter_router_loader_does_not_import_external_dynamo() -> None:
    code = """
import sys
from benchmarks.kvccbench.kvccbench.commands.run import _load_router_class
router = _load_router_class('mockrouter')
assert router.__name__ == 'MockRouterExecutionRouter'
assert not any(name == 'dynamo' or name.startswith('dynamo.') for name in sys.modules)
"""
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPO_ROOT,
        check=False,
        text=True,
        capture_output=True,
    )

    assert result.returncode == 0, result.stderr


def test_router_loader_module_returns_mockrouter_router() -> None:
    from benchmarks.kvccbench.kvccbench.routers.loader import load_router_class

    router = load_router_class("mockrouter")

    assert router.__name__ == "MockRouterExecutionRouter"


def test_router_loader_rejects_routerless_alias() -> None:
    from benchmarks.kvccbench.kvccbench.routers.loader import load_router_class

    with pytest.raises(ValueError, match="unknown router: routerless"):
        load_router_class("routerless")


def test_cli_router_loader_reports_unknown_router() -> None:
    from benchmarks.kvccbench.kvccbench.routers.loader import load_router_class

    with pytest.raises(ValueError, match="unknown router: other"):
        load_router_class("other")


def test_cli_router_loader_rejects_routerless_alias() -> None:
    from benchmarks.kvccbench.kvccbench.commands.run import _load_router_class

    with pytest.raises(ValueError, match="unknown router: routerless"):
        _load_router_class("routerless")


def test_replay_and_inspect_commands_parse_common_options() -> None:
    parser = build_parser()

    replay = parser.parse_args(
        [
            "replay",
            "--trace",
            "/tmp/kvccbench/run/execution_trace.ndjson",
            "--mode",
            "dataplane",
            "--config",
            "replay.toml",
            "--output-dir",
            "/tmp/replay",
            "--log-level",
            "WARNING",
            "--dry-run",
        ]
    )
    inspect = parser.parse_args(
        [
            "inspect",
            "--run-dir",
            "/tmp/kvccbench/run",
            "--config",
            "inspect.toml",
            "--output-dir",
            "/tmp/inspect",
            "--log-level",
            "ERROR",
            "--dry-run",
        ]
    )

    assert replay.command == "replay"
    assert replay.trace == "/tmp/kvccbench/run/execution_trace.ndjson"
    assert replay.mode == "dataplane"
    assert replay.config == "replay.toml"
    assert replay.output_dir == "/tmp/replay"
    assert replay.log_level == "WARNING"
    assert replay.dry_run is True
    assert inspect.command == "inspect"
    assert inspect.run_dir == "/tmp/kvccbench/run"
    assert inspect.config == "inspect.toml"
    assert inspect.output_dir == "/tmp/inspect"
    assert inspect.log_level == "ERROR"
    assert inspect.dry_run is True


def test_analyze_command_requires_paths_and_supports_dry_run() -> None:
    parser = build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["analyze", "--runs-file", "runs.txt"])
    with pytest.raises(SystemExit):
        parser.parse_args(["analyze", "--output-dir", "analysis"])

    args = parser.parse_args(
        [
            "analyze",
            "--runs-file",
            "runs.txt",
            "--output-dir",
            "analysis",
            "--dry-run",
            "--mode",
            "assignment",
        ]
    )

    assert args.runs_file == "runs.txt"
    assert args.output_dir == "analysis"
    assert args.dry_run is True
    assert args.mode == "assignment"


def test_dry_run_subcommands_return_success(tmp_path: Path, capsys) -> None:
    config_path = _write_valid_scenario_config(tmp_path)
    assert (
        main(
            [
                "run",
                "--config",
                str(config_path),
                "--dry-run",
                "--verbose",
                "--num-workers",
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
        )
        == 0
    )
    assert main(["replay", "--dry-run", "--trace", "trace.ndjson"]) == 0
    assert main(["inspect", "--dry-run", "--run-dir", "/tmp/run"]) == 0

    output = capsys.readouterr().out
    assert '"num_requests": 1' in output
    assert '"verbose"' not in output
    assert "kvccbench replay dry-run" in output
    assert "kvccbench inspect dry-run" in output


def test_dry_run_rejects_inconsistent_scenario_geometry(capsys) -> None:
    assert main(["run", "--dry-run", "--isl", "4096"]) == 2

    error = capsys.readouterr().err
    assert "isl must equal 272" in error


def test_valid_dry_run_preserves_scenario_geometry(tmp_path: Path, capsys) -> None:
    config_path = _write_valid_scenario_config(tmp_path)

    assert main(["run", "--dry-run", "--config", str(config_path)]) == 0

    output = json.loads(capsys.readouterr().out)
    assert output["model"]["max_model_len"] == 304
    assert output["cache"]["num_gpu_blocks_override"] == 19
    assert output["workload"]["isl"] == 272
    assert output["workload"]["shared_prefix_ratio"] == 0.0
    assert output["workload"]["preparation_batch_size"] == 2
    assert output["workload"]["concurrency"] == 2


def test_functional_validation_accepts_scaling_workload() -> None:
    config = resolve_config(environ={})
    config = replace(
        config,
        workload=replace(
            config.workload,
            num_requests=100,
            warmup_requests=10,
            concurrency=8,
            remote_g2_ratio=0.5,
        ),
    )

    run_command._validate_functional_run(config)


def test_functional_validation_accepts_more_than_four_workers() -> None:
    config = resolve_config(
        cli={
            "num_workers": 5,
            "worker_gpus": "0,1,2,3,4",
        },
        environ={},
    )

    run_command._validate_functional_run(config)


def test_cli_builds_scenario_requests_with_configured_prompt_geometry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = resolve_config(environ={})
    config = replace(
        config,
        workload=replace(
            config.workload,
            isl=272,
            osl=8,
            num_requests=2,
            warmup_requests=1,
            concurrency=2,
            preparation_batch_size=2,
            remote_g2_ratio=0.25,
            shared_prefix_ratio=0.0,
        ),
    )

    tokenizer = SimpleNamespace(
        encode=lambda _text, **_kwargs: list(range(20_000, 20_016))
    )
    monkeypatch.setattr(
        run_command,
        "_load_request_tokenizer",
        lambda _model: tokenizer,
    )

    requests = run_command._build_requests(config)

    assert len(requests) == 3
    assert all(len(request.prompt_token_ids) == 272 for request in requests)
    assert [request.schedule.phase for request in requests] == [
        "warmup",
        "measured",
        "measured",
    ]
    assert all(
        request.prompt_token_ids[-16:] == tuple(range(20_000, 20_016))
        for request in requests
    )


def test_source_tree_wrapper_prints_help() -> None:
    wrapper = REPO_ROOT / "benchmarks" / "kvccbench" / "bin" / "kvccbench"
    env = os.environ.copy()
    env.pop("KVCCBENCH_PYTHON", None)

    result = subprocess.run(
        [str(wrapper), "--help"],
        cwd=REPO_ROOT,
        env=env,
        check=False,
        text=True,
        capture_output=True,
    )

    assert result.returncode == 0
    assert "run" in result.stdout
    assert "replay" in result.stdout
    assert "inspect" in result.stdout
    assert "analyze" in result.stdout


def test_source_tree_wrapper_uses_path_python_by_default(tmp_path) -> None:
    wrapper = REPO_ROOT / "benchmarks" / "kvccbench" / "bin" / "kvccbench"
    python_log = tmp_path / "python.log"
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    fake_python = fake_bin / "python"
    fake_python.write_text(
        f"#!/usr/bin/env bash\nprintf '%s\\n' \"$0 $*\" > {python_log}\n",
        encoding="utf-8",
    )
    fake_python.chmod(0o755)
    env = os.environ.copy()
    env.pop("KVCCBENCH_PYTHON", None)
    env["PATH"] = f"{fake_bin}{os.pathsep}{env['PATH']}"

    result = subprocess.run(
        [str(wrapper), "--help"],
        cwd=REPO_ROOT,
        env=env,
        check=False,
        text=True,
        capture_output=True,
    )

    assert result.returncode == 0
    assert python_log.read_text(encoding="utf-8").strip() == (
        f"{fake_python} -m benchmarks.kvccbench.kvccbench --help"
    )


def test_source_tree_wrapper_runs_outside_repository(tmp_path) -> None:
    wrapper_bin = REPO_ROOT / "benchmarks" / "kvccbench" / "bin"
    env = os.environ.copy()
    env["KVCCBENCH_PYTHON"] = sys.executable
    env["PATH"] = f"{wrapper_bin}{os.pathsep}{env['PATH']}"
    env.pop("PYTHONPATH", None)

    result = subprocess.run(
        ["kvccbench", "--help"],
        cwd=tmp_path,
        env=env,
        check=False,
        text=True,
        capture_output=True,
    )

    assert result.returncode == 0
    assert "run" in result.stdout
    assert "replay" in result.stdout
    assert "inspect" in result.stdout
    assert "analyze" in result.stdout


def test_source_tree_wrapper_fails_closed_for_missing_python() -> None:
    wrapper = REPO_ROOT / "benchmarks" / "kvccbench" / "bin" / "kvccbench"
    env = os.environ.copy()
    env["KVCCBENCH_PYTHON"] = "/missing/kvccbench/python"

    result = subprocess.run(
        [str(wrapper), "--help"],
        cwd=REPO_ROOT,
        env=env,
        check=False,
        text=True,
        capture_output=True,
    )

    assert result.returncode != 0
    assert "KVCCBENCH_PYTHON" in result.stderr
    assert "/missing/kvccbench/python" in result.stderr
