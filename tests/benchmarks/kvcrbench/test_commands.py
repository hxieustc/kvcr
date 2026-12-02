# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

from benchmarks.kvcrbench.kvcrbench import cli


def test_cli_dispatches_to_command_modules() -> None:
    parser = cli.build_parser()

    cases = (
        (["run", "--dry-run"], "benchmarks.kvcrbench.kvcrbench.commands.run"),
        (
            ["replay", "--trace", "trace.ndjson", "--dry-run"],
            "benchmarks.kvcrbench.kvcrbench.commands.replay",
        ),
        (
            ["inspect", "--run-dir", "/tmp/kvcrbench/run", "--dry-run"],
            "benchmarks.kvcrbench.kvcrbench.commands.inspect",
        ),
        (
            [
                "analyze",
                "--runs-file",
                "runs.txt",
                "--output-dir",
                "analysis",
                "--dry-run",
            ],
            "benchmarks.kvcrbench.kvcrbench.commands.analyze",
        ),
    )

    for argv, expected_module in cases:
        args = parser.parse_args(argv)
        assert args.handler.__module__ == expected_module


def test_cli_no_longer_owns_command_body_helpers() -> None:
    moved = (
        "_run_with_artifacts",
        "_write_failure_artifacts",
        "_validate_functional_run",
        "_build_requests",
        "_replay",
        "_inspect",
        "_analyze",
    )

    assert [name for name in moved if hasattr(cli, name)] == []
