# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import argparse
from collections.abc import Sequence

from benchmarks.kvccbench.kvccbench.commands import (
    analyze as analyze_command,
)
from benchmarks.kvccbench.kvccbench.commands import (
    inspect as inspect_command,
)
from benchmarks.kvccbench.kvccbench.commands import (
    replay as replay_command,
)
from benchmarks.kvccbench.kvccbench.commands import (
    run as run_command,
)

_VISIBLE_ROUTERS = ("mockrouter", "dynamo")


def _parse_router(value: str) -> str:
    if value not in _VISIBLE_ROUTERS:
        raise argparse.ArgumentTypeError(
            f"router must be one of: {', '.join(_VISIBLE_ROUTERS)}"
        )
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="kvccbench",
        description="Run KVCC functional benchmarks and replay traces.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser(
        "run",
        help="run a KVCC functional check or benchmark",
    )
    _add_common_options(run_parser)
    run_parser.add_argument(
        "--router",
        metavar="{mockrouter,dynamo}",
        type=_parse_router,
    )
    run_parser.add_argument("--num-workers", type=int)
    run_parser.add_argument("--worker-gpus")
    run_parser.add_argument("--model")
    run_parser.add_argument("--vllm-dir")
    run_parser.add_argument("--isl", type=int)
    run_parser.add_argument("--osl", type=int)
    run_parser.add_argument("--num-requests", type=int)
    run_parser.add_argument("--warmup-requests", type=int)
    run_parser.add_argument("--concurrency", type=int)
    run_parser.add_argument("--remote-g2-ratio", type=float)
    run_parser.add_argument(
        "--checksum",
        choices=("off", "sample", "full"),
        help=(
            "block checksum validation mode: off disables block hashing, "
            "sample hashes a deterministic subset, full hashes every block"
        ),
    )
    run_parser.add_argument("--checksum-sample-blocks", type=int)
    run_parser.add_argument("--operation-timeout-ms", type=int)
    run_parser.add_argument("--trace-path")
    run_parser.add_argument("--trace-format")
    run_parser.add_argument("--replay-policy")
    run_parser.add_argument(
        "-v",
        "--verbose",
        action="count",
        default=0,
        help=(
            "increase verbosity: -v streams worker logs; "
            "-vv also prints request and transfer details"
        ),
    )
    run_parser.set_defaults(handler=run_command.run)

    replay_parser = subparsers.add_parser(
        "replay",
        help="replay a saved KVCCBench execution trace",
    )
    _add_common_options(replay_parser)
    replay_parser.add_argument("--trace", required=True)
    replay_parser.add_argument(
        "--mode",
        choices=("full", "dataplane"),
        default="full",
    )
    replay_parser.set_defaults(handler=replay_command.replay)

    inspect_parser = subparsers.add_parser(
        "inspect",
        help="inspect an existing KVCCBench run directory",
    )
    _add_common_options(inspect_parser)
    inspect_parser.add_argument("--run-dir", required=True)
    inspect_parser.set_defaults(handler=inspect_command.inspect)

    analyze_parser = subparsers.add_parser(
        "analyze",
        help="analyze manually collected KVCCBench runs",
    )
    analyze_parser.add_argument("--runs-file", required=True)
    analyze_parser.add_argument("--output-dir", required=True)
    analyze_parser.add_argument("--dry-run", action="store_true")
    analyze_parser.add_argument(
        "--mode",
        choices=("experiment", "assignment"),
        default="experiment",
    )
    analyze_parser.set_defaults(handler=analyze_command.analyze)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        return _system_exit_code(exc)

    return args.handler(args)


def _add_common_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config")
    parser.add_argument("--output-dir")
    parser.add_argument("--log-level", default="INFO")
    parser.add_argument("--dry-run", action="store_true")


def _system_exit_code(exc: SystemExit) -> int:
    if isinstance(exc.code, int):
        return exc.code
    return 1
