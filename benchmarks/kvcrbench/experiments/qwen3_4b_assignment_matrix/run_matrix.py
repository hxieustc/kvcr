#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import regex as re

DEFAULT_CONFIG_GLOB = "[0-9][0-9]_qwen3-4b-*.toml"
ENGINE_ID_RE = re.compile(r"engine_id:\s*([-._A-Za-z0-9]+)")


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def default_output_dir() -> Path:
    value = os.environ.get("KVCRBENCH_MATRIX_OUTPUT_DIR")
    if value:
        return Path(value)
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    return Path(f"/tmp/kvcrbench-qwen3-cost-matrix-rerun-{timestamp}")


def build_parser(experiment_dir: Path) -> argparse.ArgumentParser:
    vllm_dir = Path(__file__).resolve().parents[4]  # KVCR checkout
    parser = argparse.ArgumentParser(
        description="Run the Qwen3-4B KVCRBench assignment matrix.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--output-dir", type=Path, default=default_output_dir())
    parser.add_argument(
        "--worker-gpus",
        default=os.environ.get("KVCRBENCH_MATRIX_WORKER_GPUS", "0,1"),
        help="Comma-separated worker GPU list.",
    )
    parser.add_argument("--vllm-dir", type=Path, default=vllm_dir)
    parser.add_argument("--kvcrbench-bin", type=Path)
    parser.add_argument(
        "--python",
        dest="python_path",
        default=os.environ.get("KVCRBENCH_PYTHON"),
        help="Python interpreter passed via KVCRBENCH_PYTHON.",
    )
    parser.add_argument(
        "--timeout-seconds",
        type=float,
        default=float(os.environ.get("KVCRBENCH_MATRIX_TIMEOUT_SECONDS", "3600")),
        help="Per-cell wall timeout.",
    )
    parser.add_argument(
        "--config-glob",
        default=os.environ.get("KVCRBENCH_MATRIX_CONFIG_GLOB", DEFAULT_CONFIG_GLOB),
        help="Config filename glob.",
    )
    return parser


def extract_run_dir(log_text: str) -> str:
    lines = log_text.splitlines()
    for index, line in enumerate(lines[:-1]):
        if line.strip() == "Run directory:":
            return lines[index + 1].strip()
    return ""


def extract_engine_ids(log_text: str) -> tuple[str, ...]:
    return tuple(dict.fromkeys(ENGINE_ID_RE.findall(log_text)))


def cleanup_cell_mmap_files(
    log_path: Path,
    *,
    run_dir: Path | None = None,
    shm_dir: Path = Path("/dev/shm"),
) -> tuple[Path, ...]:
    log_paths = [log_path]
    if run_dir is not None:
        log_paths.extend(sorted((run_dir / "workers").glob("worker-*.log")))

    engine_ids: dict[str, None] = {}
    for path in log_paths:
        if not path.exists():
            continue
        for engine_id in extract_engine_ids(
            path.read_text(encoding="utf-8", errors="replace")
        ):
            engine_ids[engine_id] = None

    removed: list[Path] = []
    for engine_id in engine_ids:
        path = shm_dir / f"vllm_offload_{engine_id}.mmap"
        try:
            path.unlink()
        except FileNotFoundError:
            continue
        else:
            removed.append(path)
    return tuple(removed)


def run_cell(
    command: list[str],
    *,
    env: dict[str, str],
    log_path: Path,
    timeout_seconds: float,
) -> int:
    with log_path.open("w", encoding="utf-8") as log_file:
        process = subprocess.Popen(
            command,
            env=env,
            stderr=subprocess.STDOUT,
            stdout=log_file,
            start_new_session=True,
        )
        try:
            return process.wait(timeout=timeout_seconds)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            return 124


def main() -> int:
    experiment_dir = Path(__file__).resolve().parent
    args = build_parser(experiment_dir).parse_args()

    config_dir = experiment_dir / "configs"
    configs = sorted(config_dir.glob(args.config_glob))
    if not configs:
        print(f"no configs matched {config_dir / args.config_glob}", file=sys.stderr)
        return 2

    kvcrbench_bin = args.kvcrbench_bin
    if kvcrbench_bin is None:
        kvcrbench_bin = args.vllm_dir / "benchmarks/kvcrbench/bin/kvcrbench"

    env = os.environ.copy()
    env.setdefault("HF_HUB_OFFLINE", "1")
    env.setdefault("TRANSFORMERS_OFFLINE", "1")
    if args.python_path:
        env["KVCRBENCH_PYTHON"] = args.python_path

    logs_dir = args.output_dir / "logs"
    runs_dir = args.output_dir / "runs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    runs_dir.mkdir(parents=True, exist_ok=True)

    results_path = args.output_dir / "results.tsv"
    run_dirs_path = args.output_dir / "run_dirs.txt"
    runner_log_path = args.output_dir / "runner.log"
    runner_stdout_path = args.output_dir / "runner.stdout"

    results_path.write_text("", encoding="utf-8")
    run_dirs_path.write_text("", encoding="utf-8")
    runner_stdout_path.write_text(f"RUN_ROOT={args.output_dir}\n", encoding="utf-8")
    runner_log_path.write_text(f"started_at={now_iso()}\n", encoding="utf-8")

    failed = False
    with (
        results_path.open("a", encoding="utf-8") as results_file,
        run_dirs_path.open("a", encoding="utf-8") as run_dirs_file,
        runner_log_path.open("a", encoding="utf-8") as runner_log_file,
    ):
        for config in configs:
            index, stem = config.name.split("_", 1)
            name = config.stem
            log_path = logs_dir / f"{index}_{name}.log"
            print(f"START {index} {name} {now_iso()}", file=runner_log_file)
            runner_log_file.flush()

            command = [
                str(kvcrbench_bin),
                "run",
                "--router",
                "mockrouter",
                "--config",
                str(config),
                "--worker-gpus",
                args.worker_gpus,
                "--output-dir",
                str(runs_dir),
                "--vllm-dir",
                str(args.vllm_dir),
                "--checksum",
                "off",
                "--operation-timeout-ms",
                "30000",
            ]
            rc = run_cell(
                command,
                env=env,
                log_path=log_path,
                timeout_seconds=args.timeout_seconds,
            )
            run_dir = extract_run_dir(
                log_path.read_text(encoding="utf-8", errors="replace")
            )
            removed_mmaps = cleanup_cell_mmap_files(
                log_path,
                run_dir=Path(run_dir) if run_dir else None,
            )
            if run_dir:
                print(run_dir, file=run_dirs_file)
            print(f"{index}\t{rc}\t{config}\t{run_dir}", file=results_file)
            print(
                f"END {index} {stem.removesuffix('.toml')} "
                f"rc={rc} run_dir={run_dir} {now_iso()}",
                file=runner_log_file,
            )
            if removed_mmaps:
                print(
                    f"CLEANUP {index} stale_mmaps={len(removed_mmaps)} "
                    + ",".join(path.name for path in removed_mmaps),
                    file=runner_log_file,
                )
            results_file.flush()
            run_dirs_file.flush()
            runner_log_file.flush()
            failed = failed or rc != 0

        print(f"finished_at={now_iso()}", file=runner_log_file)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
