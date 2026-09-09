# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import csv
import json
import os
import platform
import socket
import subprocess
import sys
import time
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from benchmarks.kvccbench.kvccbench.artifacts.events import NDJSONWriter
from benchmarks.kvccbench.kvccbench.config import KVCCBenchConfig

if TYPE_CHECKING:
    from benchmarks.kvccbench.kvccbench.metrics import TransferMetrics


@dataclass(frozen=True)
class RunArtifacts:
    run_id: str
    run_dir: Path
    workers_dir: Path
    config_path: Path
    manifest_path: Path
    summary_path: Path
    normalized_workload_path: Path
    execution_trace_path: Path
    events_path: Path
    request_metrics_path: Path
    transfer_metrics_path: Path
    transfer_metrics_json_path: Path
    raw_io_path: Path

    @classmethod
    def create(cls, output_dir: str | Path, run_name: str) -> RunArtifacts:
        root = Path(output_dir)
        root.mkdir(parents=True, exist_ok=True)
        while True:
            run_id = _make_run_id(run_name)
            run_dir = root / run_id
            try:
                run_dir.mkdir()
                break
            except FileExistsError:
                continue
        workers_dir = run_dir / "workers"
        workers_dir.mkdir()
        return cls(
            run_id=run_id,
            run_dir=run_dir,
            workers_dir=workers_dir,
            config_path=run_dir / "config.effective.toml",
            manifest_path=run_dir / "manifest.json",
            summary_path=run_dir / "summary.json",
            normalized_workload_path=run_dir / "normalized_workload.ndjson",
            execution_trace_path=run_dir / "execution_trace.ndjson",
            events_path=run_dir / "events.ndjson",
            request_metrics_path=run_dir / "request_metrics.csv",
            transfer_metrics_path=run_dir / "transfer_metrics.csv",
            transfer_metrics_json_path=run_dir / "transfer_metrics.json",
            raw_io_path=run_dir / "raw_io.ndjson",
        )

    def write_effective_config(self, config: dict[str, Any]) -> None:
        self.config_path.write_text(_to_toml(config), encoding="utf-8")

    def write_manifest(self, manifest: dict[str, Any]) -> None:
        _write_json(self.manifest_path, manifest)

    def write_summary(self, summary: dict[str, Any]) -> None:
        _write_json(self.summary_path, summary)

    def open_events(self) -> NDJSONWriter:
        return NDJSONWriter(self.events_path)

    def open_normalized_workload(self) -> NDJSONWriter:
        return NDJSONWriter(self.normalized_workload_path)

    def open_execution_trace(self) -> NDJSONWriter:
        return NDJSONWriter(self.execution_trace_path)

    def open_raw_io(self) -> NDJSONWriter:
        return NDJSONWriter(self.raw_io_path)

    def append_request_metric(self, row: dict[str, Any]) -> None:
        _append_csv_row(self.request_metrics_path, row)

    def append_transfer_metric(self, row: dict[str, Any]) -> None:
        _append_csv_row(self.transfer_metrics_path, row)

    def write_transfer_metrics(
        self,
        transfers: Sequence[TransferMetrics],
        aggregate: dict[str, object],
    ) -> None:
        _write_json(
            self.transfer_metrics_json_path,
            {
                "schema_version": 1,
                "run_id": self.run_id,
                "transfers": [transfer.to_dict() for transfer in transfers],
                "aggregate": aggregate,
            },
        )


def _make_run_id(run_name: str) -> str:
    safe_name = "".join(
        char if char.isalnum() or char in ("-", "_") else "-"
        for char in run_name.strip().lower()
    ).strip("-")
    if not safe_name:
        safe_name = "kvccbench"
    timestamp = time.strftime("%Y%m%d-%H%M%S", time.gmtime())
    suffix = uuid.uuid4().hex
    return f"{safe_name}-{timestamp}-{suffix}"


def build_manifest(
    config: KVCCBenchConfig,
    *,
    run_id: str,
    repo_root: str | Path | None = None,
    environ: dict[str, str] | None = None,
    tokenizer_revision: str | None = None,
    prefix_cache_hash_algorithm: str | None = None,
    resolved_block_sizes: dict[str, int] | None = None,
    hardware: dict[str, Any] | None = None,
) -> dict[str, Any]:
    env = os.environ if environ is None else environ
    root = Path(repo_root) if repo_root is not None else _default_repo_root()
    block_sizes = (
        {"tokens": config.model.block_size}
        if resolved_block_sizes is None
        else dict(sorted(resolved_block_sizes.items()))
    )
    return {
        "run_id": run_id,
        "host": {
            "name": socket.gethostname(),
            "platform": platform.platform(),
        },
        "python": {
            "executable": sys.executable,
            "version": sys.version,
        },
        "model": {
            "name": config.model.name,
            "revision": config.model.revision,
            "tokenizer_revision": tokenizer_revision,
            "dtype": config.model.dtype,
            "max_model_len": config.model.max_model_len,
            "block_size": config.model.block_size,
        },
        "hashing": {
            "python_hash_seed": env.get("PYTHONHASHSEED"),
            "use_integer_block_hashes": env.get("VLLM_KV_EVENTS_USE_INT_BLOCK_HASHES"),
            "prefix_cache_hash_algorithm": prefix_cache_hash_algorithm,
        },
        "resolved_block_sizes": block_sizes,
        "hardware": hardware,
        "worker_assignments": [
            {
                "worker_id": worker.id,
                "gpus": list(worker.gpus),
                "tensor_parallel_size": worker.tensor_parallel_size,
            }
            for worker in config.workers
        ],
        "vllm_git": {
            "branch": _git_output(root, "branch", "--show-current"),
            "sha": _git_output(root, "rev-parse", "HEAD"),
        },
        "cuda_env": _filter_env(env, ("CUDA_", "NVIDIA_")),
        "kvcc_env": _filter_env(env, ("KVCC_", "VLLM_KVCC_")),
        "nixl_env": _filter_env(env, ("NIXL_", "VLLM_NIXL_")),
        "created_wall_time_ns": time.time_ns(),
    }


def _default_repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _git_output(repo_root: Path, *args: str) -> str | None:
    try:
        result = subprocess.run(
            ["git", *args],
            cwd=repo_root,
            check=False,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if result.returncode != 0:
        return None
    value = result.stdout.strip()
    return value if value else None


def _filter_env(env: dict[str, str], prefixes: tuple[str, ...]) -> dict[str, str]:
    return {
        key: env[key]
        for key in sorted(env)
        if any(key.startswith(prefix) for prefix in prefixes)
    }


def _write_json(path: Path, data: dict[str, Any]) -> None:
    serialized = json.dumps(data, allow_nan=False, indent=2, sort_keys=True)
    path.write_text(
        serialized + "\n",
        encoding="utf-8",
    )


def _append_csv_row(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists() or path.stat().st_size == 0
    fieldnames = list(row)
    if not write_header:
        with path.open(newline="", encoding="utf-8") as f:
            existing_fields = next(csv.reader(f), [])
        if set(existing_fields) != set(fieldnames):
            raise ValueError(
                f"CSV fields do not match existing header: {existing_fields}"
            )
        fieldnames = existing_fields
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def _to_toml(data: dict[str, Any]) -> str:
    lines: list[str] = []
    for key, value in data.items():
        if isinstance(value, dict):
            _write_table(lines, key, value)
        elif isinstance(value, list) and all(isinstance(item, dict) for item in value):
            for item in value:
                lines.append(f"[[{key}]]")
                _write_key_values(lines, item)
                lines.append("")
        else:
            lines.append(f"{key} = {_format_toml_value(value)}")
    return "\n".join(lines).rstrip() + "\n"


def _write_table(lines: list[str], name: str, values: dict[str, Any]) -> None:
    lines.append(f"[{name}]")
    _write_key_values(lines, values)
    lines.append("")


def _write_key_values(lines: list[str], values: dict[str, Any]) -> None:
    for key, value in values.items():
        lines.append(f"{key} = {_format_toml_value(value)}")


def _format_toml_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False).replace("\x7f", "\\u007f")
    if isinstance(value, list):
        return "[" + ", ".join(_format_toml_value(item) for item in value) + "]"
    return str(value)
