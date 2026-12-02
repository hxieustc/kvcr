# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol

from benchmarks.kvcrbench.kvcrbench.artifacts import RunArtifacts, build_manifest
from benchmarks.kvcrbench.kvcrbench.config import KVCRBenchConfig


class ArtifactFailureReporter(Protocol):
    def failed(self, message: object) -> None: ...


class CloseErrorCapture:
    def __init__(
        self,
        writer: Any,
        errors: list[BaseException],
    ) -> None:
        self._writer = writer
        self._errors = errors

    def __enter__(self):
        return self._writer.__enter__()

    def __exit__(self, *args: object) -> object:
        try:
            return self._writer.__exit__(*args)
        except KeyboardInterrupt as error:
            self._errors.append(error)
            return False
        except Exception as error:
            self._errors.append(error)
            return False


def write_run_metadata(
    config: KVCRBenchConfig,
    artifacts: RunArtifacts,
    *,
    hardware: dict[str, object] | None = None,
) -> None:
    artifacts.write_effective_config(config.to_toml_dict())
    artifacts.write_manifest(
        build_manifest(
            config,
            run_id=artifacts.run_id,
            repo_root=config.run.vllm_dir,
            prefix_cache_hash_algorithm="sha256",
            hardware=hardware,
        )
    )


def fatal_worker_log_lines(workers_dir: str | Path) -> list[str]:
    patterns = (
        "traceback",
        "segmentation fault",
        "fatal",
        "engine core initialization failed",
    )
    failures = []
    for path in sorted(Path(workers_dir).glob("*.log")):
        for line_number, line in enumerate(
            path.read_text(encoding="utf-8", errors="replace").splitlines(), 1
        ):
            lowered = line.lower()
            if "expected_test_error" in lowered:
                continue
            if any(pattern in lowered for pattern in patterns):
                failures.append(
                    f"fatal worker log {path.name}:{line_number}: {line.strip()}"
                )
    return failures


def mark_raw_io_failure(path: str | Path, failure_stage: str) -> None:
    raw_io_path = Path(path)
    records = [
        json.loads(line)
        for line in raw_io_path.read_text(encoding="utf-8").splitlines()
        if line
    ]
    for record in records:
        if record.get("failure_stage") is None:
            record["failure_stage"] = failure_stage
    raw_io_path.write_text(
        "".join(
            json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n"
            for record in records
        ),
        encoding="utf-8",
    )


def write_failure_artifact(
    summary: dict[str, object],
    label: str,
    write: Callable[[dict[str, object]], None],
    record: dict[str, object],
    reporter: ArtifactFailureReporter,
) -> bool:
    from benchmarks.kvcrbench.kvcrbench.run.failures import (
        append_summary_failure,
    )

    try:
        write(record)
    except KeyboardInterrupt:
        append_summary_failure(
            summary,
            f"{label} artifact: interrupted",
        )
        reporter.failed(f"{label} artifact interrupted")
        return True
    except Exception as artifact_error:
        append_summary_failure(
            summary,
            f"{label} artifact: {artifact_error}",
        )
        reporter.failed(artifact_error)
    return False
