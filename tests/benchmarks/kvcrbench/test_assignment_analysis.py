# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import json
from pathlib import Path

from benchmarks.kvcrbench.kvcrbench.analysis.assignment import (
    analyze_assignment_runs,
)


def _write_run(path: Path, *, group: str, worker: int, ttft_ns: int) -> None:
    path.mkdir()
    path.joinpath("summary.json").write_text(
        json.dumps(
            {
                "outcome": {
                    "requests": {"completed": 1, "expected": 1},
                    "transfers": {"completed": 0, "total": 0},
                    "output_tokens": {"completed": 8, "expected": 8},
                },
                "requests": {
                    "ttft_ns": {
                        "samples": 1,
                        "mean": ttft_ns,
                        "p50": ttft_ns,
                        "p90": ttft_ns,
                        "p99": ttft_ns,
                    }
                },
                "assignment_profile": {
                    "enabled": True,
                    "group_id": group,
                    "target_worker_id": worker,
                    "local_tier": "g1",
                    "local_blocks": 4,
                    "remote_blocks": 2,
                    "miss_blocks": 2,
                    "cacheable_prompt_blocks": 8,
                    "block_size": 32,
                },
            }
        ),
        encoding="utf-8",
    )


def test_assignment_analysis_selects_oracle_worker(tmp_path: Path) -> None:
    run_a = tmp_path / "a"
    run_b = tmp_path / "b"
    _write_run(run_a, group="g", worker=1, ttft_ns=100_000_000)
    _write_run(run_b, group="g", worker=2, ttft_ns=80_000_000)

    result = analyze_assignment_runs((run_a, run_b), tmp_path / "out", dry_run=True)

    group = result["groups"][0]
    assert group["group_id"] == "g"
    assert group["oracle_worker_id"] == 2
    assert group["oracle_ttft_ms"] == 80.0
