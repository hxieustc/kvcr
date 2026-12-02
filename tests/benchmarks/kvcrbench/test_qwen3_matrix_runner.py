# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import importlib.util
from pathlib import Path


def _load_runner_module():
    path = (
        Path(__file__).parents[3]
        / "benchmarks/kvccbench/experiments/qwen3_4b_assignment_matrix/run_matrix.py"
    )
    spec = importlib.util.spec_from_file_location("qwen3_matrix_runner", path)
    assert spec is not None
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_cleanup_removes_only_engine_ids_seen_in_cell_log(tmp_path: Path) -> None:
    runner = _load_runner_module()
    shm_dir = tmp_path / "shm"
    shm_dir.mkdir()
    target = shm_dir / "vllm_offload_aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee.mmap"
    unrelated = shm_dir / "vllm_offload_ffffffff-bbbb-cccc-dddd-eeeeeeeeeeee.mmap"
    target.write_text("owned", encoding="utf-8")
    unrelated.write_text("other", encoding="utf-8")
    log_path = tmp_path / "cell.log"
    log_path.write_text(
        "Creating v1 connector with name: OffloadingConnector and engine_id: "
        "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee\n",
        encoding="utf-8",
    )

    removed = runner.cleanup_cell_mmap_files(log_path, shm_dir=shm_dir)

    assert removed == (target,)
    assert not target.exists()
    assert unrelated.exists()
