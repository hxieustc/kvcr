# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import textwrap
from collections.abc import Sequence
from pathlib import Path

from benchmarks.kvcrbench.kvcrbench.config import KVCRBenchConfig
from benchmarks.kvcrbench.kvcrbench.reporting.formatting import (
    UNAVAILABLE,
    display_bytes,
    render_dashboard,
    render_dashboard_section,
)
from benchmarks.kvcrbench.kvcrbench.reporting.tables import render_dashboard_rows
from benchmarks.kvcrbench.kvcrbench.worker.hardware import HardwareInventory


def render_startup(
    config: KVCRBenchConfig,
    run_dir: Path,
    hardware: HardwareInventory,
    *,
    configured_g1_blocks: int,
) -> str:
    revision = config.model.revision or UNAVAILABLE
    tp_values = {worker.tensor_parallel_size for worker in config.workers}
    tensor_parallelism = (
        f"{next(iter(tp_values))} per worker"
        if len(tp_values) == 1
        else ", ".join(
            f"worker {worker.id}: {worker.tensor_parallel_size}"
            for worker in config.workers
        )
    )
    identity = "\n".join(
        (
            "Run directory:",
            textwrap.indent(str(run_dir), "  "),
            "Model:",
            textwrap.indent(config.model.name, "  "),
            "",
            _render_paired_rows(
                (
                    ("Router", config.run.router, "Revision", revision),
                    (
                        "Dtype",
                        config.model.dtype,
                        "KV block",
                        f"{config.model.block_size} tokens",
                    ),
                    (
                        "Workers",
                        str(len(config.workers)),
                        "Tensor par.",
                        tensor_parallelism,
                    ),
                )
            ),
        )
    )
    workload = render_dashboard_section(
        "WORKLOAD",
        render_dashboard_rows(
            (
                "Requests",
                "ISL (tokens)",
                "OSL (tokens)",
                "Concurrency",
                "Remote G2",
            ),
            (
                (
                    str(config.workload.num_requests),
                    str(config.workload.isl),
                    str(config.workload.osl),
                    str(config.workload.concurrency),
                    f"{config.workload.remote_g2_ratio * 100:.1f}%",
                ),
            ),
            right_aligned=range(5),
        ),
    )
    gpu_by_index = {gpu.index: gpu for gpu in hardware.gpus}
    worker_rows = []
    for position, worker in enumerate(config.workers):
        gpu_names = []
        gpu_memory = []
        for index in worker.gpus:
            gpu = gpu_by_index.get(index)
            gpu_names.append(gpu.name if gpu is not None else UNAVAILABLE)
            gpu_memory.append(
                display_bytes(gpu.memory_total_bytes)
                if gpu is not None
                else UNAVAILABLE
            )
        role = "Source" if position == 0 else "Target" if position == 1 else "Worker"
        worker_rows.append(
            (
                role,
                str(worker.id),
                ",".join(map(str, worker.gpus)),
                str(worker.tensor_parallel_size),
                ", ".join(gpu_names),
                ", ".join(gpu_memory),
                f"{configured_g1_blocks} blocks",
                f"{config.cache.gpu_memory_utilization * 100:.1f}%",
                display_bytes(config.cache.cpu_bytes_to_use),
            )
        )
    workers = render_dashboard_section(
        "WORKERS AND CONFIGURED CACHE",
        render_dashboard_rows(
            (
                "Role",
                "ID",
                "GPUs",
                "TP",
                "GPU",
                "VRAM",
                "G1",
                "GPU budget",
                "G2 pinned",
            ),
            worker_rows,
            right_aligned=(1, 3, 5, 6, 7, 8),
        ),
    )
    return render_dashboard("KVCRBENCH RUN", (identity, workload, workers))


def _render_paired_rows(rows: Sequence[Sequence[str]]) -> str:
    widths = [max(len(row[index]) for row in rows) for index in range(3)]
    return "\n".join(
        "  ".join(
            (
                row[0].ljust(widths[0]),
                row[1].ljust(widths[1]),
                row[2].ljust(widths[2]),
                row[3],
            )
        )
        for row in rows
    )
