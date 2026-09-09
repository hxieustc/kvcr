# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

from collections.abc import Sequence

from benchmarks.kvccbench.kvccbench.config import KVCCBenchConfig
from benchmarks.kvccbench.kvccbench.metrics import TransferMetrics
from benchmarks.kvccbench.kvccbench.reporting.formatting import (
    is_integer_at_least,
)


def derive_cache_capacity(
    config: KVCCBenchConfig,
    transfers: Sequence[TransferMetrics],
    *,
    configured_g1_blocks: int,
) -> dict[str, object]:
    block_sizes = set()
    resolution_valid = True
    for transfer in transfers:
        if transfer.status != "completed":
            continue
        blocks = transfer.remote_blocks_completed
        transferred = transfer.transfer_bytes
        if (
            not is_integer_at_least(blocks, minimum=1)
            or not is_integer_at_least(transferred, minimum=1)
            or transferred % blocks
        ):
            resolution_valid = False
            break
        block_sizes.add(transferred // blocks)
    bytes_per_block = (
        next(iter(block_sizes)) if resolution_valid and len(block_sizes) == 1 else None
    )
    workers = []
    for worker in config.workers:
        resolved_g1_bytes = (
            configured_g1_blocks * bytes_per_block
            if bytes_per_block is not None
            else None
        )
        usable_blocks = (
            config.cache.cpu_bytes_to_use // bytes_per_block
            if bytes_per_block is not None
            else None
        )
        usable_bytes = (
            usable_blocks * bytes_per_block if usable_blocks is not None else None
        )
        workers.append(
            {
                "worker_id": worker.id,
                "configured_g1_blocks": configured_g1_blocks,
                "gpu_memory_utilization": config.cache.gpu_memory_utilization,
                "resolved_g1_bytes": resolved_g1_bytes,
                "configured_g2_bytes": config.cache.cpu_bytes_to_use,
                "resolved_g2_usable_blocks": usable_blocks,
                "resolved_g2_usable_bytes": usable_bytes,
            }
        )
    return {
        "resolved_bytes_per_block": bytes_per_block,
        "workers": workers,
    }
