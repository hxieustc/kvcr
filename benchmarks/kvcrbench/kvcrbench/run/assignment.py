# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

from benchmarks.kvcrbench.kvcrbench.run.execution import PreparedRequest


def assignment_profile_record(
    prepared: PreparedRequest,
    *,
    block_size: int | None = None,
) -> dict[str, object]:
    schedule = prepared.scenario.schedule
    remote_blocks = len(prepared.remote_block_hashes)
    cacheable_prompt_blocks = len(prepared.full_block_hashes)
    miss_blocks = cacheable_prompt_blocks - schedule.local_block_count - remote_blocks
    if miss_blocks < 0:
        raise ValueError("assignment profile has negative miss blocks")
    return {
        "enabled": schedule.assignment_enabled,
        "group_id": schedule.assignment_group_id,
        "source_worker_id": schedule.source_worker_id,
        "target_worker_id": schedule.target_worker_id,
        "local_tier": schedule.local_tier,
        "local_blocks": schedule.local_block_count,
        "remote_blocks": remote_blocks,
        "miss_blocks": miss_blocks,
        "remote_block_start": schedule.remote_block_start,
        "cacheable_prompt_blocks": cacheable_prompt_blocks,
        "block_size": (
            block_size if block_size is not None else _infer_block_size(prepared)
        ),
    }


def _infer_block_size(prepared: PreparedRequest) -> int | None:
    logical_blocks = len(prepared.scenario.logical_hash_ids)
    prompt_tokens = len(prepared.prompt_token_ids)
    if logical_blocks <= 0 or prompt_tokens % logical_blocks != 0:
        return None
    return prompt_tokens // logical_blocks


__all__ = ("assignment_profile_record",)
