# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

from collections.abc import Sequence
from typing import TypeVar

T = TypeVar("T")


def local_prefix_prompt_token_ids(
    prompt_token_ids: Sequence[int],
    *,
    block_size: int,
    local_blocks: int,
) -> tuple[int, ...]:
    if block_size <= 0:
        raise ValueError("block_size must be positive")
    if local_blocks < 0:
        raise ValueError("local_blocks must be nonnegative")
    if local_blocks == 0:
        return ()
    required_tokens = local_blocks * block_size
    if len(prompt_token_ids) < required_tokens:
        raise ValueError("prompt is too short for local prefix preparation")
    return tuple(prompt_token_ids[:required_tokens])


def remote_hash_slice(
    block_hashes: Sequence[T],
    *,
    local_blocks: int,
    remote_blocks: int,
) -> tuple[T, ...]:
    if local_blocks < 0:
        raise ValueError("local_blocks must be nonnegative")
    if remote_blocks < 0:
        raise ValueError("remote_blocks must be nonnegative")
    end = local_blocks + remote_blocks
    if end > len(block_hashes):
        raise ValueError("remote slice exceeds available block hashes")
    return tuple(block_hashes[local_blocks:end])


__all__ = (
    "local_prefix_prompt_token_ids",
    "remote_hash_slice",
)
