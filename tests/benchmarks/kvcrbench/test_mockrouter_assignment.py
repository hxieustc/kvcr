# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from benchmarks.kvcrbench.kvcrbench.routers.mockrouter.assignment import (
    local_prefix_prompt_token_ids,
    remote_hash_slice,
)


def test_local_prefix_prompt_uses_exact_local_blocks() -> None:
    prompt = tuple(range(8 * 32))

    result = local_prefix_prompt_token_ids(prompt, block_size=32, local_blocks=3)

    assert result == prompt[: 3 * 32]


def test_local_prefix_prompt_returns_empty_for_zero_local_blocks() -> None:
    prompt = tuple(range(8 * 32))

    assert local_prefix_prompt_token_ids(prompt, block_size=32, local_blocks=0) == ()


def test_remote_hash_slice_starts_after_local_prefix() -> None:
    hashes = tuple(f"h{i}" for i in range(10))

    assert remote_hash_slice(hashes, local_blocks=3, remote_blocks=4) == (
        "h3",
        "h4",
        "h5",
        "h6",
    )
