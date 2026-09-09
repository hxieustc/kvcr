# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import functools
import math

from benchmarks.kvccbench.kvccbench.routers.common.errors import HarnessFailure

FILL_PROMPT_TOKENS = 58
FILL_PROMPTS = (
    (
        "Modern cryptography protects online banking, private messages, and "
        "sensitive stored digital data safely by using mathematical techniques "
        "that make unauthorized access difficult. Public-key systems use "
        "related public and private keys, while symmetric systems use one "
        "shared secret key. Question: Which type of encryption uses a shared "
        "secret key?\nAnswer:"
    ),
    (
        "Plants use sunlight, water, and carbon dioxide during photosynthesis "
        "to make sugars that store chemical energy. Oxygen is released as a "
        "byproduct, and sugars support growth and cellular activity throughout "
        "the plant. Question: Which gas do plants absorb from the atmosphere "
        "during photosynthesis?\nAnswer:"
    ),
    (
        "Earth orbits the Sun once each year, while the Moon orbits Earth "
        "roughly once each month. Gravity keeps these bodies in their paths, "
        "influences ocean tides, and shapes the motion of objects throughout "
        "the solar system. Question: Which body does the Moon orbit?\nAnswer:"
    ),
)


def eviction_prompt_token_ids(
    prompt_token_ids: tuple[int, ...],
    variant: int,
) -> tuple[int, ...]:
    """Build an equally sized prompt with a distinct chained block hash."""
    if not prompt_token_ids:
        raise ValueError("eviction prompt requires token IDs")
    if variant < 0:
        raise ValueError("eviction prompt variant must be nonnegative")
    replacement = variant
    if replacement >= prompt_token_ids[0]:
        replacement += 1
    return (replacement, *prompt_token_ids[1:])


def eviction_variant_count(
    *,
    num_gpu_blocks: int,
    prompt_blocks: int,
) -> int:
    return math.ceil(num_gpu_blocks / prompt_blocks)


@functools.cache
def _load_tokenizer(model: str):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(model)


def tokenize_fill_prompts(model: str) -> tuple[list[int], ...]:
    tokenizer = _load_tokenizer(model)
    token_lists = tuple(
        tokenizer.encode(prompt, add_special_tokens=False) for prompt in FILL_PROMPTS
    )
    minimum = 3 * 16
    maximum = FILL_PROMPT_TOKENS + 16
    lengths = [len(tokens) for tokens in token_lists]
    if any(length < minimum or length > maximum for length in lengths):
        raise HarnessFailure(f"fill prompt geometry changed: {lengths}")
    return token_lists


__all__ = (
    "FILL_PROMPT_TOKENS",
    "FILL_PROMPTS",
    "eviction_prompt_token_ids",
    "eviction_variant_count",
    "tokenize_fill_prompts",
)
