# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import hashlib
import json
from dataclasses import FrozenInstanceError

import pytest

from benchmarks.kvccbench.kvccbench.run.workload import (
    NormalizedRequest,
    build_token_id_pool,
    generate_synthetic_requests,
    request_with_prompt,
)


def _generate(**overrides: object) -> tuple[NormalizedRequest, ...]:
    arguments: dict[str, object] = {
        "num_requests": 4,
        "isl": 10,
        "osl": 3,
        "block_size": 4,
        "token_ids": range(10, 42),
        "seed": 17,
        "shared_prefix_ratio": 0.5,
        "replay_policy": "concurrency",
        "concurrency": 2,
        "target_worker_policy": "round-robin",
        "remote_g2_ratio": 0.75,
    }
    arguments.update(overrides)
    return generate_synthetic_requests(**arguments)  # type: ignore[arg-type]


def test_same_seed_produces_identical_normalized_requests() -> None:
    first = _generate()
    second = _generate()

    assert first == second
    assert len(first) == 4
    assert all(len(request.prompt_token_ids) == 10 for request in first)
    assert all(request.isl == 10 and request.osl == 3 for request in first)
    assert all(len(request.logical_hash_ids) == 2 for request in first)


def test_normalized_requests_are_frozen_and_json_compatible() -> None:
    request = _generate(num_requests=1)[0]

    with pytest.raises(FrozenInstanceError):
        request.osl = 9  # type: ignore[misc]

    serialized = request.to_dict()
    assert serialized["prompt_token_ids"] == list(request.prompt_token_ids)
    assert serialized["logical_hash_ids"] == list(request.logical_hash_ids)
    assert json.loads(json.dumps(serialized)) == serialized


def test_request_with_prompt_updates_tokens_isl_and_logical_hashes() -> None:
    request = _generate(num_requests=1, isl=8, block_size=2)[0]

    updated = request_with_prompt(request, (1, 2, 3, 4, 5), block_size=2)

    assert updated.request_id == request.request_id
    assert updated.prompt_token_ids == (1, 2, 3, 4, 5)
    assert updated.isl == 5
    assert updated.logical_hash_ids == (
        hashlib.sha256(b"[1,2]").hexdigest(),
        hashlib.sha256(b"[3,4]").hexdigest(),
        hashlib.sha256(b"[5]").hexdigest(),
    )


def test_token_pool_excludes_special_ids_and_rejects_empty_pool() -> None:
    assert build_token_id_pool([5, 3, 5, 7], special_token_ids=[3, 99]) == (
        5,
        7,
    )

    with pytest.raises(ValueError, match="usable token-ID pool is empty"):
        build_token_id_pool([1, 2], special_token_ids=[1, 2])


def test_generated_prompts_only_use_valid_non_special_tokens() -> None:
    requests = _generate(
        token_ids=[1, 2, 3, 99],
        special_token_ids=[1, 99],
    )

    assert all(set(request.prompt_token_ids) <= {2, 3} for request in requests)


@pytest.mark.parametrize("isl", [8, 10])
def test_logical_hashes_cover_only_full_prompt_blocks(isl: int) -> None:
    requests = _generate(isl=isl, shared_prefix_ratio=1.0)

    assert all(len(request.prompt_token_ids) == isl for request in requests)
    assert all(len(request.logical_hash_ids) == isl // 4 for request in requests)
    assert len({request.logical_hash_ids for request in requests}) == 1


@pytest.mark.parametrize(
    ("ratio", "shared_tokens"),
    [(0.0, 0), (0.5, 5), (1.0, 10)],
)
def test_shared_prefix_ratio_controls_exact_shared_token_count(
    ratio: float, shared_tokens: int
) -> None:
    requests = _generate(shared_prefix_ratio=ratio)
    first = requests[0].prompt_token_ids

    assert all(
        request.prompt_token_ids[:shared_tokens] == first[:shared_tokens]
        for request in requests[1:]
    )
    if ratio < 1.0:
        assert len({request.prompt_token_ids for request in requests}) == 4
    else:
        assert len({request.prompt_token_ids for request in requests}) == 1


def test_equal_full_blocks_have_equal_content_hashes() -> None:
    requests = _generate(shared_prefix_ratio=0.5)

    assert len({request.logical_hash_ids[0] for request in requests}) == 1
    assert len({request.logical_hash_ids[1] for request in requests}) > 1


def test_unshared_suffix_content_is_dispersed_across_full_blocks() -> None:
    requests = _generate(
        num_requests=8,
        isl=256,
        block_size=16,
        token_ids=range(32),
        shared_prefix_ratio=0.5,
    )
    first_suffix_hashes = requests[0].logical_hash_ids[8:]

    for request in requests[1:]:
        differing_blocks = sum(
            left != right
            for left, right in zip(
                first_suffix_hashes,
                request.logical_hash_ids[8:],
                strict=True,
            )
        )
        assert differing_blocks == 8


def test_small_token_pool_still_produces_guaranteed_unique_suffixes() -> None:
    requests = _generate(
        num_requests=8,
        isl=6,
        block_size=2,
        token_ids=[10, 11],
        shared_prefix_ratio=0.5,
    )

    suffixes = {request.prompt_token_ids[3:] for request in requests}
    assert len(suffixes) == 8


def test_fixed_concurrency_assigns_bounded_stable_client_slots() -> None:
    requests = _generate(num_requests=5, concurrency=2)

    assert [request.client_slot for request in requests] == [0, 1, 0, 1, 0]
    assert [request.session_id for request in requests] == [
        "client-0",
        "client-1",
        "client-0",
        "client-1",
        "client-0",
    ]
    assert all(request.arrival_time_ms == 0.0 for request in requests)
    assert all(request.replay_policy == "concurrency" for request in requests)


def test_timestamp_mode_assigns_nondecreasing_arrivals() -> None:
    requests = _generate(
        replay_policy="timestamp",
        arrival_interval_ms=2.5,
    )

    assert [request.arrival_time_ms for request in requests] == [
        0.0,
        2.5,
        5.0,
        7.5,
    ]
    assert all(request.client_slot is None for request in requests)
    assert all(request.session_id is None for request in requests)


def test_target_policy_remote_ratio_and_sampling_are_preserved() -> None:
    requests = _generate(osl=19, seed=23)

    assert all(request.target_worker_policy == "round-robin" for request in requests)
    assert all(request.remote_g2_ratio == 0.75 for request in requests)
    assert [request.sampling_seed for request in requests] == [23, 24, 25, 26]
    assert all(request.temperature == 0.0 for request in requests)
    assert all(request.ignore_eos is True for request in requests)
    assert all(request.max_tokens == 19 for request in requests)


def test_sampling_seed_accepts_signed_int64_maximum() -> None:
    maximum_seed = 2**63 - 1

    request = _generate(num_requests=1, seed=maximum_seed)[0]

    assert request.sampling_seed == maximum_seed


@pytest.mark.parametrize(
    ("seed", "num_requests"),
    [(2**63, 1), (2**63 - 1, 2)],
)
def test_sampling_seed_range_must_fit_signed_int64(
    seed: int, num_requests: int
) -> None:
    with pytest.raises(ValueError, match="sampling seeds exceed signed int64"):
        _generate(seed=seed, num_requests=num_requests)


def test_timestamp_mode_rejects_last_arrival_overflow() -> None:
    with pytest.raises(ValueError, match="last arrival time must be finite"):
        _generate(
            num_requests=3,
            replay_policy="timestamp",
            arrival_interval_ms=1e308,
        )


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"num_requests": 0}, "num_requests must be positive"),
        ({"isl": 0}, "isl must be positive"),
        ({"osl": 0}, "osl must be positive"),
        ({"block_size": 0}, "block_size must be positive"),
        ({"shared_prefix_ratio": -0.1}, "shared_prefix_ratio"),
        ({"shared_prefix_ratio": 1.1}, "shared_prefix_ratio"),
        ({"concurrency": 0}, "concurrency must be positive"),
        ({"arrival_interval_ms": -1}, "arrival_interval_ms"),
        ({"token_ids": []}, "usable token-ID pool is empty"),
        ({"remote_g2_ratio": 1.1}, "remote_g2_ratio"),
        ({"replay_policy": "burst"}, "unknown replay_policy"),
    ],
)
def test_invalid_generation_settings_fail_closed(
    overrides: dict[str, object], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        _generate(**overrides)


def test_impossible_unique_suffixes_fail_actionably() -> None:
    with pytest.raises(ValueError, match="cannot generate 3 unique suffixes"):
        _generate(
            num_requests=3,
            isl=2,
            block_size=1,
            token_ids=[10],
            shared_prefix_ratio=0.5,
        )
