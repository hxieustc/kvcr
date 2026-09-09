# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections import Counter
from dataclasses import replace

import pytest

from benchmarks.kvccbench.kvccbench.config import resolve_config
from benchmarks.kvccbench.kvccbench.run.scenario import (
    ScenarioRequest,
    build_scenario_requests,
    build_schedule,
    minimum_scenario_gpu_blocks,
    ordered_pairs,
    preparation_batches,
    remote_block_count,
    scenario_prompt_tokens,
    validate_scenario_config,
)


@pytest.mark.parametrize("worker_count", [2, 3, 4, 5])
def test_ordered_pairs_are_complete_and_balanced(worker_count: int) -> None:
    worker_ids = tuple(range(worker_count))

    pairs = ordered_pairs(worker_ids)

    assert len(pairs) == worker_count * (worker_count - 1)
    assert all(source != target for source, target in pairs)
    assert set(pairs) == {
        (source, target)
        for source in worker_ids
        for target in worker_ids
        if source != target
    }


@pytest.mark.parametrize("worker_count", [2, 3, 4, 5])
@pytest.mark.parametrize("request_count", [10, 100])
def test_schedule_balances_pairs_and_endpoints(
    worker_count: int,
    request_count: int,
) -> None:
    worker_ids = tuple(range(worker_count))

    schedule = build_schedule(
        worker_ids=worker_ids,
        request_count=request_count,
        phase="measured",
        remote_g2_ratio=0.5,
        cacheable_blocks=16,
    )

    pair_counts = Counter(
        (request.source_worker_id, request.target_worker_id) for request in schedule
    )
    source_counts = Counter(request.source_worker_id for request in schedule)
    target_counts = Counter(request.target_worker_id for request in schedule)
    assert max(pair_counts.values()) - min(pair_counts.values()) <= 1
    assert max(source_counts.values()) - min(source_counts.values()) <= 1
    assert max(target_counts.values()) - min(target_counts.values()) <= 1
    assert {request.remote_block_count for request in schedule} == {8}


@pytest.mark.parametrize(
    ("ratio", "expected"),
    [(0.0, 0), (0.25, 4), (0.5, 8), (0.75, 12), (1.0, 16)],
)
def test_remote_ratio_maps_to_exact_blocks(
    ratio: float,
    expected: int,
) -> None:
    assert remote_block_count(ratio, 16) == expected


def test_remote_ratio_rejects_fractional_block_count() -> None:
    with pytest.raises(
        ValueError,
        match="must select a whole cacheable block count",
    ):
        remote_block_count(0.3, 16)


def test_schedule_phases_restart_pair_cycle_and_preserve_index_offset() -> None:
    warmup = build_schedule(
        worker_ids=(0, 1, 2),
        request_count=2,
        phase="warmup",
        remote_g2_ratio=0.25,
        cacheable_blocks=16,
    )
    measured = build_schedule(
        worker_ids=(0, 1, 2),
        request_count=2,
        phase="measured",
        remote_g2_ratio=0.25,
        cacheable_blocks=16,
        request_index_offset=2,
    )

    assert [
        (request.source_worker_id, request.target_worker_id) for request in warmup
    ] == [(request.source_worker_id, request.target_worker_id) for request in measured]
    assert [request.phase for request in warmup] == ["warmup", "warmup"]
    assert [request.phase for request in measured] == ["measured", "measured"]
    assert [request.request_index for request in measured] == [2, 3]


def test_preparation_batches_are_stable_and_bounded() -> None:
    schedule = build_schedule(
        worker_ids=(0, 1),
        request_count=5,
        phase="measured",
        remote_g2_ratio=1.0,
        cacheable_blocks=16,
    )

    batches = preparation_batches(schedule, 2)

    assert tuple(len(batch) for batch in batches) == (2, 2, 1)
    assert tuple(
        request.request_index for batch in batches for request in batch
    ) == tuple(range(5))


def test_prompt_geometry_includes_one_uncacheable_full_block() -> None:
    assert scenario_prompt_tokens(16, 16) == 272


def _valid_scenario_config():
    config = resolve_config(environ={})
    return replace(
        config,
        model=replace(config.model, max_model_len=288),
        cache=replace(config.cache, num_gpu_blocks_override=19),
        workload=replace(
            config.workload,
            isl=272,
            osl=8,
            concurrency=2,
            preparation_batch_size=2,
            shared_prefix_ratio=0.0,
        ),
    )


def test_scenario_config_validation_preserves_valid_config() -> None:
    config = _valid_scenario_config()

    assert validate_scenario_config(config) is config


@pytest.mark.parametrize(
    ("section", "overrides", "message"),
    [
        ("workload", {"isl": 4096}, "isl must equal 272"),
        (
            "workload",
            {"shared_prefix_ratio": 0.5},
            "shared_prefix_ratio must be zero",
        ),
        (
            "workload",
            {"concurrency": 3},
            "concurrency must not exceed preparation_batch_size",
        ),
        (
            "workload",
            {"preparation_batch_size": 3},
            "preparation_batch_size must not exceed worker count",
        ),
    ],
)
def test_scenario_config_validation_rejects_inconsistent_geometry(
    section: str,
    overrides: dict[str, object],
    message: str,
) -> None:
    config = _valid_scenario_config()
    config = replace(
        config,
        **{section: replace(getattr(config, section), **overrides)},
    )

    with pytest.raises(ValueError, match=message):
        validate_scenario_config(config)


def test_scenario_config_validation_rejects_insufficient_g1_blocks() -> None:
    config = _valid_scenario_config()
    config = replace(
        config,
        cache=replace(
            config.cache,
            num_gpu_blocks_override=minimum_scenario_gpu_blocks(config) - 1,
        ),
    )

    with pytest.raises(
        ValueError,
        match="num_gpu_blocks_override must be at least 19",
    ):
        validate_scenario_config(config)


def test_scenario_config_validation_rejects_model_length_above_g1_capacity() -> None:
    config = _valid_scenario_config()
    configured_token_capacity = (
        config.cache.num_gpu_blocks_override - 1
    ) * config.model.block_size
    config = replace(
        config,
        model=replace(
            config.model,
            max_model_len=configured_token_capacity + 1,
        ),
    )

    with pytest.raises(
        ValueError,
        match="max_model_len must not exceed configured G1 token capacity",
    ):
        validate_scenario_config(config)


def test_assignment_schedule_uses_fixed_source_target_and_block_counts() -> None:
    config = _valid_scenario_config()
    config = replace(
        config,
        workload=replace(
            config.workload,
            assignment_enabled=True,
            assignment_group_id="g",
            assignment_source_worker_id=0,
            assignment_target_worker_id=1,
            assignment_local_tier="g1",
            assignment_local_blocks=4,
            assignment_remote_blocks=8,
            cacheable_prompt_blocks=16,
            remote_g2_ratio=0.0,
        ),
    )

    requests = build_scenario_requests(config, range(50000))

    measured = [item for item in requests if item.schedule.phase == "measured"]
    assert measured
    assert {item.schedule.source_worker_id for item in measured} == {0}
    assert {item.schedule.target_worker_id for item in measured} == {1}
    assert {item.schedule.local_tier for item in measured} == {"g1"}
    assert {item.schedule.local_block_count for item in measured} == {4}
    assert {item.schedule.remote_block_count for item in measured} == {8}
    assert {item.schedule.remote_block_start for item in measured} == {4}
    assert {item.schedule.assignment_group_id for item in measured} == {"g"}
    assert {item.schedule.assignment_enabled for item in measured} == {True}


def test_assignment_schedule_rejects_profile_larger_than_cacheable_blocks() -> None:
    config = _valid_scenario_config()
    config = replace(
        config,
        workload=replace(
            config.workload,
            assignment_enabled=True,
            assignment_source_worker_id=0,
            assignment_target_worker_id=1,
            assignment_local_tier="local_g2",
            assignment_local_blocks=12,
            assignment_remote_blocks=8,
            cacheable_prompt_blocks=16,
        ),
    )

    with pytest.raises(ValueError, match="assignment local and remote blocks"):
        validate_scenario_config(config)


def test_scenario_requests_are_unique_and_split_into_phases() -> None:
    config = _valid_scenario_config()
    config = replace(
        config,
        workload=replace(
            config.workload,
            num_requests=100,
            warmup_requests=10,
            concurrency=2,
            remote_g2_ratio=0.5,
            shared_prefix_ratio=0.0,
            osl=8,
        ),
    )

    requests = build_scenario_requests(config, range(1000, 2000))

    assert len(requests) == 110
    assert all(isinstance(request, ScenarioRequest) for request in requests)
    assert [request.schedule.phase for request in requests[:10]] == ["warmup"] * 10
    assert [request.schedule.phase for request in requests[10:]] == ["measured"] * 100
    assert all(len(request.request.prompt_token_ids) == 272 for request in requests)
    assert all(len(request.request.logical_hash_ids) == 17 for request in requests)
    assert (
        len(
            {
                request.prompt_token_ids[-config.model.block_size :]
                for request in requests
            }
        )
        == 1
    )
    cacheable_hashes = [
        block_hash
        for request in requests
        for block_hash in request.request.logical_hash_ids[:16]
    ]
    assert len(set(cacheable_hashes)) == 110 * 16


def test_scenario_request_delegates_normalized_request_fields() -> None:
    config = _valid_scenario_config()
    config = replace(
        config,
        workload=replace(
            config.workload,
            num_requests=1,
            warmup_requests=0,
            osl=8,
        ),
    )

    scenario_request = build_scenario_requests(
        config,
        range(1000, 2000),
    )[0]

    assert scenario_request.request_id == scenario_request.request.request_id
    assert scenario_request.prompt_token_ids == (
        scenario_request.request.prompt_token_ids
    )
    assert scenario_request.to_dict() == scenario_request.request.to_dict()
