# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import ast
from pathlib import Path

import msgspec
import pytest
from vllm.distributed.kv_events import (
    AllBlocksCleared,
    BlockRemoved,
    BlockStored,
    KVEventBatch,
)

from benchmarks.kvccbench.kvccbench.routers.mockrouter.events import (
    KVResidencyState,
    decode_event_frames,
)


def test_mockrouter_events_module_owns_kv_residency_helpers() -> None:
    from benchmarks.kvccbench.kvccbench.routers.mockrouter import events

    assert events.BlockMetadata.__module__.endswith(".routers.mockrouter.events")
    assert events.KVResidencyState.__module__.endswith(".routers.mockrouter.events")
    assert events.KVEventSubscriber.__module__.endswith(".routers.mockrouter.events")
    assert events.decode_event_frames.__module__.endswith(".routers.mockrouter.events")


def test_mockrouter_runtime_imports_native_events_module() -> None:
    runtime_path = (
        Path(__file__).parents[3]
        / "benchmarks/kvccbench/kvccbench/routers/mockrouter/runtime.py"
    )
    tree = ast.parse(runtime_path.read_text())
    imported_modules = {
        node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)
    }

    assert "benchmarks.kvccbench.kvccbench.routers.mockrouter.events" in (
        imported_modules
    )
    assert "benchmarks.kvccbench.kvccbench.routerless_events" not in imported_modules


def test_mockrouter_events_tests_use_native_top_level_imports() -> None:
    tree = ast.parse(Path(__file__).read_text())
    legacy_imports: list[str] = []
    native_imports: list[str] = []
    for node in tree.body:
        if not isinstance(node, ast.ImportFrom):
            continue
        if node.module == "benchmarks.kvccbench.kvccbench.routerless_events":
            legacy_imports.append(node.module)
        if node.module == "benchmarks.kvccbench.kvccbench.routers.mockrouter.events":
            native_imports.append(node.module)

    assert legacy_imports == []
    assert native_imports


def _stored(
    hashes: list[int],
    tokens: list[int],
    medium: str,
    *,
    parent: int | None = None,
) -> BlockStored:
    return BlockStored(
        block_hashes=hashes,
        parent_block_hash=parent,
        token_ids=tokens,
        block_size=2,
        lora_id=None,
        medium=medium,
        lora_name=None,
        group_idx=0,
        kv_cache_spec_kind="full_attention",
    )


def test_state_builds_host_only_prompt_chain_from_real_events() -> None:
    state = KVResidencyState()
    state.apply_batch(
        KVEventBatch(
            ts=1.0,
            events=[
                _stored([11, 22], [1, 2, 3, 4], "CPU"),
                _stored([11, 22], [1, 2, 3, 4], "GPU"),
            ],
        )
    )
    state.apply_batch(
        KVEventBatch(
            ts=2.0,
            events=[BlockRemoved([11, 22], "GPU", group_idx=0)],
        )
    )

    assert state.host_only_prompt_hashes([1, 2, 3, 4, 99]) == (11, 22)


def test_state_reference_counts_repeated_cpu_announcements() -> None:
    state = KVResidencyState()
    event = _stored([11], [1, 2], "CPU")
    state.apply_batch(KVEventBatch(ts=1.0, events=[event, event]))
    state.apply_batch(
        KVEventBatch(
            ts=2.0,
            events=[BlockRemoved([11], "CPU", group_idx=0)],
        )
    )

    assert state.is_resident(11, "CPU")
    assert state.host_only_prompt_hashes([1, 2]) == (11,)


def test_prefix_hit_blocks_counts_gpu_then_cpu_contiguous_prefix() -> None:
    state = KVResidencyState()
    state.apply_batch(
        KVEventBatch(
            ts=1.0,
            events=[
                _stored([11], [1, 2], "GPU"),
                _stored([22, 33], [3, 4, 5, 6], "CPU", parent=11),
            ],
        )
    )

    assert state.prefix_hit_blocks((11, 22, 33)) == (1, 2)


def test_prefix_hit_blocks_returns_zero_for_cold_chain() -> None:
    state = KVResidencyState()

    assert state.prefix_hit_blocks((11, 22, 33)) == (0, 0)


def test_prefix_hit_blocks_counts_full_gpu_prefix() -> None:
    state = KVResidencyState()
    state.apply_batch(
        KVEventBatch(
            ts=1.0,
            events=[_stored([11, 22, 33], [1, 2, 3, 4, 5, 6], "GPU")],
        )
    )

    assert state.prefix_hit_blocks((11, 22, 33)) == (3, 0)


def test_state_classifies_complete_host_only_and_cold_chains() -> None:
    state = KVResidencyState()
    state.apply_batch(
        KVEventBatch(
            ts=1.0,
            events=[_stored([11, 22], [1, 2, 3, 4], "CPU")],
        )
    )

    assert state.chain_is_host_only((11, 22))
    assert not state.chain_is_cold((11, 22))
    assert not state.chain_is_host_only((11, 22, 33))

    cold = KVResidencyState()
    assert cold.chain_is_cold((11, 22))
    assert not cold.chain_is_host_only((11, 22))


def test_state_rejects_cold_gapped_and_ambiguous_plans() -> None:
    cold = KVResidencyState()
    with pytest.raises(ValueError, match="no host-only block chain"):
        cold.host_only_prompt_hashes([1, 2])

    gapped = KVResidencyState()
    gapped.apply_batch(
        KVEventBatch(ts=1.0, events=[_stored([22], [3, 4], "CPU", parent=11)])
    )
    with pytest.raises(ValueError, match="no host-only block chain"):
        gapped.host_only_prompt_hashes([1, 2, 3, 4])

    ambiguous = KVResidencyState()
    ambiguous.apply_batch(
        KVEventBatch(
            ts=1.0,
            events=[
                _stored([11], [1, 2], "CPU"),
                _stored([12], [1, 2], "CPU"),
            ],
        )
    )
    with pytest.raises(ValueError, match="ambiguous"):
        ambiguous.host_only_prompt_hashes([1, 2])


def test_state_clear_removes_all_residency() -> None:
    state = KVResidencyState()
    state.apply_batch(KVEventBatch(ts=1.0, events=[_stored([11], [1, 2], "CPU")]))
    state.apply_batch(KVEventBatch(ts=2.0, events=[AllBlocksCleared()]))

    assert not state.is_resident(11, "CPU")


def test_decode_event_frames_validates_wire_contract() -> None:
    batch = KVEventBatch(ts=1.0, events=[_stored([11], [1, 2], "CPU")])
    frames = [b"kv-events", (7).to_bytes(8, "big"), msgspec.msgpack.encode(batch)]

    sequence, decoded = decode_event_frames(frames)

    assert sequence == 7
    assert decoded == batch


@pytest.mark.parametrize(
    ("frames", "message"),
    [
        ([b"kv-events"], "three frames"),
        ([b"wrong", b"12345678", b"x"], "unexpected topic"),
        ([b"kv-events", b"short", b"x"], "sequence"),
        ([b"kv-events", b"12345678", b"bad"], "payload"),
    ],
)
def test_decode_event_frames_fails_closed(frames: list[bytes], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        decode_event_frames(frames)
