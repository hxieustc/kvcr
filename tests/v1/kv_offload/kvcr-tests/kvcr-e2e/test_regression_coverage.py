# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

from collections.abc import Callable

import pytest
from helpers import (
    HarnessConfig,
    RouterCtx,
    WorkerHandle,
    fill_worker,
    parse_probe_records,
    start_generation,
    wait_for_host_only_candidate,
    wait_for_probe,
    wait_for_worker_ids,
)


@pytest.mark.timeout(600)
def test_kv_reuse_coverage_does_not_regress(
    harness_config: HarnessConfig,
    router: RouterCtx,
    start_worker_a: Callable[[], WorkerHandle],
    start_worker_b: Callable[[], WorkerHandle],
) -> None:
    """Assert the full coverage chain: offloaded == planned == delivered blocks.

    Catches policy or inventory bugs that silently reduce KV reuse without
    failing the basic correctness check. The chain is:
      host_pinned_extension_blocks (router overlap)
      → planned_blocks (router hint)
      → len(deliver["blocks"]) (NIXL call)
      → len(completion["entries"]) (poll result)
    A regression at any stage breaks the chain.
    """
    worker_a = start_worker_a()
    ids_after_a = wait_for_worker_ids(router, 1, (worker_a,))
    source_id = next(iter(ids_after_a))

    fill_token_lists, local_outputs = fill_worker(harness_config, router, source_id)
    token_ids, source_overlap = wait_for_host_only_candidate(
        router, fill_token_lists, source_id
    )
    local_output_ids = local_outputs[tuple(token_ids)]
    expected_offloaded_blocks = source_overlap["host_pinned_extension_blocks"]
    assert expected_offloaded_blocks > 0, "Worker A did not offload any blocks"

    worker_b = start_worker_b()
    all_ids = wait_for_worker_ids(router, 2, (worker_a, worker_b))
    target_id = next(iter(all_ids - {source_id}))

    generation = start_generation(
        harness_config,
        router,
        token_ids,
        target_id,
        max_tokens=harness_config.max_output_tokens,
    )
    try:
        decision_records = wait_for_probe(
            worker_b,
            "router_decision",
            predicate=lambda r: r.get("plan") is not None,
            timeout=90,
        )
        plan = next(
            r["plan"]
            for r in reversed(decision_records)
            if r.get("operation") == "router_decision" and r.get("plan")
        )
        planned_blocks = len(plan["block_hashes"])
        assert planned_blocks >= expected_offloaded_blocks, (
            f"Router plan covers {planned_blocks} blocks but A offloaded "
            f"{expected_offloaded_blocks}: KVCR inventory shrank between "
            "offload and plan"
        )

        deliver_records = wait_for_probe(
            worker_b,
            "deliver",
            predicate=lambda r: (
                r.get("worker") == "B" and len(r.get("blocks", ())) == planned_blocks
            ),
            timeout=90,
        )
        delivery = next(
            r
            for r in deliver_records
            if r.get("operation") == "deliver"
            and r.get("worker") == "B"
            and len(r.get("blocks", ())) == planned_blocks
        )

        completion_records = wait_for_probe(
            worker_b,
            "poll_completed",
            predicate=lambda r: any(
                result.get("op_handle") == delivery["op_handle"]
                and all(result.get("entries", {}).values())
                for result in r.get("results", ())
            ),
            timeout=90,
        )
        completion = next(
            result
            for r in completion_records
            for result in r.get("results", ())
            if result.get("op_handle") == delivery["op_handle"]
            and all(result.get("entries", {}).values())
        )
        delivered_keys = set(completion["entries"])
        assert len(delivered_keys) == planned_blocks, (
            f"NIXL delivered {len(delivered_keys)} blocks but planned "
            f"{planned_blocks}: blocks were silently dropped"
        )

        bs = harness_config.block_size
        remote_prompt_tokens = planned_blocks * bs
        assert remote_prompt_tokens == expected_offloaded_blocks * bs, (
            f"B used {remote_prompt_tokens} remote tokens but A offloaded "
            f"{expected_offloaded_blocks * bs}: coverage shrank"
        )

        # Checksums must match for all delivered blocks.
        delivered_key_set = {block["key"] for block in delivery["blocks"]}
        source_checksums = {
            r["key"]: (r["size"], r["sha256"])
            for r in parse_probe_records(worker_a.log_text())
            if r.get("operation") == "source_checksum"
            and r.get("key") in delivered_key_set
        }
        destination_checksums = {
            r["key"]: (r["size"], r["sha256"])
            for r in parse_probe_records(worker_b.log_text())
            if r.get("operation") == "destination_checksum"
            and r.get("key") in delivered_key_set
        }
        assert set(source_checksums) == delivered_key_set
        assert source_checksums == destination_checksums

        generation.future.result(timeout=90)

        remote_output_ids = [
            token_id
            for chunk in generation.chunks
            for token_id in chunk.get("token_ids", ())
        ]
        assert remote_output_ids == local_output_ids, (
            "B's decoded output does not match A's local baseline after "
            "full KV reuse — coverage regression or non-determinism"
        )
    finally:
        if not generation.future.done():
            generation.cancel()
