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
def test_g3_tier_delivery_checksums_match(
    harness_config: HarnessConfig,
    router: RouterCtx,
    start_worker_a: Callable[[], WorkerHandle],
    start_worker_b: Callable[[], WorkerHandle],
) -> None:
    """Verify G3 file-backed blocks are delivered to B with correct checksums.

    Skipped unless --g3-paths is provided. Asserts that at least one delivered
    block has mem_type == "FILE" (G3 was actually used, not just configured)
    and that source and destination SHA-256 checksums match for all delivered
    keys. A page-alignment or direct-I/O bug produces wrong data without a
    crash — the checksum comparison is the only guard.
    """
    if not harness_config.g3_paths:
        pytest.skip("requires --g3-paths")

    worker_a = start_worker_a()
    ids_after_a = wait_for_worker_ids(router, 1, (worker_a,))
    source_id = next(iter(ids_after_a))

    fill_token_lists, local_outputs = fill_worker(harness_config, router, source_id)
    token_ids, _ = wait_for_host_only_candidate(router, fill_token_lists, source_id)
    local_output_ids = local_outputs[tuple(token_ids)]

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
        deliver_records = wait_for_probe(
            worker_b,
            "deliver",
            predicate=lambda r: r.get("worker") == "B" and r.get("blocks"),
            timeout=90,
        )
        delivery = next(
            r
            for r in deliver_records
            if r.get("operation") == "deliver"
            and r.get("worker") == "B"
            and r.get("blocks")
        )
        wait_for_probe(
            worker_b,
            "poll_completed",
            predicate=lambda r: any(
                result.get("op_handle") == delivery["op_handle"]
                and result.get("entries")
                and all(result["entries"].values())
                for result in r.get("results", ())
            ),
            timeout=90,
        )
        generation.future.result(timeout=90)
    finally:
        if not generation.future.done():
            generation.cancel()

    g3_blocks = [b for b in delivery["blocks"] if b.get("mem_type") == "FILE"]
    assert g3_blocks, (
        "No G3 (FILE) blocks in delivery — G3 tier was not used. "
        f"mem_types seen: {[b.get('mem_type') for b in delivery['blocks']]}. "
        "Check that --g3-paths are writable and the kvcr g3 branch is active."
    )

    delivered_keys = {block["key"] for block in delivery["blocks"]}
    source_checksums = {
        r["key"]: (r["size"], r["sha256"])
        for r in parse_probe_records(worker_a.log_text())
        if r.get("operation") == "source_checksum" and r.get("key") in delivered_keys
    }
    destination_checksums = {
        r["key"]: (r["size"], r["sha256"])
        for r in parse_probe_records(worker_b.log_text())
        if r.get("operation") == "destination_checksum"
        and r.get("key") in delivered_keys
    }
    assert set(source_checksums) == delivered_keys
    assert source_checksums == destination_checksums, (
        "G3 block checksums differ: possible page-alignment or direct-I/O bug"
    )

    remote_output_ids = [
        token_id
        for chunk in generation.chunks
        for token_id in chunk.get("token_ids", ())
    ]
    assert remote_output_ids == local_output_ids
