# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import os
import signal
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
    wait_for_host_pinned,
    wait_for_log,
    wait_for_probe,
    wait_for_worker_ids,
)


@pytest.mark.timeout(600)
def test_kvcr_restart_preserves_transfer(
    harness_config: HarnessConfig,
    router: RouterCtx,
    start_worker_a: Callable[[], WorkerHandle],
    start_worker_b: Callable[[], WorkerHandle],
) -> None:
    """Verify B can still transfer KV from A after A's KVCR process restarts.

    Skipped unless --kvcr-service-socket is provided (KVCR service
    mode where KVCR runs as a process separate from the vLLM worker) or if
    KVCR is found to be in-process (kvcr_pid == vLLM worker pid).

    Steps:
    1. Fill A and wait for host-only KV offload.
    2. Kill A's KVCR sub-process (not the vLLM worker) to trigger recovery.
    3. Wait for KVCR-Guard promotion log in A's output.
    4. Wait for A's KV inventory to reappear in the router (recovery succeeded).
    5. Start B, trigger transfer, assert delivery + checksums + output match.
    """
    if not harness_config.kvcr_service_socket:
        pytest.skip("requires --kvcr-service-socket")

    worker_a = start_worker_a()
    ids_after_a = wait_for_worker_ids(router, 1, (worker_a,))
    source_id = next(iter(ids_after_a))

    fill_token_lists, local_outputs = fill_worker(harness_config, router, source_id)
    token_ids, _ = wait_for_host_only_candidate(router, fill_token_lists, source_id)
    local_output_ids = local_outputs[tuple(token_ids)]

    init_records = parse_probe_records(worker_a.log_text())
    init_record = next(
        (r for r in init_records if r.get("operation") == "init" and r.get("kvcr_pid")),
        None,
    )
    assert init_record is not None, (
        "No init probe with kvcr_pid found in Worker A log. "
        "Ensure the kvcr branch emits kvcr_pid in the ObservableKVCR init event."
    )
    kvcr_pid: int = init_record["kvcr_pid"]

    if kvcr_pid == worker_a.process.pid:
        pytest.skip(
            "KVCR is in-process with the vLLM worker (kvcr_pid == vLLM pid). "
            "Hot-restart requires KVCR to run as a separate process via the "
            "KVCR service daemon. Pass --kvcr-service-socket to enable."
        )

    try:
        os.kill(kvcr_pid, signal.SIGKILL)
    except ProcessLookupError:
        pytest.fail(f"KVCR process {kvcr_pid} not found — may have already exited.")

    # "promoti" is a prefix of both "promoting" and "promoted".
    wait_for_log(worker_a, ("KVCR-Guard", "promoti"), timeout=60)

    # Wait for A's KV inventory to reappear in the router after recovery.
    # This confirms the recovered KVCR has re-registered its block inventory.
    wait_for_host_pinned(router, token_ids, source_id, timeout=90)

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
    assert set(source_checksums) == delivered_keys, (
        "Source checksums not captured after KVCR restart — "
        "recovery may have lost block data"
    )
    assert source_checksums == destination_checksums, (
        "Checksum mismatch after KVCR restart: recovered blocks have wrong data"
    )

    remote_output_ids = [
        token_id
        for chunk in generation.chunks
        for token_id in chunk.get("token_ids", ())
    ]
    assert remote_output_ids == local_output_ids, (
        "Output diverged after KVCR restart: recovered KV blocks are corrupt"
    )
