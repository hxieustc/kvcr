# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import dataclasses
import os
import socket
import subprocess
import time
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest
from helpers import (
    FILL_PROMPTS,
    HarnessConfig,
    InteractionTrace,
    RouterCtx,
    WorkerHandle,
    decode_tokens,
    fill_worker,
    is_host_only_overlap,
    overlap_scores,
    parse_probe_records,
    print_generation_comparison,
    start_generation,
    start_worker,
    wait_for_host_only_candidate,
    wait_for_probe,
    wait_for_worker_ids,
    worker_ids,
    worker_overlap,
)
from vllm.v1.kv_offload.base import OffloadKey, get_offload_block_hash


@pytest.fixture
def kvcr_service_socket(
    harness_config: HarnessConfig,
    tmp_path: Path,
) -> Iterator[Path]:
    if harness_config.partial_submit_load > 0:
        pytest.skip("partial-submit-load > 0: use test_partial_kvcr_delivery instead")
    socket_path = tmp_path / "memory.sock"
    pool_dir = tmp_path / "pools"
    pool_dir.mkdir()
    log_path = tmp_path / "kvcr-service.log"
    with log_path.open("w") as log_file:
        process = subprocess.Popen(
            [
                # The service needs os.pidfd_open, which some Python builds lack.
                os.environ.get("KVCR_E2E_SERVICE_PYTHON", str(harness_config.python)),
                "-m",
                "kvcr.service.server",
                "--socket-path",
                str(socket_path),
                "--pool-dir",
                str(pool_dir),
                "--guard-count",
                "1",
                "--compatibility-digest",
                harness_config.model,
                # G2 must hold every fill block at once, so give the pool the
                # same budget as the pinned tier it mirrors.
                "--pool-sizes-gb",
                str(harness_config.kvcr_cpu_bytes / (1 << 30)),
            ],
            stdout=log_file,
            stderr=subprocess.STDOUT,
        )
        try:
            # Connect rather than claim: a claim freezes the pool geometry
            # before the worker gets to ask for the geometry it needs.
            deadline = time.monotonic() + 10
            while True:
                if process.poll() is not None:
                    log_file.flush()
                    raise RuntimeError(
                        "KVCR service daemon exited during startup:\n"
                        + log_path.read_text(errors="replace")
                    )
                try:
                    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as probe:
                        probe.settimeout(1.0)
                        probe.connect(str(socket_path))
                    break
                except OSError as error:
                    if time.monotonic() >= deadline:
                        raise TimeoutError(
                            f"KVCR service daemon did not start: {socket_path}"
                        ) from error
                    time.sleep(0.05)
            yield socket_path
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=10)


@pytest.fixture
def start_kvcr_service_worker_a(
    router: RouterCtx,
    harness_config: HarnessConfig,
    kvcr_service_socket: Path,
    tmp_path: Path,
) -> Iterator[Callable[[], WorkerHandle]]:
    worker: WorkerHandle | None = None

    def start() -> WorkerHandle:
        nonlocal worker
        assert worker is None, "Worker A can only be started once"
        config = dataclasses.replace(
            harness_config,
            kvcr_service_socket=str(kvcr_service_socket),
        )
        worker = start_worker(config, 0, "A", tmp_path / "a.log")
        return worker

    yield start
    if worker is not None:
        worker.close()


@pytest.mark.timeout(600)
def test_router_plan_drives_worker_b_kvcr_calls(
    harness_config: HarnessConfig,
    router: RouterCtx,
    start_kvcr_service_worker_a: Callable[[], WorkerHandle],
    start_worker_b: Callable[[], WorkerHandle],
) -> None:
    trace = InteractionTrace()
    initial_ids = worker_ids(router)
    trace.emit("Router ready", registered_workers=len(initial_ids))
    assert initial_ids == set()

    trace.emit(
        "Starting Worker A",
        worker="A",
        gpu=harness_config.gpu_indices[0],
        control_endpoint=(f"tcp://127.0.0.1:{harness_config.control_ports[0]}"),
    )
    worker_a = start_kvcr_service_worker_a()
    ids_after_a = wait_for_worker_ids(router, 1, (worker_a,))
    assert len(ids_after_a) == 1
    source_id = next(iter(ids_after_a))
    trace.emit("Router discovered Worker A", worker_id=source_id)

    trace.emit("Filling Worker A", prompts=len(FILL_PROMPTS))
    fill_token_lists, local_outputs = fill_worker(
        harness_config,
        router,
        source_id,
    )
    token_ids, source_overlap = wait_for_host_only_candidate(
        router,
        fill_token_lists,
        source_id,
    )
    local_output_ids = local_outputs[tuple(token_ids)]
    assert len(local_output_ids) == harness_config.max_output_tokens
    assert is_host_only_overlap(source_overlap)
    trace.emit(
        "Router observed Worker A host-only prefix",
        device_blocks=source_overlap["device_blocks"],
        host_pinned_extension_blocks=(source_overlap["host_pinned_extension_blocks"]),
        source_worker_id=source_id,
        tokens=len(token_ids),
    )

    trace.emit(
        "Starting Worker B",
        worker="B",
        gpu=harness_config.gpu_indices[1],
        control_endpoint=(f"tcp://127.0.0.1:{harness_config.control_ports[1]}"),
    )
    worker_b = start_worker_b()
    all_ids = wait_for_worker_ids(router, 2, (worker_a, worker_b))
    target_ids = all_ids - {source_id}
    assert len(target_ids) == 1
    target_id = next(iter(target_ids))
    trace.emit("Router discovered Worker B", worker_id=target_id)

    scores = overlap_scores(router, token_ids)
    source_overlap = worker_overlap(scores, source_id)
    target_overlap = worker_overlap(scores, target_id)
    assert is_host_only_overlap(source_overlap), scores
    assert target_overlap["device_blocks"] == 0, scores
    trace.emit(
        "Router confirmed transfer topology",
        source_device_blocks=source_overlap["device_blocks"],
        source_host_pinned_extension_blocks=(
            source_overlap["host_pinned_extension_blocks"]
        ),
        target_device_blocks=target_overlap["device_blocks"],
    )

    trace.emit(
        "Router sending cached-prefix request to Worker B",
        source_worker_id=source_id,
        target_worker_id=target_id,
        tokens=len(token_ids),
    )
    transfer_started_at = time.monotonic()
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
            predicate=lambda record: (
                record.get("plan") is not None
                or record.get("no_plan_reason") is not None
            ),
            timeout=90,
        )
        decision = [
            record
            for record in decision_records
            if record.get("operation") == "router_decision"
        ][-1]
        plan = decision.get("plan")
        assert plan is not None, {
            "decision": decision,
            "overlap_scores": scores,
        }
        block_hashes = plan.get("block_hashes")
        assert isinstance(block_hashes, list) and block_hashes
        planned_blocks = len(block_hashes)
        expected_target_cached_prefix_blocks = target_overlap[
            "device_blocks"
        ] + target_overlap.get("host_pinned_extension_blocks", 0)
        assert (
            plan.get("target_cached_prefix_blocks", plan.get("start_block_index", 0))
            == expected_target_cached_prefix_blocks
        )
        trace.emit(
            "Router supplied KVCR plan",
            source_control_endpoint=plan["source_control_endpoint"],
            blocks=planned_blocks,
            target_cached_prefix_blocks=plan.get(
                "target_cached_prefix_blocks", plan.get("start_block_index", 0)
            ),
        )
        assert plan["source_control_endpoint"] == (
            f"tcp://127.0.0.1:{harness_config.control_ports[0]}"
        )
        trace.emit(
            "Worker B received router hint",
            blocks=planned_blocks,
        )
        deliver_records = wait_for_probe(worker_b, "deliver", timeout=90)
        trace.emit(
            "Worker B queried KVCR with router hint",
        )
        deliveries = [
            record
            for record in deliver_records
            if record.get("operation") == "deliver"
            and record.get("worker") == "B"
            and len(record.get("blocks", ())) == planned_blocks
        ]
        assert deliveries
        delivery = deliveries[0]
        transfer_bytes = sum(block["size"] for block in delivery["blocks"])
        trace.emit(
            "Worker B called KVCR deliver",
            blocks=len(delivery["blocks"]),
        )
        completion_records = wait_for_probe(
            worker_b,
            "poll_completed",
            predicate=lambda record: any(
                result.get("op_handle") == delivery["op_handle"]
                and result.get("entries")
                and all(result["entries"].values())
                for result in record.get("results", ())
            ),
            timeout=90,
        )
        completion = next(
            result
            for record in completion_records
            for result in record.get("results", ())
            if result.get("op_handle") == delivery["op_handle"]
            and result.get("entries")
            and all(result["entries"].values())
        )
        trace.emit(
            "Worker B fetched remote KV",
            blocks=len(delivery["blocks"]),
            bytes=transfer_bytes,
            elapsed_ms=int((time.monotonic() - transfer_started_at) * 1000),
            op_handle=delivery["op_handle"],
            source_worker_id=source_id,
            target_worker_id=target_id,
        )
        generation.future.result(timeout=90)
    finally:
        if not generation.future.done():
            generation.cancel()

    all_records = parse_probe_records(worker_b.log_path.read_text())
    all_submit_hints = [
        record
        for record in all_records
        if record.get("operation") == "submit_hint"
        and record.get("worker") == "B"
        and record.get("keys")
    ]
    assert not all_submit_hints

    setup_submit_hints = [
        record
        for record in all_records
        if record.get("operation") == "submit_hint"
        and record.get("worker") == "B"
        and not record.get("keys")
    ]
    assert len(setup_submit_hints) == 1
    request_ids = {
        record.get("request_id") for record in [*setup_submit_hints, delivery]
    }
    assert len(request_ids) == 1
    assert None not in request_ids

    setup_submit_hint = setup_submit_hints[0]
    assert setup_submit_hint["src"] == (
        f"tcp://127.0.0.1:{harness_config.control_ports[0]}"
    )
    assert setup_submit_hint["mode"] == "copy"
    assert set(setup_submit_hint["hints"]["block_hashes"]) == set(plan["block_hashes"])

    delivered_keys = {block["key"] for block in delivery["blocks"]}
    delivered_hashes = {
        int.from_bytes(get_offload_block_hash(OffloadKey(bytes.fromhex(key))), "big")
        & ((1 << 64) - 1)
        for key in delivered_keys
    }
    assert delivered_hashes == set(plan["block_hashes"])
    assert set(completion["entries"]) == delivered_keys

    source_records = [
        record
        for record in parse_probe_records(worker_a.log_text())
        if record.get("operation") == "source_checksum"
        and record.get("key") in delivered_keys
    ]
    source_records = [
        record for record in source_records if record.get("region") == "kvcr_g2"
    ]
    source_checksums = {
        record["key"]: (record["size"], record["sha256"]) for record in source_records
    }
    destination_checksums = {
        record["key"]: (record["size"], record["sha256"])
        for record in parse_probe_records(worker_b.log_text())
        if record.get("operation") == "destination_checksum"
        and record.get("key") in delivered_keys
    }
    # An undersized pool evicts the oldest blocks -- the ones under test --
    # which are then served from framework pins rather than G2.
    pool_blocks = harness_config.kvcr_cpu_bytes // delivery["blocks"][0]["size"]
    fill_blocks = len(FILL_PROMPTS) * (harness_config.isl_blocks + 1)
    assert pool_blocks >= fill_blocks, (
        f"KVCR G2 pool holds {pool_blocks} blocks; the fill deposits "
        f"{fill_blocks}. Raise --kvcr-cpu-bytes."
    )
    assert set(source_checksums) == delivered_keys
    assert source_checksums == destination_checksums
    trace.emit(
        "Source and destination KV checksums matched",
        blocks=len(source_checksums),
        bytes=sum(size for size, _ in source_checksums.values()),
    )

    bs = harness_config.block_size
    remote_prompt_tokens = planned_blocks * bs
    local_prompt_tokens = len(token_ids) - remote_prompt_tokens
    assert remote_prompt_tokens == harness_config.isl_blocks * bs, (
        f"remote_prompt_tokens={remote_prompt_tokens} != "
        f"isl_blocks * block_size = {harness_config.isl_blocks * bs}"
    )
    assert 0 < local_prompt_tokens < bs

    completed_chunks = [
        chunk for chunk in generation.chunks if chunk.get("finish_reason")
    ]
    assert completed_chunks
    final_chunk = completed_chunks[-1]
    assert final_chunk["finish_reason"] == "length"
    usage = final_chunk["completion_usage"]
    assert usage["prompt_tokens"] == len(token_ids)
    assert usage["completion_tokens"] == harness_config.max_output_tokens
    remote_output_ids = [
        token_id
        for chunk in generation.chunks
        for token_id in chunk.get("token_ids", ())
    ]
    assert remote_output_ids == local_output_ids
    print_generation_comparison(
        prompt=decode_tokens(harness_config, token_ids),
        worker_a_output=decode_tokens(harness_config, local_output_ids),
        worker_b_output=decode_tokens(harness_config, remote_output_ids),
    )
    trace.emit(
        "Worker B computed local suffix and completed generation",
        local_prompt_tokens=local_prompt_tokens,
        output_tokens=usage["completion_tokens"],
        remote_prompt_tokens=remote_prompt_tokens,
    )
    trace.emit(
        "Remote-reuse output matched Worker A baseline",
        output_tokens=len(remote_output_ids),
    )

    init_record = next(
        record
        for record in parse_probe_records(worker_b.log_text())
        if record.get("operation") == "init"
    )
    for block in delivery["blocks"]:
        assert block["end_point_name"] == init_record["endpoint_name"]
        assert block["mem_type"] in {"DRAM", "FILE"}
        assert block["addr"] > 0
        assert block["size"] > 0
        assert block["device_Id"] == 0


@pytest.mark.timeout(600)
def test_partial_kvcr_delivery(
    harness_config: HarnessConfig,
    router: RouterCtx,
    start_worker_a: Callable[[], WorkerHandle],
    start_worker_b: Callable[[], WorkerHandle],
) -> None:
    """Verify correctness when the KVCR source delivers only a prefix of blocks.

    Worker A is configured to deliver PARTIAL_SOURCE_BLOCKS out of planned_blocks.
    Worker B must still complete generation correctly (recomputing the rest),
    and the partial source/destination checksums must match.
    """
    if not harness_config.partial_submit_load:
        pytest.skip("requires --partial-submit-load PCT (PCT > 0)")
    trace = InteractionTrace()
    initial_ids = worker_ids(router)
    trace.emit("Router ready", registered_workers=len(initial_ids))
    assert initial_ids == set()

    worker_a = start_worker_a()
    ids_after_a = wait_for_worker_ids(router, 1, (worker_a,))
    assert len(ids_after_a) == 1
    source_id = next(iter(ids_after_a))

    fill_token_lists, local_outputs = fill_worker(harness_config, router, source_id)
    token_ids, source_overlap = wait_for_host_only_candidate(
        router, fill_token_lists, source_id
    )
    local_output_ids = local_outputs[tuple(token_ids)]
    assert len(local_output_ids) == harness_config.max_output_tokens
    assert is_host_only_overlap(source_overlap)
    trace.emit(
        "Worker A filled with host-only prefix",
        device_blocks=source_overlap["device_blocks"],
        host_pinned_extension_blocks=source_overlap["host_pinned_extension_blocks"],
    )

    worker_b = start_worker_b()
    all_ids = wait_for_worker_ids(router, 2, (worker_a, worker_b))
    target_ids = all_ids - {source_id}
    assert len(target_ids) == 1
    target_id = next(iter(target_ids))

    scores = overlap_scores(router, token_ids)
    source_overlap = worker_overlap(scores, source_id)
    target_overlap = worker_overlap(scores, target_id)
    assert is_host_only_overlap(source_overlap), scores
    assert target_overlap["device_blocks"] == 0, scores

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
            predicate=lambda record: (
                record.get("plan") is not None
                or record.get("no_plan_reason") is not None
            ),
            timeout=90,
        )
        decision = [
            record
            for record in decision_records
            if record.get("operation") == "router_decision"
        ][-1]
        plan = decision.get("plan")
        assert plan is not None, {"decision": decision, "overlap_scores": scores}
        block_hashes = plan.get("block_hashes")
        assert isinstance(block_hashes, list) and block_hashes
        planned_blocks = len(block_hashes)
        pct = harness_config.partial_submit_load
        expected_delivered = int(planned_blocks * (1 - pct / 100))
        assert expected_delivered < planned_blocks, (
            f"partial-submit-load={pct}% yields expected_delivered="
            f"{expected_delivered} == planned_blocks={planned_blocks}; "
            "increase the percentage to force a partial delivery"
        )
        trace.emit(
            "Router plan has enough blocks for partial delivery test",
            planned_blocks=planned_blocks,
            partial_load_pct=pct,
            expected_delivered=expected_delivered,
        )

        deliver_records = wait_for_probe(worker_b, "deliver", timeout=90)
        deliveries = [
            record
            for record in deliver_records
            if record.get("operation") == "deliver"
            and record.get("worker") == "B"
            and len(record.get("blocks", ())) == planned_blocks
        ]
        assert deliveries
        delivery = deliveries[0]

        # Partial delivery: do NOT require all entries to be True.
        completion_records = wait_for_probe(
            worker_b,
            "poll_completed",
            predicate=lambda record: any(
                result.get("op_handle") == delivery["op_handle"]
                and result.get("entries")
                for result in record.get("results", ())
            ),
            timeout=90,
        )
        completion = next(
            result
            for record in completion_records
            for result in record.get("results", ())
            if result.get("op_handle") == delivery["op_handle"]
            and result.get("entries")
        )

        partial_keys = {k for k, v in completion["entries"].items() if v}
        failed_keys = {k for k, v in completion["entries"].items() if not v}
        assert len(partial_keys) == expected_delivered, (
            f"expected {expected_delivered} delivered block(s) "
            f"(partial_submit_load={pct}%, planned_blocks={planned_blocks}), "
            f"got {len(partial_keys)}: {completion['entries']}"
        )
        assert failed_keys, "expected at least one failed block in partial delivery"
        trace.emit(
            "Worker B received partial KVCR delivery",
            delivered_blocks=len(partial_keys),
            failed_blocks=len(failed_keys),
            partial_load_pct=pct,
        )

        generation.future.result(timeout=90)
    finally:
        if not generation.future.done():
            generation.cancel()

    source_checksums = {
        record["key"]: (record["size"], record["sha256"])
        for record in parse_probe_records(worker_a.log_text())
        if record.get("operation") == "source_checksum"
        and record.get("key") in partial_keys
    }
    destination_checksums = {
        record["key"]: (record["size"], record["sha256"])
        for record in parse_probe_records(worker_b.log_text())
        if record.get("operation") == "destination_checksum"
        and record.get("key") in partial_keys
    }
    assert set(source_checksums) == partial_keys
    assert source_checksums == destination_checksums
    trace.emit(
        "Partial source/destination checksums matched",
        blocks=len(source_checksums),
    )

    remote_output_ids = [
        token_id
        for chunk in generation.chunks
        for token_id in chunk.get("token_ids", ())
    ]
    assert remote_output_ids == local_output_ids
    print_generation_comparison(
        prompt=decode_tokens(harness_config, token_ids),
        worker_a_output=decode_tokens(harness_config, local_output_ids),
        worker_b_output=decode_tokens(harness_config, remote_output_ids),
    )
    trace.emit(
        "Worker B output matched baseline despite partial KV delivery",
        output_tokens=len(remote_output_ids),
        partial_blocks=len(partial_keys),
        recomputed_blocks=len(failed_keys),
    )
