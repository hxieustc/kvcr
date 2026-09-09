# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

from collections.abc import Sequence

from benchmarks.kvccbench.kvccbench.metrics import RequestMetrics, TransferMetrics
from benchmarks.kvccbench.kvccbench.reporting.formatting import (
    display_blocks,
    display_bytes,
    display_checksum,
    display_mib_per_second,
    display_milliseconds,
    display_number,
    display_text,
    display_worker_id,
)
from benchmarks.kvccbench.kvccbench.reporting.tables import render_table


def render_details(
    requests: Sequence[RequestMetrics],
    transfers: Sequence[TransferMetrics],
) -> str:
    sections = []
    if requests:
        sections.append(_render_requests(requests))
    if transfers:
        sections.append(_render_transfers(transfers))
    return "\n\n".join(sections)


def _render_requests(requests: Sequence[RequestMetrics]) -> str:
    headers = (
        "Request ID",
        "Source",
        "Target",
        "Status",
        "Prompt",
        "Output",
        "TTFT ms",
        "TPOT ms",
        "G1",
        "Local G2",
        "Remote G2",
        "Bytes",
    )
    rows = [
        (
            display_text(request.request_id),
            display_worker_id(request.source_worker_id),
            display_worker_id(request.target_worker_id),
            display_text(request.status),
            display_number(request.prompt_tokens, digits=0),
            display_number(request.output_tokens, digits=0),
            display_milliseconds(request.worker_ttft_ns),
            display_milliseconds(request.tpot_ns),
            display_number(request.g1_hit_blocks, digits=0),
            display_number(request.local_g2_hit_blocks, digits=0),
            display_number(request.remote_blocks_completed, digits=0),
            display_bytes(request.transfer_bytes),
        )
        for request in requests
    ]
    return render_table(
        "Requests",
        headers,
        rows,
        right_aligned=(1, 2, 4, 5, 6, 7, 8, 9, 10, 11),
    )


def _render_transfers(transfers: Sequence[TransferMetrics]) -> str:
    headers = (
        "Plan ID",
        "Request ID",
        "Source",
        "Target",
        "Status",
        "Blocks",
        "Latency ms",
        "Bandwidth MiB/s",
        "Checksum",
    )
    rows = [
        (
            display_text(transfer.plan_id),
            display_text(transfer.request_id),
            display_worker_id(transfer.source_worker_id),
            display_worker_id(transfer.target_worker_id),
            display_text(transfer.status),
            display_blocks(transfer),
            display_milliseconds(transfer.completion_latency_ns),
            display_mib_per_second(transfer.bandwidth_bytes_per_second),
            display_checksum(transfer.checksum_matches),
        )
        for transfer in transfers
    ]
    return render_table(
        "Transfers",
        headers,
        rows,
        right_aligned=(2, 3, 5, 6, 7),
    )
