# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

import msgspec
import zmq

from vllm.distributed.kv_events import (
    AllBlocksCleared,
    BlockRemoved,
    BlockStored,
    KVEventBatch,
)
from vllm.v1.core.kv_cache_utils import ExternalBlockHash

_DECODER = msgspec.msgpack.Decoder(KVEventBatch)


@dataclass(frozen=True)
class BlockMetadata:
    block_hash: ExternalBlockHash
    parent_block_hash: ExternalBlockHash | None
    token_ids: tuple[int, ...]
    block_size: int
    group_idx: int | None
    kv_cache_spec_kind: str | None


class KVResidencyState:
    def __init__(self) -> None:
        self._residency: dict[str, Counter[ExternalBlockHash]] = {}
        self._metadata: dict[ExternalBlockHash, BlockMetadata] = {}

    def apply_batch(self, batch: KVEventBatch) -> None:
        for event in batch.events:
            if isinstance(event, BlockStored):
                self._store(event)
            elif isinstance(event, BlockRemoved):
                self._remove(event)
            elif isinstance(event, AllBlocksCleared):
                self._residency.clear()
                self._metadata.clear()
            else:
                raise ValueError(f"unsupported KV event: {type(event).__name__}")

    def is_resident(self, block_hash: ExternalBlockHash, medium: str) -> bool:
        return self._residency.get(medium, Counter())[block_hash] > 0

    def prefix_hit_blocks(
        self,
        block_hashes: Sequence[ExternalBlockHash],
    ) -> tuple[int, int]:
        g1 = 0
        while g1 < len(block_hashes) and self.is_resident(block_hashes[g1], "GPU"):
            g1 += 1

        local_g2 = 0
        index = g1
        while index < len(block_hashes) and self.is_resident(
            block_hashes[index], "CPU"
        ):
            local_g2 += 1
            index += 1
        return g1, local_g2

    def chain_is_host_only(
        self,
        block_hashes: Sequence[ExternalBlockHash],
    ) -> bool:
        return bool(block_hashes) and all(
            self.is_resident(block_hash, "CPU")
            and not self.is_resident(block_hash, "GPU")
            for block_hash in block_hashes
        )

    def chain_is_cold(
        self,
        block_hashes: Sequence[ExternalBlockHash],
    ) -> bool:
        return all(
            not self.is_resident(block_hash, medium)
            for block_hash in block_hashes
            for medium in ("GPU", "CPU")
        )

    def host_only_prompt_hashes(
        self,
        prompt_token_ids: Sequence[int],
    ) -> tuple[ExternalBlockHash, ...]:
        block_sizes = {
            metadata.block_size
            for metadata in self._metadata.values()
            if metadata.group_idx in (None, 0)
            and metadata.kv_cache_spec_kind in (None, "full_attention")
        }
        if len(block_sizes) != 1:
            raise ValueError("no host-only block chain for prompt")
        block_size = next(iter(block_sizes))
        full_tokens = len(prompt_token_ids) // block_size * block_size
        chunks = [
            tuple(prompt_token_ids[start : start + block_size])
            for start in range(0, full_tokens, block_size)
        ]
        if not chunks:
            raise ValueError("no host-only block chain for prompt")

        chains: list[tuple[ExternalBlockHash, ...]] = [()]
        for chunk in chunks:
            next_chains: list[tuple[ExternalBlockHash, ...]] = []
            for chain in chains:
                parent = chain[-1] if chain else None
                for block_hash, metadata in self._metadata.items():
                    if metadata.parent_block_hash != parent:
                        continue
                    if metadata.token_ids != chunk:
                        continue
                    if metadata.group_idx not in (None, 0):
                        continue
                    if metadata.kv_cache_spec_kind not in (None, "full_attention"):
                        continue
                    if not self.is_resident(block_hash, "CPU"):
                        continue
                    if self.is_resident(block_hash, "GPU"):
                        continue
                    next_chains.append((*chain, block_hash))
            chains = next_chains
            if not chains:
                raise ValueError("no host-only block chain for prompt")
        unique = list(dict.fromkeys(chains))
        if len(unique) != 1:
            raise ValueError("ambiguous host-only block chain for prompt")
        return unique[0]

    def _store(self, event: BlockStored) -> None:
        if not event.medium:
            raise ValueError("BlockStored event omitted medium")
        expected_tokens = len(event.block_hashes) * event.block_size
        if event.block_size <= 0 or len(event.token_ids) != expected_tokens:
            raise ValueError("BlockStored token geometry is inconsistent")
        parent = event.parent_block_hash
        for index, block_hash in enumerate(event.block_hashes):
            start = index * event.block_size
            metadata = BlockMetadata(
                block_hash=block_hash,
                parent_block_hash=parent,
                token_ids=tuple(event.token_ids[start : start + event.block_size]),
                block_size=event.block_size,
                group_idx=event.group_idx,
                kv_cache_spec_kind=event.kv_cache_spec_kind,
            )
            previous = self._metadata.get(block_hash)
            if previous is not None and previous != metadata:
                raise ValueError(f"conflicting metadata for block hash {block_hash!r}")
            self._metadata[block_hash] = metadata
            self._residency.setdefault(event.medium, Counter())[block_hash] += 1
            parent = block_hash

    def _remove(self, event: BlockRemoved) -> None:
        if not event.medium:
            raise ValueError("BlockRemoved event omitted medium")
        counts = self._residency.setdefault(event.medium, Counter())
        for block_hash in event.block_hashes:
            if counts[block_hash] > 0:
                counts[block_hash] -= 1
                if counts[block_hash] == 0:
                    del counts[block_hash]


def decode_event_frames(
    frames: Sequence[bytes],
    *,
    topic: bytes = b"kv-events",
) -> tuple[int, KVEventBatch]:
    if len(frames) != 3:
        raise ValueError("KV event message must contain three frames")
    received_topic, sequence_bytes, payload = frames
    if received_topic != topic:
        raise ValueError(f"unexpected topic: {received_topic!r}")
    if len(sequence_bytes) != 8:
        raise ValueError("KV event sequence must be eight bytes")
    sequence = int.from_bytes(sequence_bytes, "big")
    try:
        batch = _DECODER.decode(payload)
    except (TypeError, msgspec.DecodeError) as error:
        raise ValueError("invalid KV event payload") from error
    return sequence, batch


class KVEventSubscriber:
    def __init__(
        self,
        endpoint: str,
        *,
        topic: bytes = b"kv-events",
    ) -> None:
        self.topic = topic
        self.state = KVResidencyState()
        self._context = zmq.Context.instance()
        self._socket = self._context.socket(zmq.SUB)
        self._socket.setsockopt(zmq.SUBSCRIBE, topic)
        self._socket.connect(endpoint)
        self._closed = False

    def poll(self, timeout_ms: int) -> bool:
        if self._closed:
            raise RuntimeError("KV event subscriber is closed")
        if not self._socket.poll(timeout_ms):
            return False
        _, batch = decode_event_frames(
            self._socket.recv_multipart(),
            topic=self.topic,
        )
        self.state.apply_batch(batch)
        return True

    def close(self) -> None:
        if not self._closed:
            self._socket.close(linger=0)
            self._closed = True


__all__ = (
    "BlockMetadata",
    "KVEventSubscriber",
    "KVResidencyState",
    "decode_event_frames",
)
