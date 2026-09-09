# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Iterable
from dataclasses import dataclass, replace
from typing import Any

_MAX_SIGNED_INT64 = 2**63 - 1


@dataclass(frozen=True)
class NormalizedRequest:
    schema_version: int
    request_id: str
    session_id: str | None
    arrival_time_ms: float
    isl: int
    osl: int
    logical_hash_ids: tuple[str, ...]
    prompt_token_ids: tuple[int, ...]
    target_worker_policy: str
    remote_g2_ratio: float
    sampling_seed: int
    replay_policy: str
    client_slot: int | None
    temperature: float
    ignore_eos: bool
    max_tokens: int

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible normalized request."""
        return {
            "schema_version": self.schema_version,
            "request_id": self.request_id,
            "session_id": self.session_id,
            "arrival_time_ms": self.arrival_time_ms,
            "isl": self.isl,
            "osl": self.osl,
            "logical_hash_ids": list(self.logical_hash_ids),
            "prompt_token_ids": list(self.prompt_token_ids),
            "target_worker_policy": self.target_worker_policy,
            "remote_g2_ratio": self.remote_g2_ratio,
            "sampling_seed": self.sampling_seed,
            "replay_policy": self.replay_policy,
            "client_slot": self.client_slot,
            "temperature": self.temperature,
            "ignore_eos": self.ignore_eos,
            "max_tokens": self.max_tokens,
        }


def build_token_id_pool(
    token_ids: Iterable[int], *, special_token_ids: Iterable[int] = ()
) -> tuple[int, ...]:
    """Build a stable pool of usable tokenizer vocabulary IDs."""
    special_ids = _validated_token_ids(special_token_ids, "special_token_ids")
    vocabulary_ids = _validated_token_ids(token_ids, "token_ids")
    usable_ids = tuple(sorted(vocabulary_ids - special_ids))
    if not usable_ids:
        raise ValueError("usable token-ID pool is empty")
    return usable_ids


def replace_prompt_suffix(
    request: NormalizedRequest,
    suffix_token_ids: tuple[int, ...],
    *,
    block_size: int,
) -> NormalizedRequest:
    """Replace a prompt suffix and keep its logical block hashes consistent."""
    if not suffix_token_ids:
        raise ValueError("prompt suffix must be nonempty")
    if len(suffix_token_ids) > len(request.prompt_token_ids):
        raise ValueError("prompt suffix is longer than the prompt")
    prompt_token_ids = (
        request.prompt_token_ids[: -len(suffix_token_ids)] + suffix_token_ids
    )
    return replace(
        request,
        prompt_token_ids=prompt_token_ids,
        logical_hash_ids=_logical_hash_ids(prompt_token_ids, block_size),
    )


def request_with_prompt(
    request: NormalizedRequest,
    prompt_token_ids: tuple[int, ...],
    *,
    block_size: int,
) -> NormalizedRequest:
    logical_hash_ids = tuple(
        hashlib.sha256(
            json.dumps(
                prompt_token_ids[start : start + block_size],
                separators=(",", ":"),
            ).encode()
        ).hexdigest()
        for start in range(0, len(prompt_token_ids), block_size)
    )
    return replace(
        request,
        isl=len(prompt_token_ids),
        logical_hash_ids=logical_hash_ids,
        prompt_token_ids=prompt_token_ids,
    )


def generate_synthetic_requests(
    *,
    num_requests: int,
    isl: int,
    osl: int,
    block_size: int,
    token_ids: Iterable[int],
    seed: int,
    shared_prefix_ratio: float,
    replay_policy: str,
    concurrency: int,
    target_worker_policy: str,
    remote_g2_ratio: float,
    special_token_ids: Iterable[int] = (),
    arrival_interval_ms: float = 0.0,
) -> tuple[NormalizedRequest, ...]:
    """Generate a deterministic, tokenizer-valid synthetic workload."""
    _require_positive_int(num_requests, "num_requests")
    _require_positive_int(isl, "isl")
    _require_positive_int(osl, "osl")
    _require_positive_int(block_size, "block_size")
    _require_nonnegative_int(seed, "seed")
    if seed + num_requests - 1 > _MAX_SIGNED_INT64:
        raise ValueError("sampling seeds exceed signed int64 maximum")
    _require_positive_int(concurrency, "concurrency")
    _require_ratio(shared_prefix_ratio, "shared_prefix_ratio")
    _require_ratio(remote_g2_ratio, "remote_g2_ratio")
    _require_nonnegative_number(arrival_interval_ms, "arrival_interval_ms")
    if replay_policy not in {"concurrency", "timestamp"}:
        raise ValueError(f"unknown replay_policy: {replay_policy}")
    last_arrival_time_ms = (num_requests - 1) * float(arrival_interval_ms)
    if replay_policy == "timestamp" and not math.isfinite(last_arrival_time_ms):
        raise ValueError("last arrival time must be finite")
    if not isinstance(target_worker_policy, str) or not target_worker_policy:
        raise ValueError("target_worker_policy must be a nonempty string")

    usable_ids = build_token_id_pool(token_ids, special_token_ids=special_token_ids)
    try:
        shared_token_count = math.floor(isl * shared_prefix_ratio)
    except OverflowError as error:
        raise ValueError("isl and shared_prefix_ratio are too large") from error
    suffix_length = isl - shared_token_count
    identity_width = 0
    if suffix_length:
        identity_width = _identity_width(
            vocabulary_size=len(usable_ids),
            suffix_length=suffix_length,
            num_requests=num_requests,
        )

    shared_prefix = tuple(
        usable_ids[
            _stable_token_index(
                seed=seed,
                domain="shared-prefix",
                request_index=None,
                position=position,
                vocabulary_size=len(usable_ids),
            )
        ]
        for position in range(shared_token_count)
    )
    identity_positions = _dispersed_positions(
        length=suffix_length, count=identity_width
    )

    requests = []
    for request_index in range(num_requests):
        suffix = _generate_suffix(
            seed=seed,
            request_index=request_index,
            length=suffix_length,
            usable_ids=usable_ids,
            identity_positions=identity_positions,
        )
        prompt_token_ids = shared_prefix + suffix
        client_slot = (
            request_index % concurrency if replay_policy == "concurrency" else None
        )
        requests.append(
            NormalizedRequest(
                schema_version=1,
                request_id=f"request-{request_index:06d}",
                session_id=(
                    f"client-{client_slot}" if client_slot is not None else None
                ),
                arrival_time_ms=(
                    0.0
                    if replay_policy == "concurrency"
                    else request_index * float(arrival_interval_ms)
                ),
                isl=isl,
                osl=osl,
                logical_hash_ids=_logical_hash_ids(prompt_token_ids, block_size),
                prompt_token_ids=prompt_token_ids,
                target_worker_policy=target_worker_policy,
                remote_g2_ratio=float(remote_g2_ratio),
                sampling_seed=seed + request_index,
                replay_policy=replay_policy,
                client_slot=client_slot,
                temperature=0.0,
                ignore_eos=True,
                max_tokens=osl,
            )
        )
    return tuple(requests)


def _validated_token_ids(token_ids: Iterable[int], name: str) -> set[int]:
    try:
        values = tuple(token_ids)
    except TypeError as error:
        raise ValueError(f"{name} must be an iterable of token IDs") from error
    if any(
        isinstance(token_id, bool) or not isinstance(token_id, int) or token_id < 0
        for token_id in values
    ):
        raise ValueError(f"{name} must contain nonnegative integer token IDs")
    return set(values)


def _identity_width(
    *, vocabulary_size: int, suffix_length: int, num_requests: int
) -> int:
    capacity = 1
    for width in range(suffix_length + 1):
        if capacity >= num_requests:
            return width
        capacity *= vocabulary_size
    raise ValueError(
        f"cannot generate {num_requests} unique suffixes with "
        f"{vocabulary_size} usable token IDs and suffix length {suffix_length}"
    )


def _dispersed_positions(*, length: int, count: int) -> tuple[int, ...]:
    if count == 0:
        return ()
    if count == 1:
        return (0,)
    return tuple(
        identity_index * (length - 1) // (count - 1) for identity_index in range(count)
    )


def _generate_suffix(
    *,
    seed: int,
    request_index: int,
    length: int,
    usable_ids: tuple[int, ...],
    identity_positions: tuple[int, ...],
) -> tuple[int, ...]:
    base = len(usable_ids)
    identity_digits = []
    identity_value = request_index
    for _ in identity_positions:
        identity_value, digit = divmod(identity_value, base)
        identity_digits.append(digit)
    identity_by_position = dict(zip(identity_positions, identity_digits))
    return tuple(
        usable_ids[
            identity_by_position.get(
                position,
                _stable_token_index(
                    seed=seed,
                    domain="request-suffix",
                    request_index=request_index,
                    position=position,
                    vocabulary_size=base,
                ),
            )
        ]
        for position in range(length)
    )


def _stable_token_index(
    *,
    seed: int,
    domain: str,
    request_index: int | None,
    position: int,
    vocabulary_size: int,
) -> int:
    content = f"{seed}:{domain}:{request_index}:{position}".encode()
    digest = hashlib.sha256(content).digest()
    return int.from_bytes(digest[:8], "big") % vocabulary_size


def _logical_hash_ids(
    prompt_token_ids: tuple[int, ...], block_size: int
) -> tuple[str, ...]:
    full_block_count = len(prompt_token_ids) // block_size
    hashes = []
    for block_index in range(full_block_count):
        start = block_index * block_size
        block = prompt_token_ids[start : start + block_size]
        content = ",".join(str(token_id) for token_id in block).encode()
        hashes.append(hashlib.sha256(content).hexdigest())
    return tuple(hashes)


def _require_positive_int(value: int, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be positive")


def _require_nonnegative_int(value: int, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")


def _require_ratio(value: float, name: str) -> None:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not _is_finite(value)
        or not 0 <= value <= 1
    ):
        raise ValueError(f"{name} must be between 0 and 1")


def _require_nonnegative_number(value: float, name: str) -> None:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not _is_finite(value)
        or value < 0
    ):
        raise ValueError(f"{name} must be nonnegative")


def _is_finite(value: int | float) -> bool:
    try:
        return math.isfinite(value)
    except OverflowError:
        return False
