# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import ctypes
import dataclasses
import hashlib
import importlib
import json
import os
from collections.abc import Callable, Iterable, Mapping
from typing import Any

import msgspec
from helpers import PROBE_PREFIX, emit_peer_message, emit_router_message
from kvcr import KVCR, KVCRBindings
from kvcr.config import (
    KVCRBackendConfigs,
    KVCRConfig,
    KVCRGuardConfig,
)
from kvcr.control_channels import (
    ZmqPeerControlChannel,
)
from kvcr.types import (
    MemDescriptor,
    OpHandle,
    OpResult,
    PinRequestId,
    PinResult,
)

from vllm.v1.kv_offload.base import OffloadKey
from vllm.v1.kv_offload.tiering.kvcr import manager as kvcr_manager

# Percentage of blocks withheld by the source to simulate a partial NIXL write.
_PARTIAL_LOAD_PCT: float | None = (
    float(os.environ["KVCR_TEST_PARTIAL_LOAD_PCT"])
    if "KVCR_TEST_PARTIAL_LOAD_PCT" in os.environ
    else None
)


def install_kvcr_test_fork_bridge(async_llm_cls: type) -> classmethod:
    current_factory = async_llm_cls.__dict__["from_vllm_config"]
    original_factory = getattr(
        current_factory.__func__,
        "_kvcr_test_fork_bridge_original",
        None,
    )
    if original_factory is not None:
        return original_factory

    original_bound_factory = current_factory.__get__(None, async_llm_cls)

    def fork_bridged_factory(cls, *args, **kwargs):
        os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "fork"
        return original_bound_factory(*args, **kwargs)

    fork_bridged_factory._kvcr_test_fork_bridge_original = current_factory
    async_llm_cls.from_vllm_config = classmethod(fork_bridged_factory)
    return current_factory


def _kv_fetch_payload(hint: object) -> dict[str, object] | None:
    if not isinstance(hint, Mapping):
        return None
    actions = hint.get("actions")
    if not isinstance(actions, list):
        return None
    for action in actions:
        if isinstance(action, Mapping) and action.get("action_type") == "kv.fetch":
            payload = action.get("payload")
            return dict(payload) if isinstance(payload, Mapping) else None
    return None


def install_router_decision_probe(handlers_module: Any) -> Callable[..., Any]:
    current_builder = handlers_module.build_sampling_params
    original_builder = getattr(
        current_builder,
        "_kvcr_test_router_probe_original",
        None,
    )
    if original_builder is not None:
        return original_builder

    def probed_builder(request, *args, **kwargs):
        extra_args = request.get("extra_args") or {}
        emit_router_message(
            "from_router",
            "worker_request",
            worker=os.environ["KVCR_TEST_WORKER"],
            request_id=request.get("request_id"),
            token_ids=request.get("token_ids"),
            extra_args=extra_args,
        )
        plan = _kv_fetch_payload(request.get("kv_hint"))
        emit(
            "router_decision",
            plan=plan,
            no_plan_reason="no_router_hint" if plan is None else None,
        )
        return current_builder(request, *args, **kwargs)

    probed_builder._kvcr_test_router_probe_original = current_builder
    handlers_module.build_sampling_params = probed_builder
    return current_builder


def emit(operation: str, **fields: Any) -> None:
    record = {
        "operation": operation,
        "worker": os.environ["KVCR_TEST_WORKER"],
        **fields,
    }
    print(PROBE_PREFIX + json.dumps(record, sort_keys=True), flush=True)


def descriptor_checksum(descriptors: Iterable[MemDescriptor]) -> str:
    checksum = hashlib.sha256()
    for descriptor in descriptors:
        checksum.update(ctypes.string_at(descriptor.addr, descriptor.size))
    return checksum.hexdigest()


def descriptors_size(descriptors: Iterable[MemDescriptor]) -> int:
    return sum(descriptor.size for descriptor in descriptors)


class ChecksumPinning:
    def __init__(
        self,
        poll_pin_results: Callable[[], Iterable[tuple[PinRequestId, PinResult]]],
    ) -> None:
        self._poll_pin_results = poll_pin_results

    def poll_pin_results(
        self,
    ) -> list[tuple[PinRequestId, PinResult]]:
        completed = []
        for request, result in self._poll_pin_results():
            if result is not None:
                pin_handle, descriptors = result
                if _PARTIAL_LOAD_PCT is not None:
                    # ponytail: nullify descriptors beyond the deliverable prefix.
                    # _submit_prepared_source_write builds completed_keys as a
                    # contiguous prefix of ordered_keys, stopping at the first miss.
                    # delivered = floor(N * (1 - pct/100)).
                    keys_in_order = list(descriptors)
                    max_blocks = int(len(keys_in_order) * (1 - _PARTIAL_LOAD_PCT / 100))
                    descriptors = {
                        key: (descriptors[key] if i < max_blocks else None)
                        for i, key in enumerate(keys_in_order)
                    }
                    result = (pin_handle, descriptors)
                for key, block_descriptors in descriptors.items():
                    if block_descriptors is None:
                        continue
                    emit(
                        "source_checksum",
                        key=key.hex(),
                        size=descriptors_size(block_descriptors),
                        sha256=descriptor_checksum(block_descriptors),
                    )
            completed.append((request, result))
        return completed


class ObservableControlChannel(ZmqPeerControlChannel):
    @staticmethod
    def _message_fields(message: bytes) -> dict[str, Any]:
        fields: dict[str, Any] = {"payload_bytes": len(message)}
        try:
            payload = msgspec.msgpack.decode(message)
        except (TypeError, msgspec.DecodeError) as exc:
            fields["decode_error"] = type(exc).__name__
            return fields
        if not isinstance(payload, dict):
            fields["decode_error"] = "payload is not a map"
            return fields
        fields["message_type"] = payload.get("type")
        for name in ("op_handle", "target_agent"):
            if name in payload:
                fields[name] = payload[name]
        keys = payload.get("keys")
        if isinstance(keys, list):
            fields["key_count"] = len(keys)
            fields["keys"] = [
                key.hex() if isinstance(key, bytes) else repr(key) for key in keys
            ]
        descriptors = payload.get("dst_descriptors")
        if isinstance(descriptors, list):
            fields["descriptor_count"] = len(descriptors)
        metadata = payload.get("target_agent_metadata")
        if isinstance(metadata, bytes):
            fields["target_agent_metadata_bytes"] = len(metadata)
        return fields

    @staticmethod
    def _emit_message(
        direction: str,
        message: bytes,
        remote_endpoint: str,
        **fields: Any,
    ) -> None:
        emit_peer_message(
            direction=direction,
            worker=os.environ["KVCR_TEST_WORKER"],
            remote_worker=os.environ["KVCR_TEST_REMOTE_WORKER"],
            local_endpoint=os.environ["KVCR_TEST_CONTROL_ENDPOINT"],
            remote_endpoint=remote_endpoint,
            **ObservableControlChannel._message_fields(message),
            **fields,
        )

    def send(self, endpoint: str, message: bytes) -> bool:
        success = super().send(endpoint, message)
        self._emit_message(
            "send",
            message,
            endpoint,
            success=success,
        )
        return success

    def recv(self) -> list[bytes]:
        messages = super().recv()
        for message in messages:
            self._emit_message(
                "recv",
                message,
                os.environ["KVCR_TEST_REMOTE_CONTROL_ENDPOINT"],
            )
        return messages


class ObservableKVCR(KVCR):
    def __init__(
        self,
        config: KVCRConfig,
        bindings: KVCRBindings,
        backend_configs: KVCRBackendConfigs,
        guard_config: KVCRGuardConfig | None = None,
    ) -> None:
        pinning = ChecksumPinning(bindings.poll_pin_results)
        super().__init__(
            config,
            dataclasses.replace(
                bindings,
                poll_pin_results=pinning.poll_pin_results,
            ),
            backend_configs,
            guard_config,
        )
        local_dram = self._core._local_dram
        if local_dram is not None:
            memory_regions = getattr(local_dram, "memory_regions", None)
            if memory_regions is None:
                memory_regions = (local_dram.memory_region,)
            memory_regions = tuple(memory_regions)
            progress_submit = self._core._progress.submit

            def observed_progress_submit(op):
                # Only source writes carry a completed prefix; other operations
                # (a local copy, say) reach the loop with no such shape.
                if hasattr(op, "completed_count"):
                    keys = op.ordered_keys[: op.completed_count]
                    for key, descriptors in zip(keys, op.src_descriptors):
                        block_descriptors = (
                            descriptors
                            if isinstance(descriptors, list)
                            else [descriptors]
                        )
                        if all(
                            any(
                                start <= descriptor.addr
                                and descriptor.addr + descriptor.size <= start + length
                                for start, length in memory_regions
                            )
                            for descriptor in block_descriptors
                        ):
                            emit(
                                "source_checksum",
                                key=key.hex(),
                                size=descriptors_size(block_descriptors),
                                sha256=descriptor_checksum(block_descriptors),
                                region="kvcr_g2",
                            )
                progress_submit(op)

            self._core._progress.submit = observed_progress_submit
        self._destination_descriptors: dict[
            OpHandle, dict[OffloadKey, list[MemDescriptor]]
        ] = {}
        emit(
            "init",
            endpoint_name=self.config.nixl_agent_name,
            control_endpoint=(
                bindings.framework_control.endpoint
                if bindings.framework_control is not None
                else None
            ),
            kvcr_pid=os.getpid(),
        )

    def submit_hint(
        self,
        hints: Mapping[str, object],
        request_id: str | None = None,
    ) -> None:
        super().submit_hint(hints=hints, request_id=request_id)
        normalized_hints = _kv_fetch_payload(hints) or {}
        emit(
            "submit_hint",
            keys=[],
            src=normalized_hints.get("source_control_endpoint"),
            mode=normalized_hints.get("mode", "copy"),
            hints=normalized_hints,
            request_id=request_id,
        )

    def deliver(
        self,
        blocks: Mapping[OffloadKey, list[MemDescriptor]],
        request_id: str | None = None,
    ) -> OpHandle:
        op_handle = super().deliver(blocks, request_id=request_id)
        self._destination_descriptors[op_handle] = dict(blocks)
        emit(
            "deliver",
            op_handle=op_handle,
            request_id=request_id,
            blocks=[
                {
                    "key": bytes(key).hex(),
                    **dataclasses.asdict(descriptors[0]),
                    "size": descriptors_size(descriptors),
                }
                for key, descriptors in blocks.items()
            ],
        )
        return op_handle

    def poll_completed(self) -> Iterable[OpResult]:
        completed = list(super().poll_completed())
        for handle, entries in completed:
            descriptors = self._destination_descriptors.get(handle, {})
            for key, result in entries.items():
                block_descriptors = descriptors.pop(key, None)
                if result.success and block_descriptors is not None:
                    emit(
                        "destination_checksum",
                        key=key.hex(),
                        size=descriptors_size(block_descriptors),
                        sha256=descriptor_checksum(block_descriptors),
                        op_handle=handle,
                    )
            if not descriptors:
                self._destination_descriptors.pop(handle, None)
        if completed:
            emit(
                "poll_completed",
                results=[
                    {
                        "op_handle": handle,
                        "entries": {
                            key.hex(): result.success for key, result in entries.items()
                        },
                    }
                    for handle, entries in completed
                ],
            )
        return completed


def run_worker() -> None:
    kvcr_manager.KVCR = ObservableKVCR
    kvcr_manager.ZmqPeerControlChannel = ObservableControlChannel

    main_module = importlib.import_module("dynamo.vllm.main")
    handlers_module = importlib.import_module("dynamo.vllm.handlers")
    install_kvcr_test_fork_bridge(main_module.AsyncLLM)
    install_router_decision_probe(handlers_module)

    main_module.main()


if __name__ == "__main__":
    run_worker()
