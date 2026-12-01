# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import ctypes
import dataclasses
import hashlib
import importlib
import json
import os
import time
from collections.abc import Callable, Iterable, Mapping
from typing import Any

import msgspec
from kvcr import KVCR, KVCRBindings
from kvcr.config import (
    KVCRBackendConfigs,
    KVCRConfig,
    KVCRGuardConfig,
)
from kvcr.runtime.control_channels import ZmqPeerControlChannel
from kvcr.types import (
    BlockKey,
    MemoryRef,
    OpHandle,
    OpResult,
    PinRequestId,
    PinResult,
    RegionDescriptor,
)

from benchmarks.kvccbench.kvccbench.worker.helpers import (
    PROBE_PREFIX,
    emit_peer_message,
    emit_router_message,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.events import (
    OffloadingEventsTracker,
)
from vllm.v1.kv_offload.tiering.kvcr import manager as kvcr_manager


def install_benchmark_probes() -> None:
    kvcr_manager.KVCR = ObservableKVCR
    kvcr_manager.ZmqPeerControlChannel = ObservableControlChannel


def install_kvcc_test_metadata_bridge() -> Callable[..., None]:
    current_init = OffloadingEventsTracker.__init__
    original_init = getattr(current_init, "_kvcc_test_metadata_bridge_original", None)
    if original_init is not None:
        return original_init

    def metadata_bridged_init(self, config) -> None:
        current_init(self, config)
        self.self_describing_enabled = config.enable_kv_cache_events
        print(
            "[kvcc-secondary] metadata bridge tracker init "
            f"pid={os.getpid()} enabled={self.self_describing_enabled}",
            flush=True,
        )

    metadata_bridged_init._kvcc_test_metadata_bridge_original = current_init
    OffloadingEventsTracker.__init__ = metadata_bridged_init
    print(
        f"[kvcc-secondary] metadata bridge installed pid={os.getpid()}",
        flush=True,
    )
    return current_init


def install_kvcc_test_fork_bridge(async_llm_cls: type) -> classmethod:
    current_factory = async_llm_cls.__dict__["from_vllm_config"]
    original_factory = getattr(
        current_factory.__func__,
        "_kvcc_test_fork_bridge_original",
        None,
    )
    if original_factory is not None:
        return original_factory

    original_bound_factory = current_factory.__get__(None, async_llm_cls)

    def fork_bridged_factory(cls, *args, **kwargs):
        os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "fork"
        return original_bound_factory(*args, **kwargs)

    fork_bridged_factory._kvcc_test_fork_bridge_original = current_factory
    async_llm_cls.from_vllm_config = classmethod(fork_bridged_factory)
    return current_factory


def _kv_fetch_payload(hint: object) -> dict[str, object] | None:
    if isinstance(hint, msgspec.Struct):
        hint = msgspec.to_builtins(hint)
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
        "_kvcc_test_router_probe_original",
        None,
    )
    if original_builder is not None:
        return original_builder

    def probed_builder(request, *args, **kwargs):
        extra_args = request.get("extra_args") or {}
        emit_router_message(
            "from_router",
            "worker_request",
            worker=os.environ["KVCC_TEST_WORKER"],
            request_id=request.get("request_id"),
            token_ids=request.get("token_ids"),
            extra_args=extra_args,
        )
        plan = _kv_fetch_payload(request.get("kv_hint"))
        emit(
            "router_decision",
            benchmark_request_id=extra_args.get("kvccbench_request_id"),
            plan=plan,
            no_plan_reason="no_router_hint" if plan is None else None,
        )
        sampling_params = current_builder(request, *args, **kwargs)
        emit(
            "resolved_sampling_params",
            temperature=getattr(sampling_params, "temperature", None),
            seed=getattr(sampling_params, "seed", None),
        )
        return sampling_params

    probed_builder._kvcc_test_router_probe_original = current_builder
    handlers_module.build_sampling_params = probed_builder
    return current_builder


def emit(operation: str, **fields: Any) -> None:
    record = {
        "operation": operation,
        "worker": os.environ["KVCC_TEST_WORKER"],
        "ts_ns": time.monotonic_ns(),
        "wall_time_ns": time.time_ns(),
        **fields,
    }
    print(PROBE_PREFIX + json.dumps(record, sort_keys=True), flush=True)


_FRAMEWORK_REGIONS: list[RegionDescriptor] = []


def resolve_memory_ref(ref: MemoryRef) -> tuple[int, int]:
    """Return (address, size) of a MemoryRef in the framework registrations."""
    region = next((r for r in _FRAMEWORK_REGIONS if r.label == ref.label), None)
    if region is None and len(_FRAMEWORK_REGIONS) == 1:
        region = _FRAMEWORK_REGIONS[0]
    if region is None or not 0 <= ref.element_index < region.count:
        raise RuntimeError(f"cannot resolve KVCR memory reference {ref!r}")
    return region.addr + ref.element_index * (region.stride or region.size), region.size


def descriptor_checksum(descriptors: Iterable[MemoryRef]) -> str:
    checksum = hashlib.sha256()
    for descriptor in descriptors:
        addr, size = resolve_memory_ref(descriptor)
        checksum.update(ctypes.string_at(addr, size))
    return checksum.hexdigest()


def descriptors_size(descriptors: Iterable[MemoryRef]) -> int:
    return sum(resolve_memory_ref(descriptor)[1] for descriptor in descriptors)


def checksum_mode() -> str:
    mode = os.environ.get("KVCCBENCH_CHECKSUM", "off").strip().lower()
    if mode not in {"off", "sample", "full"}:
        raise RuntimeError("KVCCBENCH_CHECKSUM must be one of: off, sample, full")
    return mode


def checksum_sample_blocks() -> int:
    value = os.environ.get("KVCCBENCH_CHECKSUM_SAMPLE_BLOCKS", "1")
    try:
        blocks = int(value)
    except ValueError as exc:
        raise RuntimeError(
            "KVCCBENCH_CHECKSUM_SAMPLE_BLOCKS must be an integer"
        ) from exc
    if blocks <= 0:
        raise RuntimeError("KVCCBENCH_CHECKSUM_SAMPLE_BLOCKS must be positive")
    return blocks


def checksum_keys(
    descriptors: Mapping[BlockKey, list[MemoryRef] | None],
) -> set[BlockKey]:
    mode = checksum_mode()
    if mode == "off":
        return set()
    keys = sorted(
        (key for key, descriptor in descriptors.items() if descriptor is not None),
        key=lambda key: key.hex(),
    )
    if mode == "sample":
        keys = keys[: checksum_sample_blocks()]
    return set(keys)


class ChecksumPinning:
    def __init__(
        self,
        poll_pin_results: Callable[[], Iterable[tuple[PinRequestId, PinResult]]],
    ) -> None:
        self._poll_pin_results = poll_pin_results

    def poll_pin_results(self) -> list[tuple[PinRequestId, PinResult]]:
        results = list(self._poll_pin_results())
        for _, result in results:
            self.observe_result(result)
        return results

    def observe_result(self, result: Any) -> Any:
        if not isinstance(result, tuple):
            return result
        pin_handle, descriptors = result
        sampled_keys = checksum_keys(descriptors)
        for key, block_descriptors in descriptors.items():
            if block_descriptors is None or key not in sampled_keys:
                continue
            emit(
                "source_checksum",
                key=key.hex(),
                size=descriptors_size(block_descriptors),
                sha256=descriptor_checksum(block_descriptors),
            )
        return pin_handle, descriptors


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
            worker=os.environ["KVCC_TEST_WORKER"],
            remote_worker=os.environ["KVCC_TEST_REMOTE_WORKER"],
            local_endpoint=os.environ["KVCC_TEST_CONTROL_ENDPOINT"],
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
                "dynamic",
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
        self._checksum_pinning = ChecksumPinning(bindings.poll_pin_results)
        observed_bindings = msgspec.structs.replace(
            bindings,
            poll_pin_results=self._checksum_pinning.poll_pin_results,
        )
        _FRAMEWORK_REGIONS[:] = backend_configs.framework_regions
        super().__init__(config, observed_bindings, backend_configs, guard_config)
        self._destination_descriptors: dict[
            OpHandle, dict[BlockKey, list[MemoryRef]]
        ] = {}
        emit(
            "init",
            endpoint_name=config.nixl_agent_name,
            control_endpoint=(
                getattr(bindings.framework_control, "endpoint", None)
                if bindings.framework_control is not None
                else None
            ),
        )

    def submit_hint(
        self,
        hints: msgspec.Struct,
        request_id: str | None = None,
    ) -> None:
        super().submit_hint(hints=hints, request_id=request_id)
        normalized_hints = _kv_fetch_payload(hints) or {}
        emit(
            "prefetch",
            keys=[],
            src=normalized_hints.get("source_control_endpoint"),
            mode=normalized_hints.get("mode", "copy"),
            hints=normalized_hints,
            request_id=request_id,
        )

    def deliver(
        self,
        blocks: Mapping[BlockKey, list[MemoryRef]],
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
                    "addr": resolve_memory_ref(descriptors[0])[0],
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
            sampled_keys = checksum_keys(descriptors)
            for key, success in entries.items():
                block_descriptors = descriptors.pop(key, None)
                entry_success = (
                    success.success if hasattr(success, "success") else bool(success)
                )
                if (
                    entry_success
                    and block_descriptors is not None
                    and key in sampled_keys
                ):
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
                            key.hex(): (
                                success.success
                                if hasattr(success, "success")
                                else bool(success)
                            )
                            for key, success in entries.items()
                        },
                    }
                    for handle, entries in completed
                ],
            )
        return completed


def run_worker() -> None:
    install_benchmark_probes()
    install_kvcc_test_metadata_bridge()

    main_module = importlib.import_module("dynamo.vllm.main")
    handlers_module = importlib.import_module("dynamo.vllm.handlers")
    install_kvcc_test_fork_bridge(main_module.AsyncLLM)
    install_router_decision_probe(handlers_module)

    main_module.main()


if __name__ == "__main__":
    run_worker()
