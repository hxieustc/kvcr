# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import ast
import asyncio
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from vllm.v1.kv_offload.tiering.kvcr import manager as kvcr_manager

from benchmarks.kvccbench.kvccbench.routers.mockrouter.agent import (
    AgentProtocolError,
    WorkerAgent,
    parse_request,
)
from benchmarks.kvccbench.kvccbench.worker.entrypoint import (
    ObservableControlChannel,
    ObservableKVCR,
    install_benchmark_probes,
)


def test_mockrouter_agent_module_owns_worker_agent_protocol() -> None:
    from benchmarks.kvccbench.kvccbench.routers.mockrouter import agent

    assert agent.AgentProtocolError.__module__.endswith(".routers.mockrouter.agent")
    assert agent.WorkerAgent.__module__.endswith(".routers.mockrouter.agent")
    assert agent.parse_request.__module__.endswith(".routers.mockrouter.agent")


def test_mockrouter_agent_imports_in_fresh_python_process() -> None:
    code = (
        "import benchmarks.kvccbench.kvccbench.routers.mockrouter.agent as agent; "
        "print(agent.AgentProtocolError.__name__)"
    )

    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=Path(__file__).parents[3],
        text=True,
        capture_output=True,
        timeout=30,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "AgentProtocolError"


def test_mockrouter_agent_tests_use_native_top_level_imports() -> None:
    tree = ast.parse(Path(__file__).read_text())
    legacy_imports: list[str] = []
    native_imports: list[str] = []
    for node in tree.body:
        if not isinstance(node, ast.ImportFrom):
            continue
        if node.module == "benchmarks.kvccbench.kvccbench.routerless_agent":
            legacy_imports.append(node.module)
        if node.module == "benchmarks.kvccbench.kvccbench.routers.mockrouter.agent":
            native_imports.append(node.module)

    assert legacy_imports == []
    assert native_imports


class FakeEngine:
    def __init__(self) -> None:
        self.calls: list[tuple[Any, Any, str]] = []
        self.kv_hints: list[Any] = []

    async def generate(self, prompt, sampling_params, request_id, kv_hints=None):
        self.calls.append((prompt, sampling_params, request_id))
        self.kv_hints.append(kv_hints)
        yield SimpleNamespace(
            finished=False,
            prompt_token_ids=[1, 2],
            outputs=[SimpleNamespace(token_ids=[7], text="a", finish_reason=None)],
        )
        yield SimpleNamespace(
            finished=True,
            prompt_token_ids=[1, 2],
            outputs=[
                SimpleNamespace(
                    token_ids=[7, 8],
                    text="ab",
                    finish_reason="length",
                )
            ],
        )


def test_benchmark_probe_installer_is_dynamo_independent(monkeypatch) -> None:
    monkeypatch.setattr(kvcr_manager, "KVCR", object())
    monkeypatch.setattr(kvcr_manager, "ZmqPeerControlChannel", object())

    install_benchmark_probes()

    assert kvcr_manager.KVCR is ObservableKVCR
    assert kvcr_manager.ZmqPeerControlChannel is ObservableControlChannel


def _generate_request() -> dict[str, object]:
    return {
        "operation": "generate",
        "request_id": "request-0",
        "input_text": "input",
        "token_ids": [1, 2],
        "max_tokens": 2,
        "temperature": 0.0,
        "ignore_eos": True,
        "seed": 4,
        "kv_transfer_params": {
            "kv_hint": {
                "protocol_version": "0.1",
                "message_id": "request-0",
                "actions": [
                    {
                        "action_id": "a1",
                        "action_type": "kv.fetch",
                        "action_version": "1.0",
                        "payload": {
                            "source_control_endpoint": "tcp://127.0.0.1:1",
                            "block_hashes": [1],
                        },
                    }
                ],
            }
        },
    }


def test_parse_request_rejects_malformed_input() -> None:
    with pytest.raises(AgentProtocolError, match="JSON object"):
        parse_request("[]")
    with pytest.raises(AgentProtocolError, match="operation"):
        parse_request("{}")
    with pytest.raises(AgentProtocolError, match="request_id"):
        parse_request('{"operation":"generate"}')


def test_generate_propagates_kv_hint_and_returns_raw_output() -> None:
    async def run():
        engine = FakeEngine()
        agent = WorkerAgent(engine)
        request = _generate_request()

        response = await agent.handle(request)

        prompt, sampling, request_id = engine.calls[0]
        assert prompt["prompt_token_ids"] == [1, 2]
        assert request_id == "request-0"
        assert sampling.extra_args is None
        hints = engine.kv_hints[0]
        assert hints.message_id == "request-0"
        assert hints.actions[0].payload["block_hashes"] == [1]
        assert response["request_id"] == "request-0"
        assert response["input"] == {"text": "input", "token_ids": [1, 2]}
        assert response["output"] == {"text": "ab", "token_ids": [7, 8]}
        assert response["finish_reason"] == "length"
        assert len(response["token_timestamps_ns"]) == 2
        assert response["token_timestamps_ns"] == sorted(
            response["token_timestamps_ns"]
        )

    asyncio.run(run())


def test_generate_omits_extra_args_without_plan() -> None:
    async def run():
        request = _generate_request()
        request.pop("kv_transfer_params")
        engine = FakeEngine()

        await WorkerAgent(engine).handle(request)

        assert engine.calls[0][1].extra_args is None
        assert engine.kv_hints == [None]

    asyncio.run(run())


def test_agent_health_shutdown_and_duplicate_request_ids() -> None:
    async def run():
        agent = WorkerAgent(FakeEngine())
        assert await agent.handle(
            {"operation": "health", "request_id": "health-0"}
        ) == {"ok": True, "request_id": "health-0", "status": "ready"}
        await agent.handle(_generate_request())
        with pytest.raises(AgentProtocolError, match="duplicate"):
            await agent.handle(_generate_request())
        response = await agent.handle(
            {"operation": "shutdown", "request_id": "shutdown-0"}
        )
        assert response["status"] == "shutting_down"
        assert agent.shutdown_requested.is_set()

    asyncio.run(run())


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("token_ids", [1, True]),
        ("token_ids", []),
        ("max_tokens", 0),
        ("input_text", 1),
        ("kv_transfer_params", []),
    ],
)
def test_generate_validation_fails_closed(field: str, value: object) -> None:
    async def run():
        request = _generate_request()
        request[field] = value
        with pytest.raises(AgentProtocolError):
            await WorkerAgent(FakeEngine()).handle(request)

    asyncio.run(run())
