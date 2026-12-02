# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Mapping
from typing import Any

import msgspec
from vllm import SamplingParams
from vllm.inputs import TokensPrompt
from vllm.v1.kv_hints import KvHintsEnvelope


class AgentProtocolError(ValueError):
    pass


def parse_request(line: str) -> dict[str, Any]:
    try:
        request = json.loads(line)
    except json.JSONDecodeError as error:
        raise AgentProtocolError("request must be valid JSON") from error
    if not isinstance(request, dict):
        raise AgentProtocolError("request must be a JSON object")
    if not isinstance(request.get("operation"), str):
        raise AgentProtocolError("request operation must be a string")
    if not isinstance(request.get("request_id"), str) or not request["request_id"]:
        raise AgentProtocolError("request_id must be a non-empty string")
    return request


class WorkerAgent:
    def __init__(self, engine: Any) -> None:
        self.engine = engine
        self.shutdown_requested = asyncio.Event()
        self._request_ids: set[str] = set()

    async def handle(self, request: Mapping[str, Any]) -> dict[str, Any]:
        operation = request.get("operation")
        request_id = request.get("request_id")
        if not isinstance(operation, str):
            raise AgentProtocolError("request operation must be a string")
        if not isinstance(request_id, str) or not request_id:
            raise AgentProtocolError("request_id must be a non-empty string")
        if request_id in self._request_ids:
            raise AgentProtocolError(f"duplicate request_id: {request_id}")
        self._request_ids.add(request_id)

        if operation == "health":
            return {"ok": True, "request_id": request_id, "status": "ready"}
        if operation == "shutdown":
            self.shutdown_requested.set()
            return {
                "ok": True,
                "request_id": request_id,
                "status": "shutting_down",
            }
        if operation == "generate":
            return await self._generate(request)
        raise AgentProtocolError(f"unsupported operation: {operation}")

    async def _generate(self, request: Mapping[str, Any]) -> dict[str, Any]:
        request_id = request["request_id"]
        token_ids = request.get("token_ids")
        input_text = request.get("input_text")
        max_tokens = request.get("max_tokens")
        temperature = request.get("temperature")
        ignore_eos = request.get("ignore_eos")
        seed = request.get("seed")
        kv_transfer_params = request.get("kv_transfer_params")

        if (
            not isinstance(token_ids, list)
            or not token_ids
            or any(
                not isinstance(token, int) or isinstance(token, bool)
                for token in token_ids
            )
        ):
            raise AgentProtocolError("token_ids must be a non-empty integer list")
        if not isinstance(input_text, str):
            raise AgentProtocolError("input_text must be a string")
        if (
            not isinstance(max_tokens, int)
            or isinstance(max_tokens, bool)
            or max_tokens <= 0
        ):
            raise AgentProtocolError("max_tokens must be a positive integer")
        if not isinstance(temperature, int | float) or isinstance(temperature, bool):
            raise AgentProtocolError("temperature must be numeric")
        if not isinstance(ignore_eos, bool):
            raise AgentProtocolError("ignore_eos must be a boolean")
        if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
            raise AgentProtocolError("seed must be a nonnegative integer")
        if kv_transfer_params is not None and not isinstance(kv_transfer_params, dict):
            raise AgentProtocolError("kv_transfer_params must be an object")

        # vLLM takes router hints as a typed generate() argument, not as part of
        # the opaque connector parameters.
        connector_params = dict(kv_transfer_params or {})
        kv_hint = connector_params.pop("kv_hint", None)
        kv_hints = (
            msgspec.convert(kv_hint, KvHintsEnvelope) if kv_hint is not None else None
        )
        extra_args = (
            {"kv_transfer_params": connector_params} if connector_params else None
        )
        sampling_params = SamplingParams(
            max_tokens=max_tokens,
            temperature=float(temperature),
            ignore_eos=ignore_eos,
            seed=seed,
            extra_args=extra_args,
        )
        prompt = TokensPrompt(prompt_token_ids=list(token_ids))
        generation_start_ns = time.monotonic_ns()
        final = None
        token_timestamps_ns: list[int] = []
        observed_tokens = 0
        async for output in self.engine.generate(
            prompt,
            sampling_params,
            request_id,
            kv_hints=kv_hints,
        ):
            if len(output.outputs) != 1:
                raise AgentProtocolError("generation must return one completion")
            candidate = output.outputs[0]
            candidate_tokens = list(candidate.token_ids)
            if len(candidate_tokens) < observed_tokens:
                raise AgentProtocolError("generation token output regressed")
            received_ns = time.monotonic_ns()
            token_timestamps_ns.extend(
                received_ns for _ in range(len(candidate_tokens) - observed_tokens)
            )
            observed_tokens = len(candidate_tokens)
            final = output
        if final is None or len(final.outputs) != 1:
            raise AgentProtocolError("generation produced no final output")
        candidate = final.outputs[0]
        return {
            "ok": True,
            "request_id": request_id,
            "input": {"text": input_text, "token_ids": list(token_ids)},
            "output": {
                "text": candidate.text,
                "token_ids": list(candidate.token_ids),
            },
            "finish_reason": candidate.finish_reason,
            "token_timestamps_ns": token_timestamps_ns,
            "generation_start_ns": generation_start_ns,
        }


async def _handle_connection(
    reader: asyncio.StreamReader,
    writer: asyncio.StreamWriter,
    agent: WorkerAgent,
) -> None:
    try:
        line = await reader.readline()
        if not line:
            raise AgentProtocolError("request line is empty")
        request = parse_request(line.decode("utf-8"))
        try:
            response = await agent.handle(request)
        except Exception as error:
            response = {
                "ok": False,
                "request_id": request.get("request_id"),
                "error": str(error),
            }
        writer.write(
            (json.dumps(response, ensure_ascii=False, sort_keys=True) + "\n").encode()
        )
        await writer.drain()
    finally:
        writer.close()
        await writer.wait_closed()


async def _serve(args: Any) -> None:
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.v1.engine.async_llm import AsyncLLM

    from benchmarks.kvcrbench.kvcrbench.worker import entrypoint as worker_entrypoint

    worker_entrypoint.install_benchmark_probes()
    worker_entrypoint.install_kvcr_test_fork_bridge(AsyncLLM)
    engine_args = AsyncEngineArgs.from_cli_args(args)
    engine = AsyncLLM.from_engine_args(engine_args)
    agent = WorkerAgent(engine)
    server = await asyncio.start_server(
        lambda reader, writer: _handle_connection(reader, writer, agent),
        args.agent_host,
        args.agent_port,
    )
    try:
        async with server:
            await agent.shutdown_requested.wait()
    finally:
        server.close()
        await server.wait_closed()
        engine.shutdown()


def main() -> None:
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.utils.argparse_utils import FlexibleArgumentParser

    parser = FlexibleArgumentParser(description="KVCRBench mockrouter worker")
    parser.add_argument("--agent-host", default="127.0.0.1")
    parser.add_argument("--agent-port", type=int, required=True)
    parser = AsyncEngineArgs.add_cli_args(parser)
    asyncio.run(_serve(parser.parse_args()))


__all__ = (
    "AgentProtocolError",
    "WorkerAgent",
    "_handle_connection",
    "_serve",
    "main",
    "parse_request",
)


if __name__ == "__main__":
    main()
