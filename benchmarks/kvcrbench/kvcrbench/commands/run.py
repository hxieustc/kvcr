# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import argparse
import json
import sys

from benchmarks.kvcrbench.kvcrbench.artifacts import RunArtifacts
from benchmarks.kvcrbench.kvcrbench.artifacts.results import (
    finalize_result_artifacts,
)
from benchmarks.kvcrbench.kvcrbench.artifacts.run import (
    fatal_worker_log_lines,
    mark_raw_io_failure,
    write_run_metadata,
)
from benchmarks.kvcrbench.kvcrbench.config import resolve_config
from benchmarks.kvcrbench.kvcrbench.metrics import TransferMetrics
from benchmarks.kvcrbench.kvcrbench.reporting import (
    derive_cache_capacity,
    render_details,
    render_startup,
    render_summary,
)
from benchmarks.kvcrbench.kvcrbench.routers.loader import load_router_class
from benchmarks.kvcrbench.kvcrbench.run import (
    RunEventLifecycle,
    run_benchmark,
)
from benchmarks.kvcrbench.kvcrbench.run.failures import (
    append_summary_failure,
    failure_summary,
)
from benchmarks.kvcrbench.kvcrbench.run.progress import ProgressReporter
from benchmarks.kvcrbench.kvcrbench.run.raw_io import build_raw_io_failure_record
from benchmarks.kvcrbench.kvcrbench.run.scenario import (
    build_scenario_requests,
    validate_scenario_config,
)
from benchmarks.kvcrbench.kvcrbench.worker.hardware import probe_gpu_inventory
from benchmarks.kvcrbench.kvcrbench.worker.registry import build_local_registry


def run(args: argparse.Namespace) -> int:
    try:
        config = resolve_config(
            args.config,
            cli={key: value for key, value in vars(args).items()},
        )
        config = validate_scenario_config(config)
        _validate_functional_run(config)
    except (OSError, ValueError) as error:
        print(f"kvcrbench configuration error: {error}", file=sys.stderr)
        return 2

    if args.dry_run:
        print(json.dumps(config.to_toml_dict(), indent=2, sort_keys=True))
        return 0

    configured_gpu_indices = tuple(
        gpu for worker in config.workers for gpu in worker.gpus
    )
    try:
        hardware = probe_gpu_inventory(configured_gpu_indices)
    except ValueError as error:
        print(f"kvcrbench configuration error: {error}", file=sys.stderr)
        return 2

    artifacts = RunArtifacts.create(config.run.output_dir, config.run.name)
    progress = ProgressReporter(artifacts.run_id)
    lifecycle = RunEventLifecycle(artifacts, progress)
    status = 2
    summary = _failure_summary(config, "run did not complete")
    request_metrics = ()
    transfer_metrics = ()
    verbosity = _verbosity(args)
    try:
        (
            status,
            summary,
            request_metrics,
            transfer_metrics,
        ) = _run_with_artifacts(
            config,
            artifacts,
            hardware,
            configured_gpu_indices,
            progress,
            verbosity,
            lifecycle,
        )
    except KeyboardInterrupt:
        progress.failed("interrupted")
        status = 130
        summary = _failure_summary(config, "interrupted")
        status = _write_failure_artifacts(
            config,
            artifacts,
            progress,
            summary,
            "interrupted",
            status,
        )
    except Exception as error:
        progress.failed(error)
        status = 2
        summary = _failure_summary(config, str(error))
        status = _write_failure_artifacts(
            config,
            artifacts,
            progress,
            summary,
            progress.current_stage,
            status,
        )
    finally:
        lifecycle.finish(status)

    if verbosity >= 2:
        details = render_details(request_metrics, transfer_metrics)
        if details:
            print(f"{details}\n")
    print(render_summary(artifacts.run_dir, summary))
    return status


def _verbosity(args: argparse.Namespace) -> int:
    return min(max(args.verbose, 0), 2)


def _run_with_artifacts(
    config,
    artifacts: RunArtifacts,
    hardware,
    configured_gpu_indices: tuple[int, ...],
    progress: ProgressReporter,
    verbosity: int,
    lifecycle: RunEventLifecycle,
) -> tuple[
    int,
    dict[str, object],
    tuple[object, ...],
    tuple[TransferMetrics, ...],
]:
    hardware_manifest = hardware.to_dict(configured_gpu_indices)
    write_run_metadata(config, artifacts, hardware=hardware_manifest)
    configured_g1_blocks = config.cache.num_gpu_blocks_override
    print(
        render_startup(
            config,
            artifacts.run_dir,
            hardware,
            configured_g1_blocks=configured_g1_blocks,
        )
    )
    print()
    progress.milestone("setup", "run initialized")
    if hardware.warning is not None:
        progress.milestone(
            "setup", f"hardware inventory unavailable: {hardware.warning}"
        )
    summary: dict[str, object]
    status = 2
    requests = ()
    request_metrics = ()
    transfer_metrics = ()
    runner_completed = False
    failure_stage = "workload"
    try:
        requests = _build_requests(config)
        failure_stage = "router_init"
        progress.milestone("setup", f"loading {config.run.router} router")
        router_class = _load_router_class(config.run.router)
        router = router_class(
            config,
            artifacts,
            verbosity=verbosity,
            progress=progress,
        )
        failure_stage = "execute"
        result = run_benchmark(
            config,
            requests=requests,
            artifacts=artifacts,
            router=router,
            progress=progress,
            hardware=hardware_manifest,
            lifecycle=lifecycle,
        )
        runner_completed = True
        summary = result.summary
        status = result.exit_code
        request_metrics = result.request_metrics
        transfer_metrics = result.transfer_metrics
    except KeyboardInterrupt:
        progress.failed("interrupted")
        summary = _failure_summary(config, "interrupted")
        status = 130
    except Exception as error:
        progress.failed(error)
        summary = _failure_summary(config, str(error))
        status = 2

    summary["cache_capacity"] = derive_cache_capacity(
        config,
        transfer_metrics,
        configured_g1_blocks=configured_g1_blocks,
    )

    if not artifacts.raw_io_path.is_file():
        request = requests[0] if len(requests) == 1 else None
        try:
            with artifacts.open_raw_io() as raw_io:
                raw_io.write(
                    build_raw_io_failure_record(
                        config,
                        request,
                        None,
                        failure_stage,
                    )
                )
        except KeyboardInterrupt:
            _append_failure(
                summary,
                "raw I/O artifact: interrupted",
            )
            status = 130
            progress.failed("raw I/O artifact interrupted")
        except Exception as artifact_error:
            _append_failure(
                summary,
                f"raw I/O artifact: {artifact_error}",
            )
            progress.failed(artifact_error)

    fatal_lines = (
        [] if runner_completed else fatal_worker_log_lines(artifacts.workers_dir)
    )
    if fatal_lines:
        correctness = summary.setdefault("correctness", {})
        if isinstance(correctness, dict):
            correctness["passed"] = False
            failures = correctness.setdefault("failures", [])
            if isinstance(failures, list):
                failures.extend(fatal_lines)
        if status == 0:
            status = 2
        try:
            mark_raw_io_failure(artifacts.raw_io_path, "worker_log")
        except KeyboardInterrupt:
            _append_failure(
                summary,
                "raw I/O failure marking: interrupted",
            )
            status = 130
            progress.failed("raw I/O failure marking interrupted")
        except Exception as mark_error:
            _append_failure(
                summary,
                f"raw I/O failure marking: {mark_error}",
            )
            progress.failed(mark_error)
    if progress.current_stage != "artifacts":
        progress.milestone("artifacts", "writing final artifacts")
    finalization = finalize_result_artifacts(
        artifacts,
        summary,
        transfer_metrics,
        progress,
        status,
    )
    status = finalization.status
    return status, summary, request_metrics, transfer_metrics


def _write_failure_artifacts(
    config,
    artifacts: RunArtifacts,
    progress: ProgressReporter,
    summary: dict[str, object],
    failure_stage: str,
    status: int,
) -> int:
    if artifacts.raw_io_path.is_file():
        try:
            mark_raw_io_failure(artifacts.raw_io_path, failure_stage)
        except KeyboardInterrupt:
            _append_failure(
                summary,
                "raw I/O failure marking: interrupted",
            )
            status = 130
            progress.failed("raw I/O failure marking interrupted")
        except Exception as error:
            _append_failure(
                summary,
                f"raw I/O failure marking: {error}",
            )
            if status == 0:
                status = 2
            progress.failed(error)
    else:
        try:
            with artifacts.open_raw_io() as raw_io:
                raw_io.write(
                    build_raw_io_failure_record(
                        config,
                        None,
                        None,
                        failure_stage,
                    )
                )
        except KeyboardInterrupt:
            _append_failure(
                summary,
                "raw I/O artifact: interrupted",
            )
            status = 130
            progress.failed("raw I/O artifact interrupted")
        except Exception as error:
            _append_failure(
                summary,
                f"raw I/O artifact: {error}",
            )
            if status == 0:
                status = 2
            progress.failed(error)
    return finalize_result_artifacts(artifacts, summary, (), progress, status).status


def _append_failure(summary: dict[str, object], message: str) -> None:
    append_summary_failure(summary, message)


def _load_router_class(router: str):
    return load_router_class(router)


def _validate_functional_run(config) -> None:
    if config.run.mode != "local":
        raise ValueError("functional smoke supports local mode only")
    build_local_registry(config)
    workload = config.workload
    if workload.mode != "synthetic":
        raise ValueError("functional smoke supports synthetic workload only")
    if workload.pairing_policy != "all_ordered_pairs":
        raise ValueError("functional run requires all_ordered_pairs")


def _build_requests(config):
    tokenizer = _load_request_tokenizer(config.model.name)
    return build_scenario_requests(
        config,
        token_ids=range(1000, 2000),
        generation_suffix_token_ids=_generation_suffix_token_ids(
            tokenizer,
            config.model.block_size,
        ),
    )


def _load_request_tokenizer(model: str):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(model)


def _generation_suffix_token_ids(tokenizer, block_size: int) -> tuple[int, ...]:
    text = "Question: What is the capital of France? Answer: The capital of France is"
    token_ids = tuple(tokenizer.encode(text, add_special_tokens=False))
    if not token_ids:
        raise ValueError("generation suffix tokenized to an empty sequence")
    repeats = (block_size + len(token_ids) - 1) // len(token_ids)
    return (token_ids * repeats)[-block_size:]


def _failure_summary(config, message: str) -> dict[str, object]:
    return failure_summary(config, message)
