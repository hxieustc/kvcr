# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import io
import os
import signal
import subprocess
import sys
import threading
import time
from contextlib import suppress
from pathlib import Path

import pytest

from benchmarks.kvccbench.kvccbench.worker import logging as worker_logging
from benchmarks.kvccbench.kvccbench.worker.logging import (
    WorkerLogCapture,
    start_logged_process,
)


def _printing_command(*lines: str) -> list[str]:
    statements = "; ".join(f"print({line!r}, flush=True)" for line in lines)
    return [sys.executable, "-c", statements]


def _cleanup_process(
    process: subprocess.Popen[bytes], capture: WorkerLogCapture
) -> None:
    _stop_process(process)
    with suppress(RuntimeError):
        capture.close()


def _stop_process(process: subprocess.Popen[bytes]) -> None:
    with suppress(ProcessLookupError):
        os.killpg(process.pid, signal.SIGTERM)
    if process.poll() is None:
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            with suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
            process.wait(timeout=10)
    with suppress(ProcessLookupError):
        os.killpg(process.pid, signal.SIGKILL)
    if process.poll() is None:
        process.wait(timeout=10)


def test_nonverbose_writes_only_to_artifact(tmp_path: Path) -> None:
    stdout = io.StringIO()
    process, capture = start_logged_process(
        _printing_command("first", "second"),
        cwd=tmp_path,
        env=None,
        log_path=tmp_path / "worker-0.log",
        worker_index=0,
        verbose=False,
        stdout=stdout,
    )

    try:
        assert process.wait(timeout=10) == 0
        capture.close()

        assert capture.read_text() == "first\nsecond\n"
        assert stdout.getvalue() == ""
    finally:
        _cleanup_process(process, capture)


def test_start_logged_process_creates_parent_directory(tmp_path: Path) -> None:
    log_path = tmp_path / "missing" / "workers" / "worker-0.log"
    process, capture = start_logged_process(
        _printing_command("worker started"),
        cwd=tmp_path,
        env=None,
        log_path=log_path,
        worker_index=0,
        verbose=False,
    )

    try:
        assert process.wait(timeout=10) == 0
        capture.close()

        assert log_path.read_text() == "worker started\n"
    finally:
        _cleanup_process(process, capture)


def test_verbose_tees_complete_lines_to_artifact_and_stdout(
    tmp_path: Path,
) -> None:
    stdout = io.StringIO()
    process, capture = start_logged_process(
        _printing_command("first", "second"),
        cwd=tmp_path,
        env=None,
        log_path=tmp_path / "worker-0.log",
        worker_index=0,
        verbose=True,
        stdout=stdout,
    )

    try:
        assert process.wait(timeout=10) == 0
        capture.close()

        assert capture.read_text() == "first\nsecond\n"
        assert stdout.getvalue() == "[worker-0] first\n[worker-0] second\n"
    finally:
        _cleanup_process(process, capture)


def test_verbose_workers_serialize_stdout_at_line_granularity(
    tmp_path: Path,
) -> None:
    class YieldingStdout:
        def __init__(self) -> None:
            self.buffer = io.StringIO()

        def write(self, value: str) -> int:
            split = len(value) // 2
            self.buffer.write(value[:split])
            time.sleep(0.0001)
            self.buffer.write(value[split:])
            return len(value)

        def flush(self) -> None:
            pass

        def getvalue(self) -> str:
            return self.buffer.getvalue()

    stdout = YieldingStdout()
    captures = []
    processes = []
    try:
        for worker_index in range(2):
            command = [
                sys.executable,
                "-c",
                "for index in range(50): print(index, flush=True)",
            ]
            process, capture = start_logged_process(
                command,
                cwd=tmp_path,
                env=None,
                log_path=tmp_path / f"worker-{worker_index}.log",
                worker_index=worker_index,
                verbose=True,
                stdout=stdout,
            )
            processes.append(process)
            captures.append(capture)

        assert [process.wait(timeout=10) for process in processes] == [0, 0]
        for capture in captures:
            capture.close()

        lines = stdout.getvalue().splitlines(keepends=True)
        assert len(lines) == 100
        assert all(line.endswith("\n") for line in lines)
        assert all(line.startswith(("[worker-0] ", "[worker-1] ")) for line in lines)
    finally:
        for process, capture in zip(processes, captures):
            _cleanup_process(process, capture)


def test_stdout_failure_is_raised_after_complete_artifact_is_drained(
    tmp_path: Path,
) -> None:
    class BrokenStdout(io.StringIO):
        def write(self, value: str) -> int:
            raise OSError("stdout is unavailable")

    process, capture = start_logged_process(
        _printing_command("first", "second"),
        cwd=tmp_path,
        env=None,
        log_path=tmp_path / "worker-0.log",
        worker_index=0,
        verbose=True,
        stdout=BrokenStdout(),
    )

    try:
        assert process.wait(timeout=10) == 0
        with pytest.raises(RuntimeError, match="worker log forwarding failed"):
            capture.close()

        assert capture.read_text() == "first\nsecond\n"
    finally:
        _cleanup_process(process, capture)


def test_artifact_failure_takes_precedence_over_stdout_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class BrokenStdout(io.StringIO):
        def write(self, value: str) -> int:
            raise OSError("stdout is unavailable")

    class FailingArtifact:
        def __init__(self, stream) -> None:
            self.stream = stream
            self.write_count = 0

        @property
        def closed(self) -> bool:
            return self.stream.closed

        def write(self, value: str) -> int:
            self.write_count += 1
            if self.write_count == 2:
                raise OSError("artifact is unavailable")
            return self.stream.write(value)

        def flush(self) -> None:
            self.stream.flush()

        def close(self) -> None:
            self.stream.close()

    log_path = tmp_path / "worker-0.log"
    real_open = Path.open

    def failing_open(path: Path, *args, **kwargs):
        stream = real_open(path, *args, **kwargs)
        if path == log_path:
            return FailingArtifact(stream)
        return stream

    monkeypatch.setattr(Path, "open", failing_open)
    process, capture = start_logged_process(
        _printing_command("first", "second"),
        cwd=tmp_path,
        env=None,
        log_path=log_path,
        worker_index=0,
        verbose=True,
        stdout=BrokenStdout(),
    )

    try:
        assert process.wait(timeout=10) == 0
        with pytest.raises(RuntimeError, match="worker log cleanup failed") as exc_info:
            capture.close()

        assert "stdout forwarding also failed" in str(exc_info.value)
        assert isinstance(exc_info.value.__cause__, OSError)
        assert "artifact is unavailable" in str(exc_info.value.__cause__)
    finally:
        _cleanup_process(process, capture)


def test_verbose_replaces_invalid_utf8_without_truncating_artifact(
    tmp_path: Path,
) -> None:
    command = [
        sys.executable,
        "-c",
        "import os; os.write(1, b'first\\n\\xff\\nlast\\n')",
    ]
    captures = []
    processes = []
    try:
        for verbose in (False, True):
            process, capture = start_logged_process(
                command,
                cwd=tmp_path,
                env=None,
                log_path=tmp_path / f"worker-{verbose}.log",
                worker_index=int(verbose),
                verbose=verbose,
                stdout=io.StringIO(),
            )
            processes.append(process)
            captures.append(capture)

        assert [process.wait(timeout=10) for process in processes] == [0, 0]
        for capture in captures:
            capture.close()
        assert [capture.read_text() for capture in captures] == [
            "first\n\ufffd\nlast\n",
            "first\n\ufffd\nlast\n",
        ]
        assert [capture.log_path.read_bytes() for capture in captures] == [
            b"first\n\xff\nlast\n",
            b"first\n\xff\nlast\n",
        ]
    finally:
        for process, capture in zip(processes, captures):
            _cleanup_process(process, capture)


def test_thread_start_failure_closes_files_and_reaps_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    log_path = tmp_path / "worker-0.log"
    opened_artifacts = []
    spawned_processes = []
    killed_groups = []
    real_open = Path.open
    real_popen = worker_logging.subprocess.Popen
    real_killpg = os.killpg

    def tracking_open(path: Path, *args, **kwargs):
        stream = real_open(path, *args, **kwargs)
        if path == log_path:
            opened_artifacts.append(stream)
        return stream

    def tracking_popen(*args, **kwargs):
        process = real_popen(*args, **kwargs)
        spawned_processes.append(process)
        return process

    def tracking_killpg(process_group: int, sig: signal.Signals) -> None:
        killed_groups.append((process_group, sig))
        real_killpg(process_group, sig)

    def fail_thread_start(thread: object) -> None:
        raise RuntimeError("thread start failed")

    monkeypatch.setattr(Path, "open", tracking_open)
    monkeypatch.setattr(worker_logging.subprocess, "Popen", tracking_popen)
    monkeypatch.setattr(os, "killpg", tracking_killpg)
    monkeypatch.setattr(threading.Thread, "start", fail_thread_start)

    try:
        with pytest.raises(RuntimeError, match="thread start failed"):
            start_logged_process(
                [sys.executable, "-c", "import time; time.sleep(60)"],
                cwd=tmp_path,
                env=None,
                log_path=log_path,
                worker_index=0,
                verbose=True,
                stdout=io.StringIO(),
            )

        assert len(spawned_processes) == 1
        assert spawned_processes[0].poll() is not None
        assert spawned_processes[0].wait(timeout=10) < 0
        assert opened_artifacts[0].closed
        assert (spawned_processes[0].pid, signal.SIGTERM) in killed_groups
    finally:
        for process in spawned_processes:
            _stop_process(process)


def test_thread_start_keyboard_interrupt_cleans_up_and_propagates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spawned_processes = []
    opened_artifacts = []
    log_path = tmp_path / "worker-0.log"
    real_open = Path.open
    real_popen = worker_logging.subprocess.Popen

    def tracking_open(path: Path, *args, **kwargs):
        stream = real_open(path, *args, **kwargs)
        if path == log_path:
            opened_artifacts.append(stream)
        return stream

    def tracking_popen(*args, **kwargs):
        process = real_popen(*args, **kwargs)
        spawned_processes.append(process)
        return process

    def interrupt_thread_start(thread: object) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(Path, "open", tracking_open)
    monkeypatch.setattr(worker_logging.subprocess, "Popen", tracking_popen)
    monkeypatch.setattr(threading.Thread, "start", interrupt_thread_start)

    try:
        with pytest.raises(KeyboardInterrupt):
            start_logged_process(
                [sys.executable, "-c", "import time; time.sleep(60)"],
                cwd=tmp_path,
                env=None,
                log_path=log_path,
                worker_index=0,
                verbose=True,
                stdout=io.StringIO(),
            )

        assert spawned_processes[0].poll() is not None
        assert spawned_processes[0].wait(timeout=10) < 0
        assert spawned_processes[0].stdout is not None
        assert spawned_processes[0].stdout.closed
        assert opened_artifacts[0].closed
    finally:
        for process in spawned_processes:
            _stop_process(process)


def test_keyboard_interrupt_after_real_thread_start_releases_reader(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stdout = io.StringIO()
    spawned_processes = []
    started_threads = []
    opened_artifacts = []
    log_path = tmp_path / "worker-0.log"
    real_open = Path.open
    real_popen = worker_logging.subprocess.Popen
    real_thread_start = threading.Thread.start

    def tracking_open(path: Path, *args, **kwargs):
        stream = real_open(path, *args, **kwargs)
        if path == log_path:
            opened_artifacts.append(stream)
        return stream

    def tracking_popen(*args, **kwargs):
        process = real_popen(*args, **kwargs)
        spawned_processes.append(process)
        return process

    def interrupt_after_start(thread: threading.Thread) -> None:
        started_threads.append(thread)
        real_thread_start(thread)
        assert thread.is_alive()
        capture = thread._target.__self__  # type: ignore[attr-defined]
        assert capture._reader_waiting.wait(timeout=10)
        assert not capture._start_gate.is_set()
        raise KeyboardInterrupt

    monkeypatch.setattr(Path, "open", tracking_open)
    monkeypatch.setattr(worker_logging.subprocess, "Popen", tracking_popen)
    monkeypatch.setattr(threading.Thread, "start", interrupt_after_start)

    try:
        with pytest.raises(KeyboardInterrupt):
            start_logged_process(
                [
                    sys.executable,
                    "-c",
                    "import time; print('hidden', flush=True); time.sleep(60)",
                ],
                cwd=tmp_path,
                env=None,
                log_path=log_path,
                worker_index=0,
                verbose=True,
                stdout=stdout,
            )

        assert len(started_threads) == 1
        assert not started_threads[0].is_alive()
        assert stdout.getvalue() == ""
        assert spawned_processes[0].poll() is not None
        assert spawned_processes[0].wait(timeout=10) < 0
        assert spawned_processes[0].stdout is not None
        assert spawned_processes[0].stdout.closed
        assert opened_artifacts[0].closed
    finally:
        for process in spawned_processes:
            _stop_process(process)


def test_startup_and_cleanup_failures_are_both_preserved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_cleanup = worker_logging._cleanup_failed_start

    def fail_thread_start(thread: object) -> None:
        raise RuntimeError("thread start failed")

    def report_cleanup_failure(process, artifact, capture):
        assert real_cleanup(process, artifact, capture) is None
        return OSError("cleanup failed")

    monkeypatch.setattr(threading.Thread, "start", fail_thread_start)
    monkeypatch.setattr(worker_logging, "_cleanup_failed_start", report_cleanup_failure)

    with pytest.raises(RuntimeError, match="thread start failed") as exc_info:
        start_logged_process(
            [sys.executable, "-c", "import time; time.sleep(60)"],
            cwd=tmp_path,
            env=None,
            log_path=tmp_path / "worker-0.log",
            worker_index=0,
            verbose=True,
            stdout=io.StringIO(),
        )

    assert "cleanup failed" in str(exc_info.value)
    assert isinstance(exc_info.value.__cause__, OSError)


def test_verbose_preserves_unterminated_tail_and_adds_stdout_newline(
    tmp_path: Path,
) -> None:
    stdout = io.StringIO()
    process, capture = start_logged_process(
        [sys.executable, "-c", "import os; os.write(1, b'tail')"],
        cwd=tmp_path,
        env=None,
        log_path=tmp_path / "worker-0.log",
        worker_index=0,
        verbose=True,
        stdout=stdout,
    )

    try:
        assert process.wait(timeout=10) == 0
        capture.close()
        assert capture.log_path.read_bytes() == b"tail"
        assert stdout.getvalue() == "[worker-0] tail\n"
    finally:
        _cleanup_process(process, capture)


def test_close_does_not_signal_reaped_leaders_process_group(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(worker_logging, "_THREAD_JOIN_TIMEOUT_SECONDS", 0.5)
    pid_path = tmp_path / "descendant.pid"
    descendant_code = "import time; time.sleep(60)"
    leader_code = (
        "import pathlib, subprocess, sys; "
        f"child = subprocess.Popen([sys.executable, '-c', {descendant_code!r}]); "
        f"pathlib.Path({str(pid_path)!r}).write_text(str(child.pid)); "
        "print('leader', flush=True)"
    )
    process, capture = start_logged_process(
        [sys.executable, "-c", leader_code],
        cwd=tmp_path,
        env=None,
        log_path=tmp_path / "worker-0.log",
        worker_index=0,
        verbose=True,
        stdout=io.StringIO(),
    )

    descendant_pid = None
    try:
        assert process.wait(timeout=10) == 0
        deadline = time.monotonic() + 10
        while not pid_path.exists():
            assert time.monotonic() < deadline
            time.sleep(0.01)
        descendant_pid = int(pid_path.read_text())

        def fail_killpg(process_group: int, sig: int) -> None:
            raise AssertionError("capture.close must not signal process groups")

        monkeypatch.setattr(os, "killpg", fail_killpg)

        started = time.monotonic()
        capture.close()
        elapsed = time.monotonic() - started

        assert elapsed < 2
        assert capture._thread is not None
        assert not capture._thread.is_alive()
        assert capture._artifact.closed
        assert capture.log_path.read_bytes() == b"leader\n"
    finally:
        with suppress(RuntimeError):
            capture.close()
        if descendant_pid is not None:
            with suppress(ProcessLookupError):
                os.kill(descendant_pid, signal.SIGKILL)


def test_close_stops_reader_without_terminating_live_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(worker_logging, "_THREAD_JOIN_TIMEOUT_SECONDS", 0.5)
    process, capture = start_logged_process(
        [
            sys.executable,
            "-c",
            "import time; print('first', flush=True); time.sleep(60)",
        ],
        cwd=tmp_path,
        env=None,
        log_path=tmp_path / "worker-0.log",
        worker_index=0,
        verbose=True,
        stdout=io.StringIO(),
    )

    try:
        deadline = time.monotonic() + 10
        while capture.read_text() != "first\n":
            assert time.monotonic() < deadline
            time.sleep(0.01)

        capture.close()

        assert process.poll() is None
        assert capture._thread is not None
        assert not capture._thread.is_alive()
        assert capture._artifact.closed
        assert capture.read_text() == "first\n"
    finally:
        _cleanup_process(process, capture)


def test_close_keeps_artifact_open_until_unstoppable_reader_exits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class BlockingStream:
        def fileno(self) -> int:
            return 123

        def close(self) -> None:
            pass

    class BlockingSelect:
        def __init__(self) -> None:
            self.entered = threading.Event()
            self.release = threading.Event()

        def __call__(self, readers, writers, errors, timeout):
            self.entered.set()
            self.release.wait()
            return (), (), ()

    monkeypatch.setattr(worker_logging, "_THREAD_JOIN_TIMEOUT_SECONDS", 0.01)
    blocking_select = BlockingSelect()
    monkeypatch.setattr(worker_logging.select, "select", blocking_select)
    artifact = io.BytesIO()
    stream = BlockingStream()
    capture = WorkerLogCapture(
        tmp_path / "worker-0.log",
        artifact,
        worker_index=0,
        process_stdout=stream,
        stdout=io.StringIO(),
    )
    capture.start()
    try:
        assert blocking_select.entered.wait(timeout=10)

        with pytest.raises(RuntimeError, match="worker log cleanup failed"):
            capture.close()

        assert capture._thread is not None
        assert capture._thread.is_alive()
        assert not artifact.closed
    finally:
        blocking_select.release.set()
        assert capture._thread is not None
        capture._thread.join(timeout=10)

    assert not capture._thread.is_alive()
    assert artifact.closed


def test_write_stdout_line_flushes_complete_line() -> None:
    stdout = io.StringIO()

    worker_logging.write_stdout_line(stdout, "[kvccbench] ready\n")

    assert stdout.getvalue() == "[kvccbench] ready\n"
