# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import os
import select
import signal
import subprocess
import sys
import threading
from contextlib import suppress
from pathlib import Path
from typing import BinaryIO, TextIO

_STDOUT_LOCK = threading.Lock()
_THREAD_JOIN_TIMEOUT_SECONDS = 10.0
_PIPE_POLL_INTERVAL_SECONDS = 0.1
_PIPE_READ_SIZE = 64 * 1024


def write_stdout_line(stdout: TextIO, line: str) -> None:
    with _STDOUT_LOCK:
        stdout.write(line)
        stdout.flush()


class WorkerLogCapture:
    def __init__(
        self,
        log_path: Path,
        artifact: BinaryIO,
        *,
        worker_index: int,
        process_stdout: BinaryIO | None,
        stdout: TextIO | None,
    ) -> None:
        self.log_path = log_path
        self._artifact = artifact
        self._file_lock = threading.Lock()
        self._worker_index = worker_index
        self._process_stdout = process_stdout
        self._stdout = stdout
        self._forwarding_error: BaseException | None = None
        self._thread_error: BaseException | None = None
        self._stop = threading.Event()
        self._start_gate = threading.Event()
        self._reader_waiting = threading.Event()
        self._close_artifact_when_done = False
        self._thread: threading.Thread | None = None
        if process_stdout is not None:
            self._thread = threading.Thread(
                target=self._forward,
                name=f"kvccbench-worker-{worker_index}-log",
                daemon=True,
            )

    def start(self) -> None:
        if self._thread is not None:
            self._thread.start()
            self._start_gate.set()

    def _forward(self) -> None:
        assert self._process_stdout is not None
        pipe = self._process_stdout
        buffered = bytearray()
        try:
            self._reader_waiting.set()
            self._start_gate.wait()
            file_descriptor = pipe.fileno()
            while True:
                poll_interval = (
                    0.0 if self._stop.is_set() else _PIPE_POLL_INTERVAL_SECONDS
                )
                try:
                    readable, _, _ = select.select(
                        (file_descriptor,),
                        (),
                        (),
                        poll_interval,
                    )
                except (OSError, ValueError):
                    if self._stop.is_set():
                        break
                    raise
                if not readable:
                    if self._stop.is_set():
                        break
                    continue
                try:
                    chunk = os.read(file_descriptor, _PIPE_READ_SIZE)
                except InterruptedError:
                    continue
                if not chunk:
                    break
                buffered.extend(chunk)
                self._write_complete_lines(buffered)
            if buffered:
                self._write_line(bytes(buffered))
        except Exception as error:
            self._thread_error = error
        finally:
            try:
                pipe.close()
            except Exception as error:
                if self._thread_error is None:
                    self._thread_error = error
            if self._close_artifact_when_done:
                try:
                    with self._file_lock:
                        self._artifact.close()
                except Exception as error:
                    if self._thread_error is None:
                        self._thread_error = error

    def _write_complete_lines(self, buffered: bytearray) -> None:
        while (newline_index := buffered.find(b"\n")) >= 0:
            line = bytes(buffered[: newline_index + 1])
            del buffered[: newline_index + 1]
            self._write_line(line)

    def _write_line(self, line: bytes) -> None:
        with self._file_lock:
            self._artifact.write(line)
            self._artifact.flush()
        if self._stdout is None or self._forwarding_error is not None:
            return
        rendered_line = line.decode("utf-8", errors="replace")
        if not rendered_line.endswith("\n"):
            rendered_line = f"{rendered_line}\n"
        try:
            write_stdout_line(
                self._stdout,
                f"[worker-{self._worker_index}] {rendered_line}",
            )
        except Exception as error:
            self._forwarding_error = error

    def read_text(self) -> str:
        with self._file_lock:
            if not self._artifact.closed:
                self._artifact.flush()
            return self.log_path.read_text(encoding="utf-8", errors="replace")

    def close(self) -> None:
        cleanup_error: BaseException | None = None
        reader_stopped = True
        if self._thread is not None:
            self._close_artifact_when_done = True
            self._stop.set()
            try:
                self._thread.join(timeout=_THREAD_JOIN_TIMEOUT_SECONDS)
            except Exception as error:
                cleanup_error = error
            if self._thread.is_alive():
                reader_stopped = False
                if cleanup_error is None:
                    cleanup_error = TimeoutError(
                        f"worker-{self._worker_index} log thread did not stop"
                    )
            if reader_stopped and self._thread_error is not None:
                cleanup_error = self._thread_error

        if reader_stopped and not self._artifact.closed:
            try:
                self._artifact.close()
            except Exception as error:
                if cleanup_error is None:
                    cleanup_error = error

        if cleanup_error is not None:
            forwarding_context = ""
            if self._forwarding_error is not None:
                forwarding_context = (
                    f"; stdout forwarding also failed: {self._forwarding_error!r}"
                )
            raise RuntimeError(
                f"worker log cleanup failed for worker-{self._worker_index}"
                f"{forwarding_context}"
            ) from cleanup_error
        if self._forwarding_error is not None:
            raise RuntimeError(
                f"worker log forwarding failed for worker-{self._worker_index}"
            ) from self._forwarding_error

    def _prepare_failed_start(self) -> None:
        self._stdout = None
        self._stop.set()
        if self._thread is not None and self._thread.ident is not None:
            self._close_artifact_when_done = True
        self._start_gate.set()

    def _join_failed_start_reader(self) -> BaseException | None:
        if self._thread is None or self._thread.ident is None:
            return None
        try:
            self._thread.join(timeout=_THREAD_JOIN_TIMEOUT_SECONDS)
        except BaseException as error:
            return error
        if self._thread.is_alive():
            return TimeoutError(
                f"worker-{self._worker_index} startup reader did not stop"
            )
        return self._thread_error

    def _reader_is_alive(self) -> bool:
        return self._thread is not None and self._thread.is_alive()


def start_logged_process(
    command: list[str],
    *,
    cwd: Path,
    env: dict[str, str] | None,
    log_path: Path,
    worker_index: int,
    verbose: bool,
    stdout: TextIO | None = None,
) -> tuple[subprocess.Popen[bytes], WorkerLogCapture]:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    artifact = log_path.open("wb")
    output_target: int | BinaryIO = subprocess.PIPE if verbose else artifact
    process: subprocess.Popen[bytes] | None = None
    capture: WorkerLogCapture | None = None
    try:
        process = subprocess.Popen(
            command,
            cwd=cwd,
            env=env,
            stdout=output_target,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            text=False,
            bufsize=0 if verbose else -1,
        )
        capture = WorkerLogCapture(
            log_path,
            artifact,
            worker_index=worker_index,
            process_stdout=process.stdout if verbose else None,
            stdout=(sys.stdout if stdout is None else stdout) if verbose else None,
        )
        capture.start()
    except BaseException as error:
        cleanup_error = _cleanup_failed_start(process, artifact, capture)
        if cleanup_error is not None:
            raise RuntimeError(
                f"worker log startup failed for worker-{worker_index}: "
                f"{error!r}; cleanup failed: {cleanup_error!r}"
            ) from cleanup_error
        raise
    assert process is not None
    assert capture is not None
    return process, capture


def _cleanup_failed_start(
    process: subprocess.Popen[bytes] | None,
    artifact: BinaryIO,
    capture: WorkerLogCapture | None,
) -> BaseException | None:
    cleanup_error: BaseException | None = None
    if capture is not None:
        capture._prepare_failed_start()
    if process is not None:
        try:
            _terminate_process_group(process)
        except BaseException as error:
            cleanup_error = error
    if capture is not None:
        reader_error = capture._join_failed_start_reader()
        if cleanup_error is None:
            cleanup_error = reader_error
    reader_alive = capture is not None and capture._reader_is_alive()
    if process is not None and process.stdout is not None and not reader_alive:
        try:
            process.stdout.close()
        except BaseException as error:
            if cleanup_error is None:
                cleanup_error = error
    if not reader_alive and not artifact.closed:
        try:
            artifact.close()
        except BaseException as error:
            if cleanup_error is None:
                cleanup_error = error
    return cleanup_error


def _terminate_process_group(process: subprocess.Popen[bytes]) -> None:
    process_group = process.pid
    with suppress(ProcessLookupError):
        os.killpg(process_group, signal.SIGTERM)

    if process.poll() is None:
        with suppress(subprocess.TimeoutExpired):
            process.wait(timeout=_THREAD_JOIN_TIMEOUT_SECONDS)

    if _process_group_exists(process_group):
        with suppress(ProcessLookupError):
            os.killpg(process_group, signal.SIGKILL)

    if process.poll() is None:
        process.wait(timeout=_THREAD_JOIN_TIMEOUT_SECONDS)


def _process_group_exists(process_group: int) -> bool:
    try:
        os.killpg(process_group, 0)
    except ProcessLookupError:
        return False
    return True
