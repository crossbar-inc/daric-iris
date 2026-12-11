"""QProcess client for the bundled worker (r3 §16.3). Protocol handling only — no processing logic lives here."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from PySide6.QtCore import QObject, QProcess, QProcessEnvironment, QTimer, Signal

from iris_core import protocol

CANCEL_GRACE_MS = 10_000  # r3 §17.3: terminate a stalled worker after a grace period


def worker_program() -> tuple[str, list[str]]:
    """In a frozen build the worker is the bundled iris-cli.exe next to the GUI executable, never ``python``."""
    if getattr(sys, "frozen", False):
        return str(Path(sys.executable).with_name("iris-cli.exe")), []
    return sys.executable, ["-m", "iris_cli"]


class WorkerClient(QObject):
    event = Signal(dict)
    finished = Signal(int, str)  # exit code, "normal" | "crashed" | "killed"
    stderr_text = Signal(str)

    def __init__(self, parent: QObject | None = None):
        super().__init__(parent)
        self._proc: QProcess | None = None
        self._buf = b""
        self._killed = False
        self._grace = QTimer(self)
        self._grace.setSingleShot(True)
        self._grace.timeout.connect(self._kill)

    @property
    def running(self) -> bool:
        return self._proc is not None and self._proc.state() != QProcess.ProcessState.NotRunning

    def start(self, job: dict, job_dir: Path) -> None:
        if self.running:
            raise RuntimeError("a job is already running (one job at a time in V1)")
        protocol.validate_job(job)
        job_dir.mkdir(parents=True, exist_ok=True)
        job_path = job_dir / f"job_{job['job_id']}.json"
        job_path.write_text(json.dumps(job, indent=1), encoding="utf-8")
        program, prefix = worker_program()
        proc = QProcess(self)
        proc.setProgram(program)
        proc.setArguments([*prefix, "worker", "--job", str(job_path)])
        env = QProcessEnvironment.systemEnvironment()
        if getattr(sys, "frozen", False):
            # A frozen parent must not leak its bootloader state into the frozen child (PyInstaller >= 6.10).
            env.insert("PYINSTALLER_RESET_ENVIRONMENT", "1")
        env.insert("PYTHONIOENCODING", "utf-8")
        proc.setProcessEnvironment(env)
        proc.readyReadStandardOutput.connect(self._on_stdout)
        proc.readyReadStandardError.connect(self._on_stderr)
        proc.finished.connect(self._on_finished)
        proc.errorOccurred.connect(self._on_error)
        self._buf = b""
        self._killed = False
        self._proc = proc
        proc.start()

    def cancel(self) -> None:
        if not self.running:
            return
        self._proc.write(b'{"command": "cancel"}\n')
        self._grace.start(CANCEL_GRACE_MS)

    def stop(self, wait_ms: int = 3000) -> None:
        """Terminate a running worker now and wait for it to exit (e.g. the window is closing)."""
        if self.running:
            self._killed = True
            self._proc.kill()
            self._proc.waitForFinished(wait_ms)

    def _kill(self) -> None:
        if self.running:
            self._killed = True
            self._proc.kill()

    def _on_stdout(self) -> None:
        self._buf += bytes(self._proc.readAllStandardOutput())
        *lines, self._buf = self._buf.split(b"\n")
        for raw in lines:
            ev = protocol.decode_event(raw.decode("utf-8", errors="replace"))
            if ev is not None:
                self.event.emit(ev)

    def _on_stderr(self) -> None:
        text = bytes(self._proc.readAllStandardError()).decode("utf-8", errors="replace")
        if text.strip():
            self.stderr_text.emit(text)

    def _on_finished(self, code: int, status: QProcess.ExitStatus) -> None:
        self._grace.stop()
        self._on_stdout()
        if self._buf.strip():
            ev = protocol.decode_event(self._buf.decode("utf-8", errors="replace"))
            if ev is not None:
                self.event.emit(ev)
            self._buf = b""
        kind = "killed" if self._killed else ("crashed" if status == QProcess.ExitStatus.CrashExit else "normal")
        self._proc = None
        self.finished.emit(int(code), kind)

    def _on_error(self, err: QProcess.ProcessError) -> None:
        if err == QProcess.ProcessError.FailedToStart:
            self._grace.stop()
            self._proc = None
            self.finished.emit(-1, "failed_to_start")
