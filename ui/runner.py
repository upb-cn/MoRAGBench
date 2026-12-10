"""Launch client/main.py in the background and watch it.

The job lives in a process-wide registry (st.cache_resource), so a browser
refresh does not lose a running benchmark. Live progress comes from the
phone's /status endpoint, the same one client/utils/log.py polls.
"""

from __future__ import annotations

import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import requests


def _http_base(client_dir: Path) -> str:
    env = client_dir / ".env"
    if env.exists():
        for line in env.read_text(encoding="utf-8").splitlines():
            if line.strip().startswith("HTTP_BASE="):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    return "http://127.0.0.1:18080"


def adb_devices() -> tuple[list[str], str | None]:
    """Return (serials, error message)."""
    if not shutil.which("adb"):
        return [], "adb not found on PATH"
    try:
        out = subprocess.run(["adb", "devices"], capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.TimeoutExpired) as e:
        return [], str(e)
    serials = [l.split()[0] for l in out.splitlines()[1:] if l.strip().endswith("device")]
    return serials, None if serials else "no device connected (check USB debugging)"


@dataclass
class Job:
    config_path: Path
    output_path: Path
    device: str
    cmd: list[str]
    started: float = field(default_factory=time.time)
    proc: subprocess.Popen | None = None
    log: list[str] = field(default_factory=list)
    finished: float | None = None
    stopped: bool = False  # True when ended with the Stop button

    @property
    def running(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    @property
    def returncode(self) -> int | None:
        return None if self.proc is None else self.proc.poll()


class Runner:
    def __init__(self, client_dir: Path):
        self.client_dir = client_dir
        self.http_base = _http_base(client_dir)
        self.jobs: list[Job] = []
        self._lock = threading.Lock()

    @property
    def current(self) -> Job | None:
        return self.jobs[-1] if self.jobs else None

    def start(self, config_path: Path, output_path: Path, device: str, resume: bool = False,
              hf_token: str | None = None) -> Job:
        if self.current and self.current.running:
            raise RuntimeError("A benchmark is already running.")
        cmd = [sys.executable, "-u", "main.py", "--config", str(config_path),
               "--device", device, "--output_path", str(output_path)]
        if resume:
            cmd.append("--resume")
        job = Job(config_path, output_path, device, cmd)
        env = os.environ | {"PYTHONIOENCODING": "utf-8", "TERM": "dumb", "COLUMNS": "120"}
        if hf_token:
            # Passed as an environment variable, never as an argument or config value:
            # huggingface_hub / datasets read HF_TOKEN when no token is given, so it
            # never reaches config.json, the command line or the log.
            env["HF_TOKEN"] = hf_token
        # Own process group, so Stop can end main.py together with the adb
        # push / pull processes it started.
        group = ({"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt"
                 else {"start_new_session": True})
        job.proc = subprocess.Popen(
            cmd, cwd=self.client_dir, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace", bufsize=1, env=env, **group,
        )
        threading.Thread(target=self._pump, args=(job,), daemon=True).start()
        with self._lock:
            self.jobs.append(job)
        return job

    def _pump(self, job: Job):
        assert job.proc and job.proc.stdout
        for line in job.proc.stdout:
            job.log.append(line.rstrip("\n"))
            if len(job.log) > 5000:
                del job.log[:1000]
        job.proc.wait()
        job.finished = time.time()

    def stop(self) -> list[str]:
        """Stop main.py, everything it started on the laptop, and the app on the phone.
        Returns messages describing what was done."""
        job = self.current
        if not (job and job.running):
            return []
        job.stopped = True
        msgs = []
        pid = job.proc.pid
        try:
            if os.name == "nt":
                # /T ends the whole process tree (main.py and its adb children)
                subprocess.run(["taskkill", "/T", "/F", "/PID", str(pid)],
                               capture_output=True, timeout=15)
            else:
                os.killpg(os.getpgid(pid), signal.SIGTERM)
                try:
                    job.proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    os.killpg(os.getpgid(pid), signal.SIGKILL)
            msgs.append("Stopped main.py and the adb processes it started.")
        except (OSError, subprocess.SubprocessError) as e:
            job.proc.kill()
            msgs.append(f"Stopped main.py (could not stop its child processes: {e}).")

        # The benchmark keeps running on the phone unless the app is stopped too.
        try:
            if str(self.client_dir) not in sys.path:
                sys.path.insert(0, str(self.client_dir))
            from helpers import stop_service  # reads client/.env
            stop_service(job.device)
            msgs.append("Stopped the benchmark app on the phone.")
        except Exception as e:  # missing .env, adb error, ...
            msgs.append(f"Could not stop the app on the phone ({e}); it may still be running.")
        return msgs

    def status(self) -> dict | None:
        try:
            r = requests.get(f"{self.http_base}/status", timeout=2)
            r.raise_for_status()
            return r.json()
        except (requests.RequestException, ValueError):
            return None


def progress_from_status(st: dict) -> dict:
    """Reduce a /status payload to what the UI shows (same fields as log.py)."""
    out = {"state": st.get("overallState"), "phase": st.get("currentPhase"), "error": st.get("lastError")}
    if "task" in st and st["task"]:
        idx, ev = st["task"].get("indexProgress", {}), st["task"].get("evaluationProgress", {})
        out |= {
            "index": (idx.get("documentsProcessed"), idx.get("documentsTotal"), "documents"),
            "eval": (ev.get("questionsProcessed"), ev.get("questionsTotal"), "questions"),
            "index_state": idx.get("state"), "index_source": idx.get("source"),
            "chunks": idx.get("chunksProcessed"),
        }
    elif "dataset" in st and st["dataset"]:
        idx, ev = st["dataset"].get("indexProgress", {}), st["dataset"].get("evaluationProgress", {})
        out |= {
            "index": (idx.get("vectorsProcessed"), idx.get("trainTotal"), "vectors"),
            "eval": (ev.get("vectorsProcessed"), ev.get("testTotal"), "queries"),
            "index_state": idx.get("state"), "index_source": idx.get("source"),
        }
    return out
