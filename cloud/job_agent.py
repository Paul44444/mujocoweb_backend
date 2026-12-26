"""Job agent that runs inside a rented RunPod GPU pod.

The website's broker (Vercel functions in the mujocoweb repo) creates a pod
from the official Isaac Lab image, clones this repository and starts this file.
The agent then

* runs the same ``isaac_training_worker.py`` the home PC uses,
* serves progress, log tail and checkpoints on port 8000 (RunPod HTTP proxy),
  but only to callers that send the per-job token,
* enforces a hard runtime limit and terminates its own pod when the job has
  finished, failed, was cancelled or ran out of time, so a forgotten job
  cannot keep spending money.

Only the Python standard library is used, so it runs with Isaac Sim's Python.
"""

from __future__ import annotations

import hmac
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

JOB = Path(os.environ.get("JOB_DIRECTORY", "/job"))
CODE = Path(os.environ.get("JOB_CODE_DIRECTORY", str(JOB / "code")))
CODE_REPO = os.environ.get("JOB_CODE_REPO", "Paul44444/mujocoweb_backend")
CODE_REF = os.environ.get("JOB_CODE_REF", "main")
RUN = JOB / "run"
LOG = RUN / "training.log"
TOKEN = os.environ.get("JOB_TOKEN", "")
TASK = os.environ.get("JOB_TASK", "state")
ITERATIONS = int(os.environ.get("JOB_ITERATIONS", "50"))
NUM_ENVS = int(os.environ.get("JOB_NUM_ENVS", "256"))
SEED = int(os.environ.get("JOB_SEED", "123"))
MAX_SECONDS = int(os.environ.get("JOB_MAX_SECONDS", "1200"))
LINGER_SECONDS = int(os.environ.get("JOB_LINGER_SECONDS", "300"))
UPLOAD_URL = os.environ.get("JOB_UPLOAD_URL", "")  # website endpoint that stores checkpoints permanently
ISAACLAB_ROOT = os.environ.get("ISAACLAB_ROOT") or ("/workspace/isaaclab" if Path("/workspace/isaaclab").is_dir() else "/isaaclab")
ISAACLAB_PYTHON = os.environ.get("ISAACLAB_PYTHON") or str(Path(ISAACLAB_ROOT) / "_isaac_sim" / "python.sh")

started_at = time.time()
deadline = started_at + MAX_SECONDS
state = {"phase": "starting", "finished_at": None, "reason": None, "terminate_error": None}
worker: subprocess.Popen | None = None
lock = threading.Lock()
gpu_sample: dict = {}
uploaded: set[str] = set()
upload_state = {"error": None}
upload_lock = threading.Lock()


def read_json(path: Path, fallback):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return fallback


def log_tail(lines: int = 60) -> list[str]:
    try:
        with LOG.open("rb") as handle:
            handle.seek(0, os.SEEK_END)
            size = handle.tell()
            handle.seek(max(0, size - 24000))
            text = handle.read().decode("utf-8", "replace")
    except OSError:
        return []
    return text.splitlines()[-lines:]


def terminate_pod() -> None:
    """Delete this pod via RunPod's API using the pod-scoped key RunPod injects."""
    pod_id = os.environ.get("RUNPOD_POD_ID")
    key = os.environ.get("RUNPOD_API_KEY")
    if not pod_id or not key:
        state["terminate_error"] = "no pod-scoped RunPod key in the container; the website broker terminates it"
        return
    query = {"query": 'mutation { podTerminate(input:{podId:%s}) }' % json.dumps(pod_id)}
    request = urllib.request.Request(
        "https://api.runpod.io/graphql",
        data=json.dumps(query).encode(),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}", "User-Agent": "mujocoweb-job-agent"},
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            body = response.read().decode("utf-8", "replace")
        if '"errors"' in body:
            state["terminate_error"] = body[:300]
    except Exception as exc:  # noqa: BLE001 - reported to the website
        state["terminate_error"] = f"{type(exc).__name__}: {exc}"


def stop_worker(reason: str) -> None:
    with lock:
        if state["reason"] is None:
            state["reason"] = reason
        process = worker
    if process and process.poll() is None:
        process.send_signal(signal.SIGTERM)
        try:
            process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            process.kill()


def sample_gpu() -> None:
    while True:
        try:
            output = subprocess.run(
                ["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=10,
            ).stdout.strip().splitlines()[0]
            name, util, used, total, temp = [part.strip() for part in output.split(",")]
            gpu_sample.update({"name": name, "util": int(util), "memory_used_mb": int(used), "memory_total_mb": int(total), "temperature": int(temp)})
        except Exception:  # noqa: BLE001 - best effort only
            pass
        time.sleep(5)


def upload_checkpoints(final: bool = False) -> None:
    """Send every new, completely written checkpoint to the website, which keeps it after the pod is gone."""
    if not UPLOAD_URL or not TOKEN:
        return
    with upload_lock:
        for path in sorted((RUN / "checkpoints").glob("model_*.pt"), key=lambda p: p.stat().st_mtime):
            if path.name in uploaded or (not final and time.time() - path.stat().st_mtime < 5):
                continue
            separator = "&" if "?" in UPLOAD_URL else "?"
            request = urllib.request.Request(
                f"{UPLOAD_URL}{separator}name={path.name}", data=path.read_bytes(), method="POST",
                headers={"Content-Type": "application/octet-stream", "x-job-token": TOKEN, "User-Agent": "mujocoweb-job-agent"},
            )
            try:
                with urllib.request.urlopen(request, timeout=60) as response:
                    response.read()
                uploaded.add(path.name)
                upload_state["error"] = None
            except Exception as exc:  # noqa: BLE001 - retried on the next pass, reported to the website
                upload_state["error"] = f"{path.name}: {type(exc).__name__}: {exc}"[:300]


def upload_loop() -> None:
    while True:
        time.sleep(15)
        upload_checkpoints()


def fetch_code() -> None:
    """Download the backend code as a GitHub tarball (the image needs no git)."""
    if (CODE / "isaac_training_worker.py").is_file():
        return
    import io
    import tarfile
    url = f"https://codeload.github.com/{CODE_REPO}/tar.gz/{CODE_REF}"
    with urllib.request.urlopen(url, timeout=300) as response:
        data = response.read()
    CODE.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as archive:
        for member in archive.getmembers():
            parts = member.name.split("/", 1)
            if len(parts) < 2 or not parts[1] or member.issym() or member.islnk() or ".." in parts[1].split("/"):
                continue
            member.name = parts[1]
            archive.extract(member, CODE)


def supervise() -> None:
    global worker
    RUN.mkdir(parents=True, exist_ok=True)
    try:
        state["phase"] = "fetching_code"
        fetch_code()
    except Exception as exc:  # noqa: BLE001 - reported to the website
        with LOG.open("ab") as log_file:
            log_file.write(f"[agent] could not download the code: {type(exc).__name__}: {exc}\n".encode())
        state.update(phase="failed", reason="setup", finished_at=time.time())
        time.sleep(LINGER_SECONDS)
        terminate_pod()
        return
    (RUN / "config.json").write_text(json.dumps({"engine": "isaaclab", "name": os.environ.get("JOB_NAME", "Cloud training"), "user": "cloud"}), encoding="utf-8")
    environment = os.environ.copy()
    for secret in ("RUNPOD_API_KEY", "JOB_TOKEN"):
        environment.pop(secret, None)
    environment.update({
        "ISAACLAB_ROOT": ISAACLAB_ROOT,
        "ISAACLAB_PYTHON": ISAACLAB_PYTHON,
        "ACCEPT_EULA": "Y",
        "PRIVACY_CONSENT": "Y",
        "OMNI_KIT_ACCEPT_EULA": "YES",
    })
    command = [
        sys.executable, "-u", str(CODE / "isaac_training_worker.py"),
        "--run-directory", str(RUN),
        "--iterations", str(ITERATIONS),
        "--num-envs", str(NUM_ENVS),
        "--seed", str(SEED),
        "--isaac-task", TASK,
    ]
    with LOG.open("ab", buffering=0) as log_file:
        log_file.write(f"[agent] {time.strftime('%H:%M:%S')} starting: {' '.join(command)}\n".encode())
        with lock:
            worker = subprocess.Popen(command, cwd=str(CODE), env=environment, stdin=subprocess.DEVNULL,
                                      stdout=log_file, stderr=subprocess.STDOUT)
            state["phase"] = "training"
        while worker.poll() is None:
            if time.time() > deadline:
                log_file.write(b"[agent] runtime limit reached, stopping the trainer\n")
                stop_worker("time_limit")
            time.sleep(2)
    final = read_json(RUN / "status.json", {}).get("status")
    with lock:
        if state["reason"] == "cancelled":
            state["phase"] = "cancelled"
        elif state["reason"] == "time_limit":
            state["phase"] = "time_limit"
        else:
            state["phase"] = final if final in {"completed", "failed", "stopped"} else "failed"
        state["finished_at"] = time.time()
    upload_checkpoints(final=True)
    # Leave the result readable for a short while, then free the GPU.
    while time.time() < (state["finished_at"] or 0) + LINGER_SECONDS:
        time.sleep(5)
    terminate_pod()


class Handler(BaseHTTPRequestHandler):
    server_version = "mujocoweb-job-agent"

    def log_message(self, *_args) -> None:  # keep the token out of logs
        return

    def _authorized(self) -> bool:
        supplied = self.headers.get("x-job-token", "")
        return bool(TOKEN) and hmac.compare_digest(supplied, TOKEN)

    def _send(self, code: int, payload) -> None:
        body = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/health":
            return self._send(200, {"ok": True})
        if not self._authorized():
            return self._send(401, {"error": "unauthorized"})
        if self.path.startswith("/status"):
            metrics = read_json(RUN / "metrics.json", {}).get("metrics", [])
            checkpoints = sorted(p.name for p in (RUN / "checkpoints").glob("model_*.pt"))
            return self._send(200, {
                **state,
                "task": TASK, "iterations": ITERATIONS, "num_envs": NUM_ENVS,
                "started_at": started_at, "deadline": deadline, "now": time.time(),
                "linger_seconds": LINGER_SECONDS,
                "status": read_json(RUN / "status.json", {}),
                "metrics": metrics[-300:],
                "checkpoints": checkpoints,
                "gpu": gpu_sample,
                "log_tail": log_tail(),
                "self_terminate": bool(os.environ.get("RUNPOD_API_KEY")),
                "uploaded": sorted(uploaded),
                "upload_error": upload_state["error"],
            })
        if self.path.startswith("/checkpoints/"):
            name = self.path.rsplit("/", 1)[-1]
            path = RUN / "checkpoints" / name
            if not name.startswith("model_") or not name.endswith(".pt") or "/" in name or not path.is_file():
                return self._send(404, {"error": "not found"})
            data = path.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return None
        return self._send(404, {"error": "not found"})

    def do_POST(self) -> None:  # noqa: N802
        if not self._authorized():
            return self._send(401, {"error": "unauthorized"})
        if self.path == "/cancel":
            threading.Thread(target=stop_worker, args=("cancelled",), daemon=True).start()
            return self._send(200, {"ok": True})
        if self.path == "/terminate":
            threading.Thread(target=lambda: (stop_worker("cancelled"), upload_checkpoints(final=True), terminate_pod()), daemon=True).start()
            return self._send(200, {"ok": True})
        return self._send(404, {"error": "not found"})


def main() -> None:
    threading.Thread(target=sample_gpu, daemon=True).start()
    threading.Thread(target=supervise, daemon=True).start()
    threading.Thread(target=upload_loop, daemon=True).start()
    ThreadingHTTPServer(("0.0.0.0", int(os.environ.get("JOB_PORT", "8000"))), Handler).serve_forever()


if __name__ == "__main__":
    main()
