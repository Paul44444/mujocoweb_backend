"""Session agent that runs inside a rented RunPod GPU pod.

The website's broker (Vercel functions in the mujocoweb repo) creates a pod
from the official Isaac Lab image and starts this file. The agent

* downloads this repository and warms Isaac up once (first start of the pod),
* then stays ready and runs one training after another, each with the same
  ``isaac_training_worker.py`` the home PC uses, so a pod rented in the morning
  takes every further training without the long first start,
* serves progress, log tail and checkpoints per run on port 8000 (RunPod HTTP
  proxy), but only to callers that send the per-pod token,
* uploads every checkpoint to the website so it outlives the pod,
* frees its own GPU when nobody uses it: no training and no keep-alive from
  the open website for ``JOB_IDLE_SECONDS``, or at ``JOB_SESSION_UNTIL`` at
  the latest, so a forgotten pod cannot keep spending money.

Only the Python standard library is used, so it runs with Isaac Sim's Python.
"""

from __future__ import annotations

import hmac
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

JOB = Path(os.environ.get("JOB_DIRECTORY", "/job"))
CODE = Path(os.environ.get("JOB_CODE_DIRECTORY", str(JOB / "code")))
CODE_REPO = os.environ.get("JOB_CODE_REPO", "Paul44444/mujocoweb_backend")
CODE_REF = os.environ.get("JOB_CODE_REF", "main")
RUNS = JOB / "runs"
AGENT_LOG = JOB / "agent.log"
TOKEN = os.environ.get("JOB_TOKEN", "")
UPLOAD_URL = os.environ.get("JOB_UPLOAD_URL", "")  # website endpoint that stores checkpoints permanently
IDLE_SECONDS = int(os.environ.get("JOB_IDLE_SECONDS", "1200"))
SESSION_UNTIL = float(os.environ.get("JOB_SESSION_UNTIL", str(time.time() + 3600)))
WARMUP = os.environ.get("JOB_WARMUP", "1") == "1"
ISAACLAB_ROOT = os.environ.get("ISAACLAB_ROOT") or ("/workspace/isaaclab" if Path("/workspace/isaaclab").is_dir() else "/isaaclab")
ISAACLAB_PYTHON = os.environ.get("ISAACLAB_PYTHON") or str(Path(ISAACLAB_ROOT) / "_isaac_sim" / "python.sh")
RUN_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
TASK_ID = re.compile(r"^[a-z][a-z0-9_]{0,47}$")
MAX_BODY = 6_000_000  # a run may bring the new files of its task

started_at = time.time()
lock = threading.Lock()
# Pod phases: setup (code download) · warming (first Isaac start) · ready · training · ending · failed
session = {"phase": "setup", "ready_at": None, "last_activity": time.time(), "error": None, "terminate_error": None,
           "current": None, "ending_reason": None}
runs: dict[str, dict] = {}  # run id -> spec plus phase, reason, queued_at, started_at, finished_at
queue: list[str] = []
worker: subprocess.Popen | None = None
gpu_sample: dict = {}
uploaded: dict[str, set[str]] = {}
kept_uploads: dict[str, set[str]] = {}  # requested checkpoints that are stored
upload_state = {"error": None}
upload_lock = threading.Lock()


def note(text: str) -> None:
    AGENT_LOG.parent.mkdir(parents=True, exist_ok=True)
    with AGENT_LOG.open("a", encoding="utf-8") as handle:
        handle.write(f"[agent] {time.strftime('%H:%M:%S')} {text}\n")


def read_json(path: Path, fallback):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return fallback


def log_tail(path: Path, lines: int = 60) -> list[str]:
    try:
        with path.open("rb") as handle:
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
        session["terminate_error"] = "no pod-scoped RunPod key in the container; the website broker terminates it"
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
            session["terminate_error"] = body[:300]
    except Exception as exc:  # noqa: BLE001 - reported to the website
        session["terminate_error"] = f"{type(exc).__name__}: {exc}"


def kill_group(process: subprocess.Popen) -> None:
    """End everything the worker started: Isaac can ignore a polite stop and would keep the GPU busy."""
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass


def stop_worker(reason: str) -> None:
    with lock:
        current = session["current"]
        if current and runs[current]["reason"] is None:
            runs[current]["reason"] = reason
        process = worker
    if process and process.poll() is None:
        process.send_signal(signal.SIGTERM)
        try:
            process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            pass
        kill_group(process)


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


def curve(directory: Path, points: int, query: dict | None = None) -> list[dict]:
    """The whole curve (or ``from``..``to`` of it), evenly thinned to at most ``points``, without the unused fields."""
    metrics = read_json(directory / "metrics.json", {}).get("metrics", [])
    try:
        low, high = float((query or {}).get("from", 0)), float((query or {}).get("to", "inf"))
    except ValueError:
        low, high = 0, float("inf")
    metrics = [item for item in metrics if low <= item["iteration"] <= high]
    if len(metrics) > points:
        metrics = [metrics[round(index * (len(metrics) - 1) / (points - 1))] for index in range(points)]
    return [{key: item.get(key, 0) for key in ("iteration", "reward_mean", "vf_error_after", "seconds", "fps")} for item in metrics]


def imitation(directory: Path) -> dict | None:
    """Progress and results of learning from demonstrations; None for runs without."""
    losses = read_json(directory / "metrics.json", {}).get("bc_metrics") or []
    if len(losses) > 400:
        losses = [losses[round(index * (len(losses) - 1) / 399)] for index in range(400)]
    result = {"bc_metrics": losses, "bc_validation": read_json(directory / "bc_rollout_validation.json", {}),
              "demo_ppo": read_json(directory / "demo_ppo_status.json", {})}
    return result if any(result.values()) else None


def upload_curve(run_id: str) -> None:
    """Store the finished run's curves on the website, so they outlive this GPU."""
    for name, content in (("metrics.json", curve(RUNS / run_id, 5000)), ("imitation.json", imitation(RUNS / run_id))):
        if UPLOAD_URL and TOKEN and content:
            upload_json(run_id, name, content)


def upload_json(run_id: str, name: str, content) -> None:
    separator = "&" if "?" in UPLOAD_URL else "?"
    request = urllib.request.Request(f"{UPLOAD_URL}{separator}run={urllib.parse.quote(run_id)}&name={name}",
                                     data=json.dumps(content).encode(), method="POST",
                                     headers={"Content-Type": "application/octet-stream", "x-job-token": TOKEN, "User-Agent": "mujocoweb-job-agent"})
    for _ in range(3):
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                response.read()
            return
        except Exception as exc:  # noqa: BLE001 - the website can still ask for it while the GPU is on
            note(f"run {run_id}: {name} upload failed: {type(exc).__name__}: {exc}")
            time.sleep(3)


def requested_checkpoints(run_id: str) -> list[str]:
    """Checkpoints the user asked for with the button; the website keeps all of them."""
    return read_json(RUNS / run_id / "manual_checkpoints.json", [])


def upload_checkpoints(run_id: str, final: bool = False) -> None:
    """Send requested checkpoints, the newest one and an even spread of the earlier ones (the website keeps 40 of these)."""
    if not UPLOAD_URL or not TOKEN:
        return
    with upload_lock:
        done = uploaded.setdefault(run_id, set())
        # model_bc.pt (after imitating demonstrations, before PPO) counts as the start.
        number = lambda name: -1 if name == "model_bc.pt" else int(name[len("model_"):-len(".pt")])  # noqa: E731
        ready = sorted((path for path in (RUNS / run_id / "checkpoints").glob("model_*.pt")
                        if final or time.time() - path.stat().st_mtime >= 5), key=lambda path: number(path.name))
        spacing = runs[run_id]["iterations"] / 40
        kept = kept_uploads.setdefault(run_id, set())
        requested = [name for name in requested_checkpoints(run_id) if name not in kept]
        chosen, numbers = [RUNS / run_id / "checkpoints" / name for name in requested], [number(name) for name in done]
        for path in ready[-1:] + ready[:-1]:  # the newest first: it matters most if the GPU goes away
            if path.name in done or path.name in requested or (path is not ready[-1] and path.name != "model_bc.pt" and any(abs(number(path.name) - other) < spacing for other in numbers)):
                continue
            chosen.append(path)
            numbers.append(number(path.name))
        for index, path in enumerate(chosen):
            runs[run_id]["uploads_left"] = len(chosen) - index
            separator = "&" if "?" in UPLOAD_URL else "?"
            request = urllib.request.Request(
                f"{UPLOAD_URL}{separator}run={urllib.parse.quote(run_id)}&name={path.name}{'&keep=1' if path.name in requested else ''}", data=path.read_bytes(), method="POST",
                headers={"Content-Type": "application/octet-stream", "x-job-token": TOKEN, "User-Agent": "mujocoweb-job-agent"},
            )
            try:
                with urllib.request.urlopen(request, timeout=60) as response:
                    response.read()
                done.add(path.name)
                if path.name in requested:
                    kept.add(path.name)
                upload_state["error"] = None
            except Exception as exc:  # noqa: BLE001 - retried on the next pass, reported to the website
                upload_state["error"] = f"{path.name}: {type(exc).__name__}: {exc}"[:300]
        runs[run_id]["uploads_left"] = 0


def upload_loop() -> None:
    while True:
        for _ in range(15):  # a requested checkpoint goes out at once
            time.sleep(1)
            current = session["current"]
            if current and set(requested_checkpoints(current)) - kept_uploads.get(current, set()):
                break
        current = session["current"]
        if current:
            upload_checkpoints(current)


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


def child_environment() -> dict:
    environment = os.environ.copy()
    for secret in ("RUNPOD_API_KEY", "JOB_TOKEN"):
        environment.pop(secret, None)
    environment.update({
        "ISAACLAB_ROOT": ISAACLAB_ROOT,
        "ISAACLAB_PYTHON": ISAACLAB_PYTHON,
        # Cloth tasks need Isaac Lab 3; the training worker installs it when the first one starts.
        "ISAACLAB3_ROOT": str(JOB / "isaaclab3"),
        "ISAACLAB3_INSTALL": "1",
        "ACCEPT_EULA": "Y",
        "PRIVACY_CONSENT": "Y",
        "OMNI_KIT_ACCEPT_EULA": "YES",
    })
    return environment


def worker_command(directory: Path, task: str, iterations: int, num_envs: int, seed: int, code: Path = CODE) -> list[str]:
    return [
        sys.executable, "-u", str(code / "isaac_training_worker.py"),
        "--run-directory", str(directory),
        "--iterations", str(iterations),
        "--num-envs", str(num_envs),
        "--seed", str(seed),
        "--isaac-task", task,
    ]


def warm_up() -> None:
    """Start Isaac once with a tiny training so shaders and caches exist before the first real run."""
    directory = JOB / "warmup"
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "config.json").write_text(json.dumps({"engine": "isaaclab", "name": "warm-up", "user": "cloud"}), encoding="utf-8")
    with (directory / "training.log").open("ab", buffering=0) as log_file:
        process = subprocess.run(worker_command(directory, "cartpole", 1, 16, 1), cwd=str(CODE), env=child_environment(),
                                 stdin=subprocess.DEVNULL, stdout=log_file, stderr=subprocess.STDOUT, timeout=900, check=False)
    note(f"warm-up finished with exit code {process.returncode}")


def private_code(directory: Path, files: dict) -> Path:
    """A copy of the code with this run's own files on top, so runs never change each other's code."""
    code = directory / "code"
    shutil.copytree(CODE, code, copy_function=os.link, dirs_exist_ok=True)
    sys.path.insert(0, str(CODE))
    import task_catalog
    task_catalog.unpack(files, code)
    return code


def run_training(run_id: str) -> None:
    global worker
    spec = runs[run_id]
    directory = RUNS / run_id
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "config.json").write_text(json.dumps({"engine": "isaaclab", "name": spec["name"], "user": "cloud"}), encoding="utf-8")
    code = CODE
    if spec.get("files"):
        try:
            code = private_code(directory, spec.pop("files"))
        except Exception as error:  # noqa: BLE001 - report it as this run's failure, keep the session alive
            note(f"run {run_id}: could not install its files: {error}")
            spec.update(phase="failed", reason="task files could not be installed", finished_at=time.time())
            return
    start_from = read_json(code / "cloud_input" / "run.json", {}) if code != CODE else {}
    deadline = time.time() + spec["max_seconds"]
    with (directory / "training.log").open("ab", buffering=0) as log_file:
        command = worker_command(directory, spec["task"], spec["iterations"], spec["num_envs"], spec["seed"], code)
        if start_from.get("resume"):
            command += ["--resume-checkpoint", str(code / start_from["resume"]), "--resume-checkpoint-id", str(start_from.get("resume_id"))]
        for demo in start_from.get("demos") or []:
            command += ["--demo-path", str(code / demo)]
        if start_from.get("demos"):
            command += ["--bc-epochs", str(int(start_from["bc_epochs"]) or 200)]
        log_file.write(f"[agent] {time.strftime('%H:%M:%S')} starting: {' '.join(command)}\n".encode())
        with lock:
            worker = subprocess.Popen(command, cwd=str(code), env=child_environment(), stdin=subprocess.DEVNULL,
                                      stdout=log_file, stderr=subprocess.STDOUT, start_new_session=True)
            spec.update(phase="training", started_at=time.time(), deadline=deadline)
        while worker.poll() is None:
            if time.time() > deadline:
                log_file.write(b"[agent] runtime limit reached, stopping the trainer\n")
                stop_worker("time_limit")
            time.sleep(2)
    kill_group(worker)
    final = read_json(directory / "status.json", {}).get("status")
    with lock:
        if spec["reason"] == "cancelled":
            spec["phase"] = "cancelled"
        elif spec["reason"] == "time_limit":
            spec["phase"] = "time_limit"
        else:
            spec["phase"] = final if final in {"completed", "failed", "stopped"} else "failed"
            # Isaac can exit cleanly after a crash in the task setup: no iteration means it failed.
            if spec["phase"] == "completed" and not read_json(directory / "metrics.json", {}).get("metrics"):
                spec["phase"] = "failed"
        spec["finished_at"] = time.time()
        worker = None
    upload_curve(run_id)
    upload_checkpoints(run_id, final=True)


def supervise() -> None:
    RUNS.mkdir(parents=True, exist_ok=True)
    try:
        note("downloading the backend code")
        fetch_code()
    except Exception as exc:  # noqa: BLE001 - reported to the website
        note(f"could not download the code: {type(exc).__name__}: {exc}")
        session.update(phase="failed", error=f"could not download the code: {exc}"[:300])
        time.sleep(180)
        terminate_pod()
        return
    if WARMUP:
        session["phase"] = "warming"
        note("warming up Isaac (first start on this machine)")
        try:
            warm_up()
        except Exception as exc:  # noqa: BLE001 - a failed warm-up still lets real runs try
            note(f"warm-up failed: {type(exc).__name__}: {exc}")
    session.update(phase="ready", ready_at=time.time(), last_activity=time.time())
    note("ready for trainings")
    while True:
        run_id = None
        with lock:
            if queue and not session["ending_reason"]:
                run_id = queue.pop(0)
                session.update(phase="training", current=run_id)
        if run_id:
            note(f"training {run_id}")
            try:
                run_training(run_id)
            except Exception as exc:  # noqa: BLE001 - the session continues with the next run
                runs[run_id].update(phase="failed", finished_at=time.time(), error=f"{type(exc).__name__}: {exc}"[:300])
            with lock:
                session.update(phase="ready", current=None, last_activity=time.time())
            continue
        now = time.time()
        reason = "session limit" if now > SESSION_UNTIL else "idle" if now > session["last_activity"] + IDLE_SECONDS else None
        if reason or session["ending_reason"]:
            session.update(phase="ending", ending_reason=session["ending_reason"] or reason)
            note(f"ending the session ({session['ending_reason']})")
            terminate_pod()
            time.sleep(60)  # the website terminates it if the pod-scoped key failed
            continue
        time.sleep(2)


def guard_session_limit() -> None:
    """A training running past the session limit is stopped so the pod can end."""
    while True:
        if time.time() > SESSION_UNTIL and session["current"]:
            stop_worker("time_limit")
        time.sleep(10)


def end_session() -> None:
    stop_worker("cancelled")
    current = session["current"]
    if current:
        upload_checkpoints(current, final=True)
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

    def _query(self) -> dict[str, str]:
        return {key: values[0] for key, values in urllib.parse.parse_qs(urllib.parse.urlsplit(self.path).query).items()}

    def _session(self) -> dict:
        now = time.time()
        idle_ends = session["last_activity"] + IDLE_SECONDS if session["phase"] == "ready" and not queue else None
        return {
            **session, "features": ["start_from"],  # trainings can begin from a checkpoint or demonstrations
            "started_at": started_at, "now": now, "until": SESSION_UNTIL, "idle_seconds": IDLE_SECONDS,
            "idle_ends": idle_ends, "queue": list(queue), "gpu": gpu_sample,
            "self_terminate": bool(os.environ.get("RUNPOD_API_KEY")), "upload_error": upload_state["error"],
            "log_tail": log_tail(AGENT_LOG, 20),
        }

    def do_GET(self) -> None:  # noqa: N802
        path = urllib.parse.urlsplit(self.path).path
        if path == "/health":
            return self._send(200, {"ok": True})
        if not self._authorized():
            return self._send(401, {"error": "unauthorized"})
        if path == "/session":
            return self._send(200, self._session())
        run_id = self._query().get("run", "")
        if path == "/status":
            spec = runs.get(run_id)
            if not spec:
                return self._send(404, {"error": "unknown run", "session": self._session()})
            directory = RUNS / run_id
            phase = spec["phase"]
            return self._send(200, {
                "phase": phase, "reason": spec["reason"], "finished_at": spec["finished_at"],
                "task": spec["task"], "iterations": spec["iterations"], "num_envs": spec["num_envs"],
                "started_at": spec["started_at"] or spec["queued_at"], "deadline": spec.get("deadline") or 0, "now": time.time(),
                "linger_seconds": 0,
                "status": read_json(directory / "status.json", {}),
                "metrics": curve(directory, 1000, self._query()), "imitation": imitation(directory),
                "checkpoints": sorted(p.name for p in (directory / "checkpoints").glob("model_*.pt")),
                "manual_checkpoints": requested_checkpoints(run_id),
                "gpu": gpu_sample,
                "log_tail": log_tail(directory / "training.log") if phase != "queued" else log_tail(AGENT_LOG, 20),
                "uploaded": sorted(uploaded.get(run_id, set())), "uploads_left": spec.get("uploads_left", 0),
                "upload_error": upload_state["error"],
                "session": self._session(),
            })
        if path.startswith("/checkpoints/"):
            name = path.rsplit("/", 1)[-1]
            file = RUNS / run_id / "checkpoints" / name
            if not RUN_ID.match(run_id) or not name.startswith("model_") or not name.endswith(".pt") or not file.is_file():
                return self._send(404, {"error": "not found"})
            data = file.read_bytes()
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
        path = urllib.parse.urlsplit(self.path).path
        query = self._query()
        if path == "/keepalive":
            session["last_activity"] = max(session["last_activity"], time.time())
            return self._send(200, self._session())
        if path == "/run":
            length = min(int(self.headers.get("Content-Length") or 0), MAX_BODY)
            try:
                body = json.loads(self.rfile.read(length) or b"{}")
                run_id = str(body["id"])
                spec = {
                    "task": str(body["task"]), "iterations": int(body["iterations"]), "num_envs": int(body["num_envs"]),
                    "seed": int(body.get("seed", 1)), "max_seconds": int(body["max_seconds"]), "name": str(body.get("name", "Cloud training"))[:80],
                    "files": {str(name): str(data) for name, data in (body.get("files") or {}).items()},
                }
            except (AttributeError, KeyError, TypeError, ValueError):
                return self._send(400, {"error": "bad run"})
            if not RUN_ID.match(run_id) or not TASK_ID.match(spec["task"]) or not (1 <= spec["iterations"] <= 1_000_000) \
                    or not (1 <= spec["num_envs"] <= 4096) or not (60 <= spec["max_seconds"] <= 24 * 3600):
                return self._send(400, {"error": "bad run"})
            with lock:
                if session["phase"] in {"ending", "failed"}:
                    return self._send(409, {"error": "the session is ending"})
                if run_id not in runs:
                    runs[run_id] = {**spec, "phase": "queued", "reason": None, "queued_at": time.time(), "started_at": None, "finished_at": None}
                    queue.append(run_id)
                    session["last_activity"] = time.time()
            return self._send(200, {"ok": True, "session": self._session()})
        if path == "/cancel":
            run_id = query.get("run", "")
            with lock:
                if run_id in queue:
                    queue.remove(run_id)
                    runs[run_id].update(phase="cancelled", finished_at=time.time())
                    return self._send(200, {"ok": True})
            if run_id and run_id == session["current"]:
                threading.Thread(target=stop_worker, args=("cancelled",), daemon=True).start()
            return self._send(200, {"ok": True})
        if path == "/checkpoint":
            run_id = query.get("run", "")
            if not run_id or run_id != session["current"] or runs[run_id]["phase"] != "training":
                return self._send(409, {"error": "this run is not training"})
            (RUNS / run_id / "checkpoint.request").touch()
            return self._send(200, {"ok": True})
        if path == "/terminate":
            session["ending_reason"] = "ended by the user"
            threading.Thread(target=end_session, daemon=True).start()
            return self._send(200, {"ok": True})
        return self._send(404, {"error": "not found"})


def main() -> None:
    threading.Thread(target=sample_gpu, daemon=True).start()
    threading.Thread(target=supervise, daemon=True).start()
    threading.Thread(target=upload_loop, daemon=True).start()
    threading.Thread(target=guard_session_limit, daemon=True).start()
    ThreadingHTTPServer(("0.0.0.0", int(os.environ.get("JOB_PORT", "8000"))), Handler).serve_forever()


if __name__ == "__main__":
    main()
