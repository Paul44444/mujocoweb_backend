"""What the website's assistant can do, apart from writing code.

Everything here is something any visitor can also do by hand on the website:
the same API endpoints with the same rules (budget, access, validation) and
the same page. Writing files and running commands is in ``builder_api.py``.
"""

from __future__ import annotations

import base64
import json
import os
from pathlib import Path
import re
import subprocess
import threading
import time
from typing import Callable, Dict, List, Optional, Tuple, Union
import urllib.error
import urllib.parse
import urllib.request
import uuid

import task_catalog


BACKEND_ROOT = Path(__file__).resolve().parent
FRONTEND_ROOT = Path(os.environ.get("MUJOCOWEB_FRONTEND_ROOT", "/home/paul/WebstormProjects/mujocoweb"))
HOME_API = os.environ.get("ASSISTANT_HOME_API", "http://127.0.0.1:8000")
WEBSITE = os.environ.get("ASSISTANT_WEBSITE", "https://mujocoweb.vercel.app")
ISAAC_OUTPUT = Path(os.environ.get("ISAAC_OUTPUT_DIRECTORY", "/tmp/mujocoweb-isaac"))
MAX_OUTPUT = 30_000
# Paths the assistant may call: what the website itself uses. Sign-in, the
# assistant's own endpoints and the pods' upload path are left out.
HOME_PATH = re.compile(r"^/api/(?:training|isaac|editor|objects)(?:/[A-Za-z0-9_.:@%+ ()\-]+)*$")
GPU_PATH = re.compile(r"^/api/gpu/(?:overview|start|cancel|job|checkpoint)$")
WAIT_CHUNK = 55 * 60  # one wait call stays below the one-hour prompt cache

Output = Union[str, List[dict]]


class ToolError(Exception):
    """The message goes back to the model as a failed tool result."""


class Context:
    """What a tool may see and report while it runs."""

    def __init__(self, session: dict, stop: threading.Event) -> None:
        self.session = session
        self.stop = stop

    def activity(self, title: str, reason: str = "", since: Optional[float] = None, seconds: Optional[float] = None, detail: str = "") -> None:
        """What the page shows while this takes time: what, why, since when, how long it usually takes."""
        self.session["_activity"] = {"title": title, "reason": reason, "since": since or time.time(), "seconds": seconds, "detail": detail}

    def interrupted(self) -> bool:
        return self.stop.is_set() or bool(self.session.get("inbox"))


def _clip(text: str, limit: int = MAX_OUTPUT) -> str:
    if len(text) <= limit:
        return text
    half = limit // 2
    return f"{text[:half]}\n\n[... {len(text) - limit} characters left out; ask for a smaller part ...]\n\n{text[-half:]}"


# ---------------------------------------------------------------------------
# The website's own API

def _http(url: str, method: str = "GET", body: Optional[dict] = None, timeout: float = 120) -> Tuple[int, str]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    request = urllib.request.Request(url, data=data, method=method, headers={
        "User-Agent": "mujocoweb-assistant", **({"Content-Type": "application/json"} if data is not None else {}),
    })
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, response.read(8_000_000).decode("utf-8", "replace")
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read(20_000).decode("utf-8", "replace")
    except OSError as exc:
        raise ToolError(f"{urllib.parse.urlsplit(url).netloc} could not be reached: {exc}") from exc


def _json(url: str, method: str = "GET", body: Optional[dict] = None, timeout: float = 120) -> dict:
    status, text = _http(url, method, body, timeout)
    try:
        value = json.loads(text)
    except ValueError:
        value = {}
    if status >= 400:
        detail = value.get("detail") if isinstance(value, dict) else None
        raise ToolError(detail if isinstance(detail, str) else f"HTTP {status}: {text[:1500]}")
    return value


def home(path: str, method: str = "GET", body: Optional[dict] = None) -> dict:
    return _json(HOME_API + path, method, body)


def gpu(path: str, method: str = "GET", body: Optional[dict] = None) -> dict:
    return _json(f"{WEBSITE}/api/gpu/{path}", method, body)


def _endpoints() -> str:
    """The home PC's endpoints with their fields, read from the running server, so new ones appear by themselves."""
    spec = _json(HOME_API + "/openapi.json")
    schemas = spec.get("components", {}).get("schemas", {})

    def kind(schema: dict) -> str:
        if "$ref" in schema:
            return schema["$ref"].rsplit("/", 1)[-1]
        if "anyOf" in schema:
            return "|".join(kind(item) for item in schema["anyOf"])
        if schema.get("type") == "array":
            return f"[{kind(schema.get('items', {}))}]"
        return "|".join(map(str, schema["enum"])) if "enum" in schema else str(schema.get("type", "any"))

    def fields(schema: dict) -> str:
        if "$ref" in schema:
            schema = schemas.get(schema["$ref"].rsplit("/", 1)[-1], {})
        required = set(schema.get("required", []))
        return ", ".join(
            f"{name}{'' if name in required else '?'}: {kind(value)}" + (f" = {json.dumps(value['default'])}" if value.get("default") is not None else "")
            for name, value in schema.get("properties", {}).items())

    lines = []
    for path, methods in sorted(spec.get("paths", {}).items()):
        if not HOME_PATH.match(re.sub(r"\{[^}]*\}", "x", path)):
            continue
        for method, info in methods.items():
            query = ", ".join(f"{item['name']}{'' if item.get('required') else '?'}" for item in info.get("parameters", []) if item.get("in") == "query")
            body = info.get("requestBody", {}).get("content", {}).get("application/json", {}).get("schema")
            text = " ".join((info.get("description") or info.get("summary") or "").split())
            lines.append(f"{method.upper()} {path}" + (f" ?{query}" if query else "") + (f" {{{fields(body)}}}" if body else "") + f" — {text[:220]}")
    return "\n".join(lines) + "\nTypes used above: " + "; ".join(f"{name} {{{fields(value)}}}" for name, value in schemas.items() if name == "SceneAsset")


def website_api(params: dict, context: Context) -> str:
    target = str(params.get("target", "home"))
    method = str(params.get("method", "GET")).upper()
    path = str(params.get("path", ""))
    if method not in {"GET", "POST", "PUT", "PATCH", "DELETE"}:
        raise ToolError("Unknown method.")
    query = params.get("query") or {}
    if "?" in path:
        path, _, text = path.partition("?")
        query = {**dict(urllib.parse.parse_qsl(text)), **query}
    if target == "home" and path.rstrip("/") in {"", "/api"}:
        return _endpoints()
    if target == "gpu" and not path.startswith("/api/gpu/"):
        path = "/api/gpu/" + path.lstrip("/")
    decoded = urllib.parse.unquote(urllib.parse.unquote(path))
    pattern = HOME_PATH if target == "home" else GPU_PATH if target == "gpu" else None
    if pattern is None or not pattern.match(path) or any(part in {".", ".."} for part in decoded.split("/")) or "\\" in decoded:
        raise ToolError("This path is not part of the website's API. Use target home with path /api to list the home PC's endpoints.")
    base = HOME_API if target == "home" else WEBSITE
    url = base + urllib.parse.quote(path, safe="/:@%+()-_.") + (f"?{urllib.parse.urlencode(query)}" if query else "")
    context.activity("Asking the website", f"{method} {path}")
    status, text = _http(url, method, params.get("body") if method != "GET" else None)
    try:
        text = json.dumps(json.loads(text), ensure_ascii=False, separators=(",", ":"))
    except ValueError:
        pass
    if status >= 400:
        raise ToolError(f"HTTP {status}: {text[:4000]}")
    return _clip(text)


# ---------------------------------------------------------------------------
# Training

def start_training(params: dict, context: Context) -> str:
    task = str(params.get("task", ""))
    where = str(params.get("where", "home"))
    user = context.session.get("user_name") or "Guest"
    name = str(params.get("name") or "")[:48] or None
    if task == "mujoco":
        if where != "home":
            raise ToolError("The MuJoCo Relocate training runs on the home PC only.")
        body = {"engine": "mujoco", "user": user, "name": name, "iterations": int(params.get("iterations") or 10), "seed": int(params.get("seed") or 123),
                "trajectories": int(params.get("trajectories") or 3), "horizon": int(params.get("horizon") or 200)}
        return json.dumps({"started": "home", "run": home("/api/training/start", "POST", body)["id"]})
    entry = task_catalog.get(task)
    if entry is None:
        raise ToolError(f"There is no task {task!r}. Tasks: {', '.join(task_catalog.catalog())}.")
    if not entry["trainable"]:
        raise ToolError("This task is controlled by a script and has no learning objective, so there is nothing to train.")
    iterations = int(params.get("iterations") or entry.get("iterations") or 100)
    envs = int(params.get("envs") or entry.get("envs") or 256)
    start = {"user": user, "resume_checkpoint": params.get("resume_checkpoint") or None, "demo_ids": list(params.get("demo_ids") or []),
             "bc_epochs": int(params.get("bc_epochs") or 200)}
    if where == "home":
        body = {"engine": "isaaclab", "isaac_task": task, "name": name, "iterations": iterations, "num_envs": envs, "seed": int(params.get("seed") or 123), **start}
        run = home("/api/training/start", "POST", body)
        return json.dumps({"started": "home", "run": run["id"], "iterations": iterations, "envs": envs, "next": "wait with kind home_training"})
    if where != "runpod":
        raise ToolError("where must be home or runpod.")
    context.activity("Preparing the task for RunPod", "The home PC packs and signs the task's files, its checkpoint and demonstrations.", seconds=5)
    bundle = home(f"/api/training/tasks/{task}/bundle", "POST", start)["bundle"]
    body = {"task": task, "iterations": iterations, "numEnvs": envs, "maxMinutes": int(params.get("max_minutes") or 240), "name": name, "bundle": bundle}
    if params.get("seed") is not None:
        body["seed"] = int(params["seed"])
    if params.get("gpu_session"):
        body["session"] = str(params["gpu_session"])
    else:
        body["gpu"] = str(params.get("gpu") or "auto")
        context.activity("Renting a RunPod GPU", "RunPod looks for a free card of this type and starts it.", seconds=15)
    result = gpu("start", "POST", body)
    job, rented = result["job"], result.get("session") or {}
    return json.dumps({"started": "runpod", "job": job["id"], "gpu_session": job.get("session"), "gpu": job.get("gpu"), "cost_per_hour": job.get("costPerHr"),
                       "gpu_phase": rented.get("phase"), "iterations": iterations, "envs": envs, "next": "wait with kind runpod_training"})


def _curve(metrics: List[dict]) -> str:
    if not metrics:
        return "no iterations yet"
    step = max(1, len(metrics) // 12)
    points = metrics[::step]
    if points[-1] is not metrics[-1]:
        points.append(metrics[-1])
    return ", ".join(f"{item.get('iteration')}: {item.get('reward_mean')}" for item in points)


def _seconds_left(metrics: List[dict], total: int) -> Optional[float]:
    recent = [item["seconds"] for item in metrics[-20:] if item.get("seconds")]
    if not recent:
        return None
    return max(0.0, total - int(metrics[-1].get("iteration", 0))) * sum(recent) / len(recent)


def _reached(params: dict, metrics: List[dict]) -> bool:
    if not metrics:
        return False
    iteration, reward = params.get("until_iteration"), params.get("until_reward")
    return (iteration is not None and metrics[-1].get("iteration", 0) >= iteration) or (reward is not None and metrics[-1].get("reward_mean", 0) >= reward)


def _home_state(run_id: str, context: Context) -> Tuple[dict, List[dict], bool, dict]:
    run = home(f"/api/training/runs/{urllib.parse.quote(run_id)}")
    status, metrics, config = run["status"], run.get("metrics") or [], run.get("config", {})
    state = status.get("status", "unknown")
    total = int(config.get("iterations") or 0)
    started = float(status.get("started_at") or time.time())
    left = _seconds_left(metrics, total)
    done = state not in {"starting", "training", "behavior_cloning"}
    if metrics:
        shown = {"title": f"Training “{config.get('name', run_id)}” on this PC", "reason": f"Iteration {metrics[-1]['iteration']} of {total}, reward {metrics[-1].get('reward_mean')}.",
                 "since": started, "seconds": None if left is None else time.time() - started + left}
    else:
        shown = {"title": f"Starting “{config.get('name', run_id)}” on this PC", "reason": "Isaac Sim has to start before the first iteration.", "since": started, "seconds": 60}
    summary = {"run": run_id, "status": state, "iteration": status.get("iteration"), "of": total, "error": status.get("error"),
               "reward_per_iteration": _curve(metrics), "checkpoints": [item if isinstance(item, str) else item.get("name", item) for item in (run.get("checkpoints") or [])][-6:],
               "imitation": (run.get("bc_metrics") or [None])[-1]}
    return summary, metrics, done, shown


def _runpod_state(job_id: str, context: Context) -> Tuple[dict, List[dict], bool, dict]:
    detail = gpu(f"job?{urllib.parse.urlencode({'id': job_id})}")
    job, live = detail.get("job") or {}, detail.get("live") or {}
    metrics = detail.get("metrics") or live.get("metrics") or []
    total = int(job.get("iterations") or 0)
    created = float(job.get("createdAt") or time.time() * 1000) / 1000
    left = _seconds_left(metrics, total)
    phase = str(live.get("phase") or job.get("phase"))
    title = f"“{job.get('name', job_id)}” on RunPod ({job.get('gpu')})"
    if metrics and phase == "training":
        since = float(live.get("started_at") or created)
        shown = {"title": f"Training {title}", "reason": f"Iteration {metrics[-1]['iteration']} of {total}, reward {metrics[-1].get('reward_mean')}.",
                 "since": since, "seconds": None if left is None else time.time() - since + left}
    else:
        reason = {"queued": "It waits for the GPU to be ready or for the run before it.", "booting": "The machine downloads the Isaac Lab image and starts up.",
                  "isaac": "Isaac Sim starts on the rented GPU."}.get(phase, f"Phase: {phase}.")
        shown = {"title": f"Starting {title}", "reason": reason, "since": created, "seconds": context.session.get("_setup_seconds") or 420}
    summary = {"job": job_id, "phase": phase, "of": total, "note": job.get("note"), "cost": job.get("cost"), "ended": bool(job.get("endedAt")),
               "reward_per_iteration": _curve(metrics), "checkpoints": [f"cloud-{job_id}/{item['name']}" for item in (detail.get("saved") or [])][-6:]}
    if job.get("endedAt") and phase != "completed":
        summary["log"] = (live.get("log_tail") or [])[-25:]
    return summary, metrics, bool(job.get("endedAt")), shown


def _gpu_state(session_id: str, context: Context) -> Tuple[dict, List[dict], bool, dict]:
    overview = gpu("overview?lite=1")
    found = next((item for item in overview["sessions"] if item["id"] == session_id), None)
    if found is None:
        return {"gpu_session": session_id, "phase": "not found or ended a while ago"}, [], True, {"title": "RunPod", "reason": ""}
    times = overview.get("setupSeconds") or {}
    seconds = times.get(found["gpu"]) or times.get("") or 420
    shown = {"title": f"Starting the rented {found['gpu']}", "reason": "The machine downloads the Isaac Lab image and starts up.", "since": found["createdAt"] / 1000, "seconds": seconds}
    return {"gpu_session": session_id, "phase": found["phase"], "cost_per_hour": found["costPerHr"], "cost": found["cost"], "note": found.get("note")}, [], bool(found.get("readyAt") or found.get("endedAt")), shown


def _simulation_state(_: str, context: Context) -> Tuple[dict, List[dict], bool, dict]:
    state = home("/api/training/isaac-task")
    worker = state.get("worker") or {}
    return state, [], worker.get("status") in {"ready", "failed", "error"}, {"title": "The live simulation is switching", "reason": "Isaac Lab is building the scene.", "since": context.session["_activity"]["since"], "seconds": 20}


def wait(params: dict, context: Context) -> str:
    """Sleep without spending tokens until something is finished, and show the page why and how long."""
    kind, target = str(params.get("kind", "")), str(params.get("id") or "")
    limit = min(WAIT_CHUNK, max(5.0, float(params.get("max_minutes") or 55) * 60))
    began = time.time()
    if kind == "seconds":
        context.activity("Waiting", str(params.get("reason") or ""), began, limit)
        while time.time() - began < limit and not context.interrupted():
            time.sleep(0.5)
        return f"Waited {time.time() - began:.0f} s." + (" The user sent a message." if context.session.get("inbox") else "")
    readers: Dict[str, Tuple[Callable, float]] = {"home_training": (_home_state, 3), "runpod_training": (_runpod_state, 15), "gpu": (_gpu_state, 15), "simulation": (_simulation_state, 1)}
    if kind not in readers:
        raise ToolError("Unknown kind.")
    if kind != "simulation" and not target:
        raise ToolError("id is missing.")
    read, pause = readers[kind]
    context.activity("Waiting", "Checking the current state…")
    if kind == "runpod_training":
        times = gpu("overview?lite=1").get("setupSeconds") or {}
        context.session["_setup_seconds"] = times.get("")
    failures = 0
    summary: dict = {}
    while True:
        try:
            summary, metrics, done, shown = read(target, context)
            failures = 0
        except ToolError:
            failures += 1  # e.g. a short network problem
            if failures >= 5:
                raise
            metrics, done, shown = [], False, None
        if shown:
            context.activity(shown["title"], shown.get("reason", ""), shown.get("since"), shown.get("seconds"))
        if done or _reached(params, metrics):
            return _clip(json.dumps(summary, ensure_ascii=False))
        if context.interrupted() or time.time() - began > limit:
            reason = "The user sent a message, so waiting stopped early." if context.session.get("inbox") else "Still running; call wait again to keep waiting."
            return _clip(json.dumps({**summary, "waiting": reason}, ensure_ascii=False))
        until = time.time() + pause
        while time.time() < until and not context.interrupted():
            time.sleep(0.25)


# ---------------------------------------------------------------------------
# Seeing the simulation and using the page

def look(params: dict, context: Context) -> Output:
    source = str(params.get("source", "isaac"))
    context.activity("Looking at the simulation", "")
    if source in {"isaac", "robot_camera"}:
        path = ISAAC_OUTPUT / ("frame.jpg" if source == "isaac" else "vision_frame.jpg")
        frames = 1 if source == "robot_camera" else max(1, min(4, int(params.get("frames") or 1)))
        gap = max(0.2, min(10.0, float(params.get("seconds_between") or 1.5)))
        blocks: List[dict] = []
        for index in range(frames):
            if index:
                time.sleep(gap)
            try:
                data, age = path.read_bytes(), time.time() - path.stat().st_mtime
            except OSError as exc:
                raise ToolError("There is no picture yet; Isaac Lab may still be starting.") from exc
            blocks.append({"type": "text", "text": f"Frame {index + 1}, {age:.1f} s old" + (" (the picture is not updating)" if age > 20 else "")})
            blocks.append({"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": base64.b64encode(data).decode("ascii")}})
        return blocks
    answer = browser({"action": "screenshot"}, context, raw=True)
    image = str(answer.get("image") or "")
    if not re.fullmatch(r"[A-Za-z0-9+/=]{100,2000000}", image):
        raise ToolError(str(answer.get("text") or "The page shows no simulation picture right now."))
    return [{"type": "text", "text": "The picture the user sees now"}, {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": image}}]


BROWSER_SECONDS = {"show_simulation": 180, "play_checkpoint": 240, "load_scene": 60}


def browser(params: dict, context: Context, raw: bool = False):
    """Hand an action to the user's open page and wait for its answer."""
    session = context.session
    action = str(params.get("action", ""))
    if time.time() - session.get("_seen", 0) > 12:
        raise ToolError("The user's page is closed or in the background right now, so nothing can be shown there. Continue with the other tools (website_api, wait, look with source isaac) and tell the user what they will find when they come back.")
    call = {"id": uuid.uuid4().hex, "action": action, "args": params.get("args") or {}, "answered": threading.Event(), "answer": {}}
    session["_browser"] = call
    if not raw:
        context.activity("Working on your page", action.replace("_", " "))
    began = time.time()
    deadline = began + BROWSER_SECONDS.get(action, 40)
    try:
        while not call["answered"].wait(0.3):
            if context.stop.is_set():
                raise ToolError("Stopped by the user.")
            if session.get("inbox") and not raw and time.time() - began > 4:
                return "The page is still working on it. The user sent a message: answer it first, then check the page."
            if time.time() > deadline or time.time() - session.get("_seen", 0) > 40:
                raise ToolError("The page did not answer in time; it may have been closed or reloaded.")
    finally:
        session["_browser"] = None
    answer = call["answer"]
    if raw:
        return answer
    if not answer.get("ok"):
        raise ToolError(str(answer.get("text") or "The page could not do that.")[:4000])
    return _clip(str(answer.get("text") or "Done."))


# ---------------------------------------------------------------------------
# Reading the published source code

def _source_file(raw: str) -> Path:
    """A file of the two public repositories, or a task file that has not been committed yet."""
    folder, _, relative = raw.strip().lstrip("/").partition("/")
    root = {"backend": BACKEND_ROOT, "website": FRONTEND_ROOT}.get(folder)
    if root is None or not relative:
        raise ToolError("Paths start with backend/ or website/.")
    path = (root / relative).resolve()
    if root.resolve() not in path.parents or not path.is_file():
        raise ToolError(f"No such file: {raw}")
    known = subprocess.run(["git", "ls-files", "--error-unmatch", "--", relative], cwd=str(root), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=20).returncode == 0
    if not known and not (root == BACKEND_ROOT and re.fullmatch(r"(?:isaac_[a-z0-9_]+\.py|test_[a-z0-9_]+\.py|tasks/[a-z0-9_]+\.json)", relative)):
        raise ToolError("This file is not part of the published code.")
    return path


def read_code(params: dict, context: Context) -> str:
    context.activity("Reading the code", str(params.get("path") or params.get("search") or ""))
    if params.get("search"):
        found = []
        for name, root in (("backend", BACKEND_ROOT), ("website", FRONTEND_ROOT)):
            result = subprocess.run(["git", "grep", "-nIi", "--max-count=12", "-E", "-e", str(params["search"])], cwd=str(root),
                                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, errors="replace", timeout=30)
            if result.returncode > 1:
                raise ToolError(result.stderr[:500])
            found += [f"{name}/{line[:240]}" for line in result.stdout.splitlines()]
        return _clip("\n".join(found[:200]) or "Nothing found.")
    if params.get("path"):
        lines = _source_file(str(params["path"])).read_text(encoding="utf-8", errors="replace").splitlines()
        first = max(1, int(params.get("first_line") or 1))
        last = min(len(lines), int(params.get("last_line") or len(lines)))
        return _clip("\n".join(f"{number}\t{lines[number - 1]}" for number in range(first, last + 1)))
    names = []
    for name, root in (("backend", BACKEND_ROOT), ("website", FRONTEND_ROOT)):
        listing = subprocess.run(["git", "ls-files"], cwd=str(root), stdout=subprocess.PIPE, text=True, timeout=20).stdout.splitlines()
        names += [f"{name}/{item}" for item in listing if item.count("/") <= 1]
    return _clip("\n".join(names))


# ---------------------------------------------------------------------------
# Descriptions for the model

TOOLS = [
    {
        "name": "website_api",
        "description": "Call the website's own API, the same one its buttons use. target home is the simulation PC (path /api lists every endpoint with its fields; do that before using an endpoint you do not know). target gpu is RunPod rental: overview, start, cancel, job, checkpoint.",
        "input_schema": {"type": "object", "required": ["target", "path"], "properties": {
            "target": {"type": "string", "enum": ["home", "gpu"]},
            "method": {"type": "string", "enum": ["GET", "POST", "PUT", "PATCH", "DELETE"], "description": "Default GET"},
            "path": {"type": "string", "description": "e.g. /api/training/runs/index or /api/gpu/overview"},
            "query": {"type": "object", "description": "Query parameters"},
            "body": {"type": "object", "description": "JSON body"},
        }},
    },
    {
        "name": "start_training",
        "description": "Start a training on the home PC or on RunPod, from scratch, from a checkpoint and/or from demonstrations. On RunPod it uses gpu_session (a GPU that is already rented) or rents the card named in gpu. New task files are sent along automatically. Only one training runs on the home PC at a time.",
        "input_schema": {"type": "object", "required": ["task", "where"], "properties": {
            "task": {"type": "string", "description": "Task id from GET /api/training/tasks, or mujoco for the MuJoCo Relocate hand"},
            "where": {"type": "string", "enum": ["home", "runpod"]},
            "iterations": {"type": "integer"},
            "envs": {"type": "integer", "description": "Parallel environments; on RunPod one of 16, 32, 64, 128, 256, 512, 1024, 2048, 4096"},
            "name": {"type": "string", "description": "Short readable run name"},
            "seed": {"type": "integer"},
            "resume_checkpoint": {"type": "string", "description": "Checkpoint id such as <run>/model_100.pt, or cloud-<job>/model_100.pt"},
            "demo_ids": {"type": "array", "items": {"type": "string"}},
            "bc_epochs": {"type": "integer", "description": "Imitation epochs when demonstrations are used"},
            "gpu_session": {"type": "string", "description": "Id of an already rented GPU"},
            "gpu": {"type": "string", "description": "GPU id from the overview, or auto for the cheapest free card"},
            "max_minutes": {"type": "integer", "description": "RunPod only: end the training after this time (default 240)"},
            "trajectories": {"type": "integer", "description": "mujoco only"},
            "horizon": {"type": "integer", "description": "mujoco only"},
        }},
    },
    {
        "name": "wait",
        "description": "Wait without cost until a training, a rented GPU or a task switch is finished, or a goal is reached. The page shows the user the progress and the remaining time. Returns the state with the reward curve and checkpoints. kind command waits for a bash command that is still running. Returns early when the user writes. Call it again to keep waiting.",
        "input_schema": {"type": "object", "required": ["kind"], "properties": {
            "kind": {"type": "string", "enum": ["home_training", "runpod_training", "gpu", "simulation", "command", "seconds"]},
            "id": {"type": "string", "description": "Run id, RunPod job id or GPU session id"},
            "until_iteration": {"type": "integer"},
            "until_reward": {"type": "number"},
            "max_minutes": {"type": "number", "description": "At most 55 per call"},
            "reason": {"type": "string", "description": "For seconds: what you are waiting for, shown to the user"},
        }},
    },
    {
        "name": "look",
        "description": "See the simulation. isaac: the live Isaac Lab view on the PC (works with the page closed; ask for several frames to judge a movement). robot_camera: the simulated camera of vision tasks. page: the picture the user has on the page, also for MuJoCo.",
        "input_schema": {"type": "object", "required": ["source"], "properties": {
            "source": {"type": "string", "enum": ["isaac", "robot_camera", "page"]},
            "frames": {"type": "integer", "description": "1 to 4"},
            "seconds_between": {"type": "number"},
        }},
    },
    {
        "name": "browser",
        "description": (
            "Do something on the page the user has open, so they see the result. Actions and their args: "
            "show_simulation {engine: isaaclab|mujoco, task}; play_checkpoint {task, checkpoint} (loads a trained policy into the live simulation); "
            "load_scene {name, assets: [{id, asset: box|sphere|cylinder|hammer|kuka_allegro, position, rotation, scale, color}], save: bool} (puts objects into the scene editor of the current engine); "
            "show_training {run} (opens the training panel at a run; RunPod runs as cloud-<job>); open_checkpoint_tree {run}; open_file {file_id, line} (code editor); "
            "save_thumbnail {} (makes the picture shown right now the thumbnail of the shown task on the task board; a task without one also gets it by itself after a few seconds on the page); "
            "controls {filter} (lists the page's visible buttons, fields and menus with a ref); click {ref}; set {ref, value}; reload {}. "
            "Prefer the named actions; controls, click and set reach everything else on the page."
        ),
        "input_schema": {"type": "object", "required": ["action"], "properties": {
            "action": {"type": "string", "enum": ["show_simulation", "play_checkpoint", "save_thumbnail", "load_scene", "show_training", "open_checkpoint_tree", "open_file", "controls", "click", "set", "reload"]},
            "args": {"type": "object"},
        }},
    },
    {
        "name": "read_code",
        "description": "Read the project's source code. search: a regular expression over both repositories. path: a file such as backend/isaac_quick_cartpole_task.py or website/src/main.ts. Neither: the list of files.",
        "input_schema": {"type": "object", "properties": {
            "search": {"type": "string"}, "path": {"type": "string"}, "first_line": {"type": "integer"}, "last_line": {"type": "integer"},
        }},
    },
]

HANDLERS: Dict[str, Callable[[dict, Context], Output]] = {
    "website_api": website_api, "start_training": start_training, "wait": wait, "look": look, "browser": browser, "read_code": read_code,
}
