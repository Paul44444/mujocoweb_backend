"""Bounded process manager and read-only metrics API for web DAPG training."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Dict, List, Literal, Optional, Tuple
import uuid

from fastapi import APIRouter, BackgroundTasks, HTTPException, Query
from pydantic import AfterValidator, BaseModel, Field
from typing_extensions import Annotated

import task_catalog


ROOT = Path(__file__).resolve().parent
RUNS_DIRECTORY = ROOT / "web_training_runs"
WORKER = ROOT / "web_training_worker.py"
ISAAC_WORKER = ROOT / "isaac_training_worker.py"
ISAAC_OUTPUT_DIRECTORY = Path(os.environ.get("ISAAC_OUTPUT_DIRECTORY", "/tmp/mujocoweb-isaac"))
ISAAC_POLICY_SELECTION = ISAAC_OUTPUT_DIRECTORY / "selected_policy.json"
ISAAC_TASK_SELECTION = ISAAC_OUTPUT_DIRECTORY / "selected_task.json"
ISAAC_STATUS_PATH = ISAAC_OUTPUT_DIRECTORY / "status.json"
ISAAC_FRAME_PATH = ISAAC_OUTPUT_DIRECTORY / "frame.jpg"
ISAAC_METADATA_PATH = ISAAC_OUTPUT_DIRECTORY / "metadata.json"
ISAAC_CONTROL_DIRECTORY = ISAAC_OUTPUT_DIRECTORY / "commands"
ISAAC_DEMO_DIRECTORY = Path(os.environ.get("ISAAC_DEMO_DIRECTORY", Path.home() / ".local/share/mujocoweb/demos"))
ISAAC_DESKTOP_DIRECTORY = Path("/tmp/mujocoweb-isaac-desktop")
ISAAC_DESKTOP_STATUS = ISAAC_DESKTOP_DIRECTORY / "launcher-status.json"
ISAACLAB_PYTHON = Path(os.environ.get("ISAACLAB_PYTHON", "/home/paul/miniconda3/envs/env_isaaclab1/bin/python"))
ISAAC_WEB_WORKER = ROOT / "isaac_web_worker.py"
RUN_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{8,80}$")
# Checkpoints of rented GPUs are only ever fetched from the website's own storage.
WEBSITE_GPU_API = "https://mujocoweb.vercel.app/api/gpu"
CLOUD_JOB_PATTERN = re.compile(r"^[a-z0-9]{6,24}(?:-[0-9a-f]{6})?$")
CLOUD_CHECKPOINT_PATTERN = re.compile(r"^model_(?:\d+|bc)\.pt$")
CLOUD_PREFIX = "cloud-"
MAX_CLOUD_CHECKPOINT = 32_000_000
cloud_import_lock = threading.Lock()
CHECKPOINT_PATTERN = re.compile(r"^model_(?:\d+|bc)\.pt$")
router = APIRouter(prefix="/api/training", tags=["training"])
manager_lock = threading.Lock()
# Names given to checkpoints and where they were dragged in the family tree. Kept apart from the runs, which stay as they are.
CHECKPOINT_NOTES = Path(os.environ.get("CHECKPOINT_NOTES", Path.home() / ".local/share/mujocoweb/checkpoint-notes.json"))
CHECKPOINT_ID_PATTERN = re.compile(r"^([A-Za-z0-9_-]{8,80})/((?:model_(?:\d+|bc)\.pt)|(?:policy_\d+\.pickle))$")
notes_lock = threading.Lock()




def _known_task(value: str) -> str:
    if task_catalog.get(value) is None:
        raise ValueError("unknown Isaac Lab task")
    return value


# A task id from the catalog (tasks/*.json or isaac_*_task.py), checked on every request.
IsaacTaskId = Annotated[str, AfterValidator(_known_task)]


class StartTrainingRequest(BaseModel):
    engine: Literal["mujoco", "isaaclab"] = "mujoco"
    user: str = Field(default="Guest", min_length=1, max_length=32)
    name: Optional[str] = Field(default=None, max_length=48)
    iterations: int = Field(default=10, ge=1)
    trajectories: int = Field(default=3, ge=1)
    horizon: int = Field(default=200, ge=20)
    seed: int = Field(default=123, ge=0, le=2_147_483_647)
    num_envs: Literal[16, 32, 64, 128, 256, 512, 1024, 2048, 4096] = 256
    resume_checkpoint: Optional[str] = Field(default=None, max_length=160)
    isaac_task: IsaacTaskId = "state"
    demo_ids: List[str] = Field(default_factory=list, max_length=8)
    bc_epochs: int = Field(default=200, ge=1, le=2000)


class BundleRequest(BaseModel):
    """What a training on a rented GPU starts from, besides its code."""
    user: str = Field(default="Guest", min_length=1, max_length=32)
    resume_checkpoint: Optional[str] = Field(default=None, max_length=160)
    demo_ids: List[str] = Field(default_factory=list, max_length=8)
    bc_epochs: int = Field(default=200, ge=1, le=2000)


class SelectIsaacTaskRequest(BaseModel):
    task: IsaacTaskId


class SelectCheckpointRequest(BaseModel):
    checkpoint: Optional[str] = Field(default=None, max_length=160)


class CloudCheckpointRequest(BaseModel):
    job: str = Field(max_length=40)
    name: str = Field(max_length=40)


class CheckpointNotesRequest(BaseModel):
    """Only the entries that change; null takes one back."""
    names: Dict[str, Optional[str]] = Field(default_factory=dict)
    moved: Dict[str, Optional[Tuple[float, float]]] = Field(default_factory=dict)


class DeleteCheckpointRequest(BaseModel):
    checkpoint: str = Field(min_length=1, max_length=160)


def _read_json(path: Path, fallback):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return fallback


def _write_json(path: Path, value: Dict[str, object]) -> None:
    temporary = path.with_suffix(path.suffix + ".next")
    temporary.write_text(json.dumps(value), encoding="utf-8")
    os.replace(temporary, path)


def _is_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except (OSError, ValueError):
        return False


def _checkpoint_path(checkpoint_id: str) -> Path:
    run_id, separator, checkpoint_name = checkpoint_id.partition("/")
    if (
        not separator
        or not RUN_ID_PATTERN.fullmatch(run_id)
        or not CHECKPOINT_PATTERN.fullmatch(checkpoint_name)
    ):
        raise HTTPException(status_code=400, detail="Invalid checkpoint ID.")
    path = RUNS_DIRECTORY / run_id / "checkpoints" / checkpoint_name
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Checkpoint not found.")
    return path.resolve()


def _demonstration_path(demo_id: str, user: str, isaac_task: str) -> Path:
    demo_user, separator, demo_name = demo_id.partition("/")
    if (
        not separator
        or demo_user != user
        or not re.fullmatch(r"[A-Za-z0-9_.-]{1,100}", demo_name)
    ):
        raise HTTPException(status_code=400, detail="Invalid demonstration ID.")
    path = (ISAAC_DEMO_DIRECTORY / demo_user / f"{demo_name}.npz").resolve()
    if ISAAC_DEMO_DIRECTORY.resolve() not in path.parents or not path.is_file():
        raise HTTPException(status_code=404, detail=f"Demonstration {demo_id} was not found.")
    metadata = _read_json(path.with_suffix(".json"), {})
    if metadata.get("task") != isaac_task:
        raise HTTPException(
            status_code=422,
            detail=f"Demonstration {demo_id} belongs to task {metadata.get('task', 'unknown')}, not {isaac_task}.",
        )
    return path


def _run_display_name(run_directory: Path, config: Dict[str, object]) -> str:
    configured_name = str(config.get("name") or "").strip()
    if configured_name:
        return configured_name
    legacy_match = re.fullmatch(r"\d{8}-\d{6}-(.+)-[0-9a-f]{6}", run_directory.name)
    return legacy_match.group(1) if legacy_match else run_directory.name


def _checkpoint_fits(run_task: str, task: str) -> bool:
    """Whether a policy trained on run_task can also drive task (same observations)."""
    return run_task == task or (task, run_task) in {("vision", "state"), ("labware", "labware_lift")} or run_task in (task_catalog.get(task) or {}).get("policies_from", [])


def _clean_user(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]", "-", name).strip("-")[:32] or "Guest"


def _training_inputs(user: str, isaac_task: str, resume_checkpoint: Optional[str], demo_ids: List[str]):
    """The checkpoint and demonstrations a training starts from, checked: (checkpoint path, demo ids, demo paths)."""
    demo_paths = [_demonstration_path(demo_id, user, isaac_task) for demo_id in demo_ids]
    if demo_ids and task_catalog.runtime(task_catalog.get(isaac_task)):
        raise HTTPException(status_code=422, detail="Learning from demonstrations is not built for the cloth tasks yet. Recording and replaying them works; start the training without demonstrations.")
    if not resume_checkpoint:
        return None, demo_ids, demo_paths
    resume_path = _checkpoint_path(resume_checkpoint)
    config = _read_json(resume_path.parent.parent / "config.json", {})
    if not _checkpoint_fits(str(config.get("isaac_task") or "state"), isaac_task):
        raise HTTPException(status_code=422, detail="The resume checkpoint is not observation-compatible with this Isaac task.")
    demo_user = config.get("user", user)
    saved = [demo_id if "/" in demo_id else f"{demo_user}/{demo_id}" for demo_id in config.get("demo_ids") or []]
    if saved:
        if demo_ids and set(demo_ids) != set(saved):
            raise HTTPException(status_code=422, detail="Resume uses the checkpoint's original demonstrations; select the same demos or leave the demo selection empty.")
        demo_ids = saved
        demo_paths = [_demonstration_path(demo_id, demo_id.split("/", 1)[0], str(config.get("isaac_task") or "state")) for demo_id in saved]
    return resume_path, demo_ids, demo_paths


def _checkpoint_payloads(isaac_task: Optional[str] = None) -> List[Dict[str, object]]:
    checkpoints = []
    lab_incubator = ROOT / "assets" / "cell_lab_incubator_reference.json"
    if isaac_task in {None, "cell_lab_incubator"} and _read_json(lab_incubator, {}).get("physics_verified"):
        checkpoints.append({"id": "reference/cell-lab-incubator", "run_id": "reference", "name": "cell-lab-incubator",
            "label": "Cell culture lab · Tube → Incubator · Physical grasp + IK (not neural)",
            "modified_at": lab_incubator.stat().st_mtime, "deletable": False, "trainable": False, "isaac_task": "cell_lab_incubator"})
    if isaac_task == "cell_lab_incubator":
        return checkpoints
    cell_file = ROOT / "assets" / "cell_lab_reference.json"
    if isaac_task in {None, "cell_lab"} and _read_json(cell_file, {}).get("physics_verified"):
        checkpoints.append({"id": "reference/cell-lab-cube", "run_id": "reference", "name": "cell-lab-cube",
            "label": "Cell culture lab · Physical cube lift + IK (not neural)",
            "modified_at": cell_file.stat().st_mtime, "deletable": False, "trainable": False, "isaac_task": "cell_lab"})
    if isaac_task == "cell_lab":
        return checkpoints
    incubator_file = ROOT / "assets" / "incubator_loading_reference.json"
    if isaac_task in {None, "incubator"} and _read_json(incubator_file, {}).get("physics_verified"):
        checkpoints.append({"id": "reference/incubator-loading", "run_id": "reference", "name": "incubator-loading",
            "label": "Reference · Rack → Incubator · Physical grasp + IK (not neural)",
            "modified_at": incubator_file.stat().st_mtime, "deletable": False, "trainable": False,
            "isaac_task": "incubator"})
    if isaac_task == "incubator":
        return checkpoints
    if isaac_task == "rack_five":
        return checkpoints
    vision_file = ROOT / "assets" / "rack_insertion_vision.json"
    if isaac_task in {None, "rack_vision"} and _read_json(vision_file, {}).get("physics_verified"):
        checkpoints.append({"id": "reference/rack-insertion-vision", "run_id": "reference", "name": "rack-insertion-vision",
            "label": "Vision · RGB-D markers + IK (no object-state access)",
            "modified_at": vision_file.stat().st_mtime, "deletable": False, "trainable": False,
            "isaac_task": "rack_vision"})
    if isaac_task == "rack_vision":
        return checkpoints
    rack_file = ROOT / "assets" / "rack_insertion_reference.json"
    if isaac_task in {None, "rack_insert"} and _read_json(rack_file, {}).get("physics_verified"):
        checkpoints.append({"id": "reference/rack-insertion", "run_id": "reference", "name": "rack-insertion",
            "label": "Reference · Contact-aware rack insertion · IK (not neural)",
            "modified_at": rack_file.stat().st_mtime, "deletable": False, "trainable": False,
            "isaac_task": "rack_insert"})
    grasp_file = Path(__file__).resolve().parent / "assets" / "graspgenx_tube.json"
    if isaac_task in {None, "graspgen"} and _read_json(grasp_file, {}).get("physics_verified"):
        checkpoints.append({"id": "pretrained/graspgenx-tube", "run_id": "pretrained", "name": "graspgenx-tube",
            "label": "NVIDIA GraspGenX · Test tube · pretrained grasp + IK",
            "modified_at": grasp_file.stat().st_mtime, "deletable": False, "trainable": False,
            "isaac_task": "graspgen"})
    if not RUNS_DIRECTORY.is_dir():
        return checkpoints
    if isaac_task == "graspgen":
        return checkpoints
    names = _checkpoint_notes()["names"]
    for run_directory in sorted(RUNS_DIRECTORY.iterdir(), reverse=True):
        config = _read_json(run_directory / "config.json", {})
        if not run_directory.is_dir() or config.get("engine") != "isaaclab":
            continue
        run_task = str(config.get("isaac_task") or "state")
        if isaac_task and not _checkpoint_fits(run_task, isaac_task):
            continue
        for path in sorted(
            (run_directory / "checkpoints").glob("model_*.pt"),
            key=lambda item: -1 if item.stem == "model_bc" else int(item.stem.split("_")[-1]),
            reverse=True,
        ):
            checkpoints.append({
                "id": f"{run_directory.name}/{path.name}",
                "run_id": run_directory.name,
                "name": path.name,
                "label": (f"{names[given]} · " if (given := f"{run_directory.name}/{path.name}") in names else "") + f"{_run_display_name(run_directory, config)} · {path.name}" + (" · Imitation only" if path.stem == "model_bc" else ""),
                "modified_at": path.stat().st_mtime,
                "deletable": True,
                "isaac_task": run_task,
            })
    return checkpoints[:100]


def _restart_isaac_runtime() -> None:
    try:
        subprocess.run(
            ["systemctl", "--user", "stop", "mujocoweb-isaac.service"],
            timeout=40,
            check=False,
        )
        ISAAC_FRAME_PATH.unlink(missing_ok=True)
        ISAAC_METADATA_PATH.unlink(missing_ok=True)
        subprocess.run(
            ["systemctl", "--user", "start", "mujocoweb-isaac.service"],
            timeout=40,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        pass


def _publish_isaac_command(command: Dict[str, object]) -> None:
    ISAAC_CONTROL_DIRECTORY.mkdir(parents=True, exist_ok=True)
    name = f"{time.time_ns()}-{os.getpid()}-policy.json"
    path = ISAAC_CONTROL_DIRECTORY / name
    temporary = ISAAC_CONTROL_DIRECTORY / f".{name}.next"
    temporary.write_text(json.dumps(command), encoding="utf-8")
    os.replace(temporary, path)


def _sample_metrics(metrics: List[Dict[str, object]], maximum: int = 200) -> List[Dict[str, object]]:
    """Return a bounded, whole-run sample while preserving both endpoints."""
    if len(metrics) <= maximum:
        return metrics
    return [
        metrics[round(index * (len(metrics) - 1) / (maximum - 1))]
        for index in range(maximum)
    ]


def _run_payload(run_directory: Path) -> Dict[str, object]:
    status = _read_json(run_directory / "status.json", {"status": "unknown", "iteration": 0})
    config = _read_json(run_directory / "config.json", {})
    config = {**config, "name": _run_display_name(run_directory, config)}
    metrics_payload = _read_json(run_directory / "metrics.json", {"metrics": [], "bc_metrics": []})
    metrics = metrics_payload.get("metrics", [])
    bc_metrics = metrics_payload.get("bc_metrics", [])
    # Runs created before BC history was persisted still contain the progress
    # lines in their log. Recover those points so the dashboard can plot them.
    if not bc_metrics:
        try:
            log_text = (run_directory / "training.log").read_text(encoding="utf-8", errors="replace")
            bc_metrics = [
                {"epoch": int(epoch), "loss": float(loss)}
                for epoch, _total, loss in re.findall(
                    r"BC epoch\s+(\d+)\s*/\s*(\d+)\s+loss:\s*([-+0-9.eE]+)", log_text
                )
            ]
        except OSError:
            bc_metrics = []
    pid_data = _read_json(run_directory / "process.json", {})
    pid = int(pid_data.get("pid", 0) or 0)
    if status.get("status") in {"starting", "training", "paused"} and pid and not _is_alive(pid):
        status = {**status, "status": "failed", "error": "Training process exited unexpectedly."}
    if (
        config.get("engine") == "isaaclab"
        and status.get("status") == "completed"
        and not metrics
    ):
        status = {
            **status,
            "status": "failed",
            "error": "Isaac Lab exited before producing a training iteration. Check the training log for the GPU error.",
        }
    checkpoints = sorted(
        list((run_directory / "checkpoints").glob("policy_*.pickle"))
        + list((run_directory / "checkpoints").glob("model_*.pt"))
    )
    return {
        "id": run_directory.name,
        "status": status,
        "config": config,
        "metrics": _sample_metrics(metrics),
        "bc_metrics": _sample_metrics(bc_metrics),
        "bc_validation": _read_json(run_directory / "bc_rollout_validation.json", {}),
        "demo_ppo": _read_json(run_directory / "demo_ppo_status.json", {}),
        "checkpoints": [path.name for path in checkpoints],
        "manual_checkpoints": _read_json(run_directory / "manual_checkpoints.json", []),
    }


def _active_run() -> Dict[str, object] | None:
    if not RUNS_DIRECTORY.exists():
        return None
    for run_directory in sorted(RUNS_DIRECTORY.iterdir(), reverse=True):
        if not run_directory.is_dir():
            continue
        payload = _run_payload(run_directory)
        if payload["status"].get("status") in {"starting", "training", "paused"}:
            return payload
    return None


@router.get("/runs")
def list_training_runs(
    engine: Optional[Literal["mujoco", "isaaclab"]] = Query(default=None),
    isaac_task: Optional[IsaacTaskId] = Query(default=None),
) -> Dict[str, object]:
    RUNS_DIRECTORY.mkdir(parents=True, exist_ok=True)
    runs = [_run_payload(path) for path in sorted(RUNS_DIRECTORY.iterdir(), reverse=True)
            if path.is_dir() and not path.name.startswith(CLOUD_PREFIX)]
    active = next((run for run in runs if run["status"].get("status") in {"starting", "training", "paused"}), None)
    if engine:
        runs = [run for run in runs if run.get("config", {}).get("engine", "mujoco") == engine]
    if isaac_task:
        runs = [run for run in runs if run.get("config", {}).get("isaac_task", "state") == isaac_task]
    return {"runs": runs[:20], "active_run": active}


@router.get("/runs/index")
def index_training_runs() -> Dict[str, object]:
    """Every training run in one short record each (no curves), for searching beyond the newest ones."""
    runs = []
    for path in sorted(RUNS_DIRECTORY.iterdir(), reverse=True) if RUNS_DIRECTORY.exists() else []:
        if not path.is_dir() or path.name.startswith(CLOUD_PREFIX):
            continue
        config = _read_json(path / "config.json", {})
        engine = config.get("engine", "mujoco")
        status = _read_json(path / "status.json", {})
        metrics = _read_json(path / "metrics.json", {}).get("metrics", [])
        rewards = [item["reward_mean"] for item in metrics if item.get("reward_mean") is not None]
        state = status.get("status", "unknown")
        pid = int(_read_json(path / "process.json", {}).get("pid", 0) or 0)
        if (state in {"starting", "training", "paused"} and pid and not _is_alive(pid)) or (state == "completed" and not metrics):
            state = "failed"  # same reading as in the run list
        runs.append({
            "id": path.name,
            "name": _run_display_name(path, config),
            "task": "mujoco" if engine == "mujoco" else config.get("isaac_task", "state"),
            "status": state,
            "started_at": status.get("started_at"),
            "finished_at": status.get("finished_at") or status.get("cancelled_at"),
            "iteration": metrics[-1]["iteration"] if metrics else 0,
            "iterations": config.get("iterations"),
            "num_envs": config.get("num_envs"),
            "reward": rewards[-1] if rewards else None,
            "best_reward": max(rewards) if rewards else None,
            "value_loss": metrics[-1].get("vf_error_after") if metrics else None,
            "checkpoints": len(list((path / "checkpoints").glob("model_*.pt" if engine == "isaaclab" else "policy_*.pickle"))),
            "resumed": bool(config.get("resume_checkpoint")),
            "demonstrations": config.get("demonstrations"),
        })
    return {"runs": runs}


def _checkpoint_notes() -> Dict[str, Dict[str, object]]:
    notes = _read_json(CHECKPOINT_NOTES, {})
    return {"names": notes.get("names") or {}, "moved": notes.get("moved") or {}}


def _checkpoint_id(value: object) -> Optional[str]:
    """"run/model_5.pt", also from the full path that the earliest runs recorded."""
    match = re.search(r"([A-Za-z0-9_-]+)/(?:checkpoints/)?([A-Za-z0-9_]+\.(?:pt|pickle))$", str(value or ""))
    return f"{match.group(1)}/{match.group(2)}" if match else None


@router.get("/lineage")
def checkpoint_lineage() -> Dict[str, object]:
    """All runs with their checkpoints and the checkpoint each one continued: the family trees."""
    runs = []
    for path in sorted(RUNS_DIRECTORY.iterdir()) if RUNS_DIRECTORY.exists() else []:
        config = _read_json(path / "config.json", {}) if path.is_dir() else {}
        if not config:
            continue
        engine = config.get("engine", "mujoco")
        status = _read_json(path / "status.json", {})
        rewards = {item["iteration"]: item.get("reward_mean") for item in _read_json(path / "metrics.json", {}).get("metrics", [])}
        resume = _checkpoint_id(config.get("resume_checkpoint"))
        numbers = {item.name: int(item.stem.split("_")[-1]) if item.stem != "model_bc" else -1
                   for item in (path / "checkpoints").glob("*") if CHECKPOINT_ID_PATTERN.fullmatch(f"{path.name}/{item.name}")}
        begin = re.search(r"model_(\d+)\.pt$", resume or "")
        counted = [number for number in numbers.values() if number >= 0]
        offset = int(begin.group(1)) if begin else min(counted, default=0)
        last = max(rewards, default=0)
        manual = set(_read_json(path / "manual_checkpoints.json", []))
        checkpoints = []
        for name, number in sorted(numbers.items(), key=lambda item: item[1]):
            iteration = 0 if number < 0 else min(max(1, number if engine == "mujoco" else number - offset + 1), max(1, last))
            checkpoints.append({"name": name, "x": iteration, "reward": rewards.get(iteration), "manual": name in manual})
        runs.append({
            "id": path.name,
            "name": _run_display_name(path, config),
            "task": "mujoco" if engine == "mujoco" else config.get("isaac_task") or "state",
            "status": _run_payload(path)["status"].get("status", "unknown") if status else "",
            "started_at": status.get("started_at"),
            "resume": resume,
            "demonstrations": len(config.get("demo_ids") or []),
            "checkpoints": checkpoints,
        })
    return {"runs": runs, **_checkpoint_notes()}


@router.get("/checkpoint-notes")
def get_checkpoint_notes() -> Dict[str, object]:
    return _checkpoint_notes()


@router.post("/checkpoint-notes")
def set_checkpoint_notes(request: CheckpointNotesRequest) -> Dict[str, object]:
    """Name checkpoints or remember where they were dragged."""
    if len(request.names) + len(request.moved) > 5000:
        raise HTTPException(status_code=413, detail="Too many changes at once.")
    for checkpoint in {*request.names, *request.moved}:
        match = CHECKPOINT_ID_PATTERN.fullmatch(checkpoint)
        run = match.group(1) if match else ""
        # A checkpoint on RunPod's storage need not have been fetched to this PC yet.
        known = CLOUD_JOB_PATTERN.fullmatch(run[len(CLOUD_PREFIX):]) if run.startswith(CLOUD_PREFIX) else (RUNS_DIRECTORY / run).is_dir()
        if not match or not known:
            raise HTTPException(status_code=404, detail="Unknown checkpoint.")
    with notes_lock:
        notes = _checkpoint_notes()
        for checkpoint, name in request.names.items():
            name = " ".join((name or "").split())[:60]
            if name:
                notes["names"][checkpoint] = name
            else:
                notes["names"].pop(checkpoint, None)
        for checkpoint, place in request.moved.items():
            if place and all(abs(value) < 100_000 for value in place) and any(place):
                notes["moved"][checkpoint] = [round(value) for value in place]
            else:
                notes["moved"].pop(checkpoint, None)
        CHECKPOINT_NOTES.parent.mkdir(parents=True, exist_ok=True)
        _write_json(CHECKPOINT_NOTES, notes)
    return notes


@router.get("/runs/{run_id}/curve")
def get_training_curve(run_id: str, start: int = Query(default=0, alias="from", ge=0), end: Optional[int] = Query(default=None, alias="to", ge=0)) -> Dict[str, object]:
    """One run's curve in more detail than the run list has, optionally only a range of iterations."""
    if not RUN_ID_PATTERN.fullmatch(run_id):
        raise HTTPException(status_code=400, detail="Invalid training run ID.")
    metrics = _read_json(RUNS_DIRECTORY / run_id / "metrics.json", {}).get("metrics", [])
    metrics = [item for item in metrics if start <= item["iteration"] and (end is None or item["iteration"] <= end)]
    return {"metrics": [{key: item.get(key) for key in ("iteration", "reward_mean", "vf_error_after")} for item in _sample_metrics(metrics, 1000)]}


@router.get("/runs/{run_id}")
def get_training_run(run_id: str) -> Dict[str, object]:
    if not RUN_ID_PATTERN.fullmatch(run_id):
        raise HTTPException(status_code=400, detail="Invalid training run ID.")
    run_directory = RUNS_DIRECTORY / run_id
    if not run_directory.is_dir():
        raise HTTPException(status_code=404, detail="Training run not found.")
    return _run_payload(run_directory)


@router.get("/checkpoints")
def list_checkpoints(
    isaac_task: Optional[IsaacTaskId] = Query(default=None),
) -> Dict[str, object]:
    selected = _read_json(ISAAC_POLICY_SELECTION, {}).get("id")
    return {"checkpoints": _checkpoint_payloads(isaac_task), "selected": selected}


@router.get("/tasks")
def list_tasks() -> Dict[str, object]:
    """Every Isaac Lab task on this PC; the website builds all its task lists from this."""
    return {"tasks": task_catalog.public()}


def _bundle_secret() -> Optional[bytes]:
    """Signing key shared with the website's GPU broker, derived from the RunPod key both hold."""
    try:
        lines = (Path.home() / ".config/mujocoweb/gpu.env").read_text(encoding="utf-8").splitlines()
    except OSError:
        return None
    for line in lines:
        name, _, value = line.strip().partition("=")
        if name.replace("export ", "").strip() == "RUNPOD_API_KEY" and value:
            return hmac.new(value.strip().strip("'\"").encode("utf-8"), b"mujocoweb-task-bundle", hashlib.sha256).digest()
    return None


@router.get("/tasks/{task}/bundle")
def get_task_bundle(task: str) -> Dict[str, object]:
    """Signed new or changed files of a task for a rented GPU; null if the published code has them all."""
    entry = task_catalog.get(task)
    if entry is None or not entry["trainable"]:
        raise HTTPException(status_code=404, detail="Unknown or untrainable task.")
    secret = _bundle_secret()
    if secret is None:
        raise HTTPException(status_code=503, detail="No RunPod key on this PC.")
    try:
        return {"bundle": task_catalog.bundle(task, secret)}
    except ValueError as exc:
        raise HTTPException(status_code=413, detail=str(exc)) from exc


@router.post("/tasks/{task}/bundle")
def make_task_bundle(task: str, request: BundleRequest) -> Dict[str, object]:
    """The signed bundle of a task plus the checkpoint and demonstrations its training on a rented GPU starts from."""
    entry = task_catalog.get(task)
    if entry is None or not entry["trainable"]:
        raise HTTPException(status_code=404, detail="Unknown or untrainable task.")
    secret = _bundle_secret()
    if secret is None:
        raise HTTPException(status_code=503, detail="No RunPod key on this PC.")
    resume_path, demo_ids, demo_paths = _training_inputs(_clean_user(request.user), task, request.resume_checkpoint, request.demo_ids)
    extra: Dict[str, bytes] = {}
    start: Dict[str, object] = {"resume_id": request.resume_checkpoint, "demo_ids": demo_ids, "bc_epochs": request.bc_epochs if demo_ids else 0,
                                "resume": None, "demos": []}
    if resume_path:
        # The same layout as a run folder: the trainer reads the settings next to the checkpoint.
        start["resume"] = f"cloud_input/resume/checkpoints/{resume_path.name}"
        extra[start["resume"]] = resume_path.read_bytes()
        extra["cloud_input/resume/config.json"] = json.dumps(_read_json(resume_path.parent.parent / "config.json", {})).encode("utf-8")
    for path in demo_paths:
        name = f"cloud_input/demos/{path.name}"
        start["demos"].append(name)
        extra[name] = path.read_bytes()
        if path.with_suffix(".json").is_file():
            extra[f"cloud_input/demos/{path.stem}.json"] = path.with_suffix(".json").read_bytes()
    if extra:
        extra["cloud_input/run.json"] = json.dumps(start).encode("utf-8")
    try:
        return {"bundle": task_catalog.bundle(task, secret, extra)}
    except ValueError as exc:
        raise HTTPException(status_code=413, detail=str(exc)) from exc


@router.get("/resumable")
def list_resumable(isaac_task: IsaacTaskId = Query()) -> Dict[str, object]:
    """Every run on this PC whose checkpoints a training of this task can continue, newest first."""
    runs = []
    for path in sorted(RUNS_DIRECTORY.iterdir(), reverse=True) if RUNS_DIRECTORY.exists() else []:
        config = _read_json(path / "config.json", {}) if path.is_dir() and not path.name.startswith(CLOUD_PREFIX) else {}
        task = str(config.get("isaac_task") or "state")
        if config.get("engine") != "isaaclab" or not _checkpoint_fits(task, isaac_task):
            continue
        names = sorted((item.name for item in (path / "checkpoints").glob("model_*.pt") if CHECKPOINT_PATTERN.fullmatch(item.name)),
                       key=lambda name: -1 if name == "model_bc.pt" else int(name[len("model_"):-len(".pt")]), reverse=True)
        if names:
            runs.append({"id": path.name, "name": _run_display_name(path, config), "task": task, "checkpoints": names, "demonstrations": len(config.get("demo_ids") or []),
                         "started_at": _read_json(path / "status.json", {}).get("started_at")})
    return {"runs": runs, "tasks": [task for task in task_catalog.catalog() if _checkpoint_fits(task, isaac_task)]}


@router.get("/isaac-task")
def get_isaac_task() -> Dict[str, object]:
    task = _read_json(ISAAC_TASK_SELECTION, {}).get("task", "state")
    status = _read_json(ISAAC_STATUS_PATH, {"status": "unknown"})
    return {"task": task, "worker": status}


@router.post("/isaac-task")
def select_isaac_task(request: SelectIsaacTaskRequest, background_tasks: BackgroundTasks) -> Dict[str, object]:
    ISAAC_OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    current = _read_json(ISAAC_TASK_SELECTION, {}).get("task", "state")
    if current == request.task and _read_json(ISAAC_STATUS_PATH, {}).get("status") == "ready":
        return {"task": request.task, "status": "ready", "restarting": False}
    if request.task in {"cell_lab", "cell_lab_incubator"}:
        models = Path(os.environ.get("CELL_LAB_MODELS", "/home/paul/Desktop/3Dmodels"))
        if not (models / "laborszene/laborszene_cfg.py").is_file():
            raise HTTPException(status_code=503, detail="Cell laboratory assets are not installed on this host.")
        path = ROOT / "assets" / ("cell_lab_incubator_reference.json" if request.task == "cell_lab_incubator" else "cell_lab_reference.json")
        verified = _read_json(path, {}).get("physics_verified")
        reference_id = "reference/cell-lab-incubator" if request.task == "cell_lab_incubator" else "reference/cell-lab-cube"
        if request.task == "cell_lab_incubator" and not verified:
            raise HTTPException(status_code=503, detail="Laboratory incubator task has not passed its physical loading test yet.")
        _write_json(ISAAC_POLICY_SELECTION, {"id": reference_id if verified else None,
            "path": str(path) if verified else None, "isaac_task": request.task})
    elif request.task == "incubator":
        path = ROOT / "assets" / "incubator_loading_reference.json"
        if not _read_json(path, {}).get("physics_verified"):
            raise HTTPException(status_code=503, detail="Incubator loading has not passed the contact physics test yet.")
        _write_json(ISAAC_POLICY_SELECTION, {"id": "reference/incubator-loading", "path": str(path), "isaac_task": request.task})
    elif request.task == "rack_vision":
        path = ROOT / "assets" / "rack_insertion_vision.json"
        if not _read_json(path, {}).get("physics_verified"):
            raise HTTPException(status_code=503, detail="Vision insertion has not passed the image-only physics test on this host yet.")
        _write_json(ISAAC_POLICY_SELECTION, {"id": "reference/rack-insertion-vision", "path": str(path), "isaac_task": request.task})
    elif request.task == "graspgen":
        path = Path(__file__).resolve().parent / "assets" / "graspgenx_tube.json"
        if not _read_json(path, {}).get("physics_verified"):
            raise HTTPException(status_code=503, detail="The GraspGenX pickup is not validated on this host yet.")
        _write_json(ISAAC_POLICY_SELECTION, {"id": "pretrained/graspgenx-tube", "path": str(path), "isaac_task": request.task})
    elif request.task == "rack_insert" and _read_json(ROOT / "assets" / "rack_insertion_reference.json", {}).get("physics_verified"):
        _write_json(ISAAC_POLICY_SELECTION, {"id": "reference/rack-insertion", "path": str(ROOT / "assets" / "rack_insertion_reference.json"), "isaac_task": request.task})
    else:
        default = str((task_catalog.get(request.task) or {}).get("default_checkpoint") or "")
        path = RUNS_DIRECTORY / default.partition("/")[0] / "checkpoints" / default.partition("/")[2]
        found = bool(CHECKPOINT_ID_PATTERN.fullmatch(default)) and path.is_file()
        _write_json(ISAAC_POLICY_SELECTION, {"id": default if found else None, "path": str(path) if found else None, "isaac_task": request.task})
    _write_json(ISAAC_TASK_SELECTION, {"task": request.task, "selected_at": time.time()})
    worker_status = _read_json(ISAAC_STATUS_PATH, {}).get("status")
    if worker_status in {"ready", "switching_policy"} and _isaac_worker_active():
        # Warm path: the running worker closes its environment and builds the
        # next one in-process (Kit and all modules stay loaded).
        _write_json(ISAAC_STATUS_PATH, {"status": "switching", "task": request.task})
        _publish_isaac_command({"type": "task_switch", "task": request.task})
        background_tasks.add_task(_ensure_isaac_task_switch, request.task)
        return {"task": request.task, "status": "switching", "restarting": False,
                "estimated_seconds": IN_PROCESS_SWITCH_SECONDS.get(request.task) or (task_catalog.get(request.task) or {}).get("seconds", 6)}
    _write_json(ISAAC_STATUS_PATH, {"status": "restarting", "task": request.task})
    background_tasks.add_task(_restart_isaac_runtime)
    return {"task": request.task, "status": "restarting", "restarting": True, "estimated_seconds": 45}


IN_PROCESS_SWITCH_SECONDS = {"cell_lab": 12, "cell_lab_incubator": 12}


def _isaac_worker_active() -> bool:
    try:
        return subprocess.run(["systemctl", "--user", "is-active", "--quiet", "mujocoweb-isaac.service"],
                              timeout=5, check=False).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def _ensure_isaac_task_switch(task: str, timeout: float = 120.0) -> None:
    """Fall back to the cold restart if the warm switch does not finish."""
    if task_catalog.runtime(task_catalog.get(task)):
        timeout = 900.0  # Isaac Lab 3 compiles the cloth physics once, which takes minutes; its worker restarts by itself
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        time.sleep(1.0)
        if _read_json(ISAAC_TASK_SELECTION, {}).get("task") != task:
            return  # a newer selection took over
        status = _read_json(ISAAC_STATUS_PATH, {})
        if status.get("task") == task and status.get("status") == "ready":
            return
        if status.get("status") in {"restarting", "stopped"} and not _isaac_worker_active():
            break  # worker recycled itself or crashed: cold start right away
    _write_json(ISAAC_STATUS_PATH, {"status": "restarting", "task": task})
    _restart_isaac_runtime()


def _run_isaac_desktop(task: str) -> None:
    ISAAC_DESKTOP_DIRECTORY.mkdir(parents=True, exist_ok=True)
    log_path = ISAAC_DESKTOP_DIRECTORY / "desktop.log"
    process = None
    try:
        subprocess.run(["systemctl", "--user", "stop", "mujocoweb-isaac.service"], timeout=45, check=False)
        environment = os.environ.copy()
        environment.setdefault("DISPLAY", ":1")
        environment.setdefault("XAUTHORITY", "/run/user/1000/gdm/Xauthority")
        environment.setdefault("XDG_RUNTIME_DIR", "/run/user/1000")
        with log_path.open("ab", buffering=0) as log_file:
            installation = task_catalog.runtime(task_catalog.get(task))
            process = subprocess.Popen([
                *([str(installation["python"]), str(installation["live_worker"])] if installation
                  else [str(ISAACLAB_PYTHON), str(ISAAC_WEB_WORKER), "--device", "cuda:0"]),
                "--desktop", "--task-mode", task,
                "--selection-directory", str(ISAAC_OUTPUT_DIRECTORY),
                "--output-directory", str(ISAAC_DESKTOP_DIRECTORY),
            ], cwd=str(installation["root"]) if installation else "/home/paul/IsaacLab", env=environment, stdin=subprocess.DEVNULL,
               stdout=log_file, stderr=subprocess.STDOUT, start_new_session=True)
        _write_json(ISAAC_DESKTOP_STATUS, {"status": "running", "pid": process.pid, "task": task})
        return_code = process.wait()
        _write_json(ISAAC_DESKTOP_STATUS, {"status": "closed", "return_code": return_code, "task": task})
    except Exception as exc:
        _write_json(ISAAC_DESKTOP_STATUS, {"status": "failed", "error": f"{type(exc).__name__}: {exc}", "task": task})
    finally:
        subprocess.run(["systemctl", "--user", "start", "mujocoweb-isaac.service"], timeout=45, check=False)


@router.post("/isaac-desktop")
def open_isaac_desktop(background_tasks: BackgroundTasks) -> Dict[str, object]:
    active = _active_run()
    if active:
        raise HTTPException(status_code=409, detail="Pause or cancel the active training run before opening Isaac Lab Desktop.")
    current = _read_json(ISAAC_DESKTOP_STATUS, {})
    pid = int(current.get("pid", 0) or 0)
    if current.get("status") in {"starting", "running"} and pid and _is_alive(pid):
        return {"status": "running", "task": current.get("task", "state")}
    task = _read_json(ISAAC_TASK_SELECTION, {}).get("task", "state")
    ISAAC_DESKTOP_DIRECTORY.mkdir(parents=True, exist_ok=True)
    _write_json(ISAAC_DESKTOP_STATUS, {"status": "starting", "task": task})
    background_tasks.add_task(_run_isaac_desktop, task)
    return {"status": "starting", "task": task, "estimated_seconds": 30}


@router.get("/checkpoints/status")
def checkpoint_status() -> Dict[str, object]:
    selected = _read_json(ISAAC_POLICY_SELECTION, {}).get("id")
    status = _read_json(ISAAC_STATUS_PATH, {"status": "unknown"})
    return {"selected": selected, "worker": status}


def _website(path: str, limit: int) -> bytes:
    request = urllib.request.Request(f"{WEBSITE_GPU_API}/{path}", headers={"User-Agent": "mujocoweb-backend"})
    try:
        with urllib.request.urlopen(request, timeout=40) as response:
            data = response.read(limit + 1)
    except urllib.error.HTTPError as exc:
        try:
            detail = str(json.loads(exc.read(2000)).get("detail"))
        except (ValueError, AttributeError):
            detail = f"The website answered {exc.code}."
        raise HTTPException(status_code=502, detail=detail) from exc
    except OSError as exc:
        raise HTTPException(status_code=502, detail="The home PC could not reach the website's checkpoint storage.") from exc
    if len(data) > limit:
        raise HTTPException(status_code=413, detail="This checkpoint is too large.")
    return data


@router.post("/cloud-checkpoints")
def import_cloud_checkpoint(request: CloudCheckpointRequest) -> Dict[str, object]:
    """Fetch a RunPod checkpoint to this PC, also while its training is running, so it plays like a local one."""
    if not CLOUD_JOB_PATTERN.fullmatch(request.job) or not CLOUD_CHECKPOINT_PATTERN.fullmatch(request.name):
        raise HTTPException(status_code=400, detail="Invalid checkpoint.")
    run_directory = RUNS_DIRECTORY / f"{CLOUD_PREFIX}{request.job}"
    path = run_directory / "checkpoints" / request.name
    checkpoint_id = f"{run_directory.name}/{request.name}"
    with cloud_import_lock:
        if path.is_file():
            return {"id": checkpoint_id, "fetched": False}
        query = urllib.parse.urlencode({"id": request.job, "name": request.name})
        config = _read_json(run_directory / "config.json", None)
        if config is None:
            job = json.loads(_website(f"job?{urllib.parse.urlencode({'id': request.job, 'from': 0, 'to': 0})}", 20_000_000))["job"]
            if task_catalog.get(str(job.get("task"))) is None:
                raise HTTPException(status_code=409, detail="This run's task does not exist on the home PC.")
            config = {"engine": "isaaclab", "source": "runpod", "name": f"{str(job.get('name'))[:60]} · RunPod", "user": "cloud",
                      "isaac_task": job["task"], "iterations": job.get("iterations"), "num_envs": job.get("numEnvs"),
                      "demo_ids": [str(item) for item in job.get("demoIds") or []], "bc_epochs": job.get("bcEpochs") or 0}
        data = _website(f"checkpoint?{query}", MAX_CLOUD_CHECKPOINT)
        path.parent.mkdir(parents=True, exist_ok=True)
        _write_json(run_directory / "config.json", config)
        download = path.with_suffix(".download")
        download.write_bytes(data)
        try:
            result = subprocess.run([str(ISAACLAB_PYTHON), str(ROOT / "checkpoint_import.py"), str(download), str(path)],
                                    stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=60, check=False)
        except subprocess.TimeoutExpired as exc:
            raise HTTPException(status_code=504, detail="Checking the checkpoint took too long.") from exc
        finally:
            download.unlink()
        if result.returncode or not path.is_file():
            raise HTTPException(status_code=422, detail="This file is not a plain policy checkpoint, so it was not opened.")
    return {"id": checkpoint_id, "fetched": True}


@router.delete("/checkpoints")
def delete_checkpoint(request: DeleteCheckpointRequest) -> Dict[str, object]:
    selected = _read_json(ISAAC_POLICY_SELECTION, {}).get("id")
    if request.checkpoint == selected:
        raise HTTPException(
            status_code=409,
            detail="The active checkpoint cannot be deleted. Load another policy first.",
        )
    path = _checkpoint_path(request.checkpoint)
    path.unlink()
    return {"deleted": request.checkpoint}


@router.post("/checkpoints/select")
def select_checkpoint(request: SelectCheckpointRequest, background_tasks: BackgroundTasks) -> Dict[str, object]:
    ISAAC_OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    current_task = _read_json(ISAAC_TASK_SELECTION, {}).get("task", "state")
    if request.checkpoint == "reference/cell-lab-incubator":
        path = ROOT / "assets" / "cell_lab_incubator_reference.json"
        if current_task != "cell_lab_incubator" or not _read_json(path, {}).get("physics_verified"):
            raise HTTPException(status_code=409, detail="Select the validated laboratory incubator task first.")
        payload = {"id": request.checkpoint, "path": str(path), "isaac_task": "cell_lab_incubator", "selected_at": time.time()}
    elif request.checkpoint == "reference/cell-lab-cube":
        path = ROOT / "assets" / "cell_lab_reference.json"
        if current_task != "cell_lab" or not _read_json(path, {}).get("physics_verified"):
            raise HTTPException(status_code=409, detail="Select the validated cell laboratory first.")
        payload = {"id": request.checkpoint, "path": str(path), "isaac_task": "cell_lab", "selected_at": time.time()}
    elif request.checkpoint == "reference/incubator-loading":
        path = ROOT / "assets" / "incubator_loading_reference.json"
        if current_task != "incubator" or not _read_json(path, {}).get("physics_verified"):
            raise HTTPException(status_code=409, detail="Select the incubator loading environment first.")
        payload = {"id": request.checkpoint, "path": str(path), "isaac_task": "incubator", "selected_at": time.time()}
    elif request.checkpoint == "reference/rack-insertion-vision":
        path = ROOT / "assets" / "rack_insertion_vision.json"
        if current_task != "rack_vision" or not _read_json(path, {}).get("physics_verified"):
            raise HTTPException(status_code=409, detail="Select the RGB-D rack insertion environment first.")
        payload = {"id": request.checkpoint, "path": str(path), "isaac_task": "rack_vision", "selected_at": time.time()}
    elif request.checkpoint == "reference/rack-insertion":
        path = ROOT / "assets" / "rack_insertion_reference.json"
        if current_task != "rack_insert" or not _read_json(path, {}).get("physics_verified"):
            raise HTTPException(status_code=409, detail="Select the upright rack insertion environment first.")
        payload = {"id": request.checkpoint, "path": str(path), "isaac_task": "rack_insert", "selected_at": time.time()}
    elif request.checkpoint == "pretrained/graspgenx-tube":
        path = Path(__file__).resolve().parent / "assets" / "graspgenx_tube.json"
        if current_task != "graspgen" or not _read_json(path, {}).get("physics_verified"):
            raise HTTPException(status_code=409, detail="Select the GraspGenX Tube Pick environment first.")
        payload = {"id": request.checkpoint, "path": str(path), "isaac_task": "graspgen", "selected_at": time.time()}
    elif request.checkpoint:
        path = _checkpoint_path(request.checkpoint)
        run_config = _read_json(path.parent.parent / "config.json", {})
        checkpoint_task = run_config.get("isaac_task", "state")
        compatible = (
            checkpoint_task == current_task
            or (current_task == "vision" and checkpoint_task == "state")
            or (current_task == "labware" and checkpoint_task == "labware_lift")
        )
        if not compatible:
            raise HTTPException(status_code=409, detail="This checkpoint is not observation-compatible with the active Isaac task.")
        payload = {"id": request.checkpoint, "path": str(path), "isaac_task": checkpoint_task, "selected_at": time.time()}
    else:
        payload = {"id": None, "path": None, "isaac_task": current_task, "selected_at": time.time()}
    temporary = ISAAC_POLICY_SELECTION.with_suffix(".json.next")
    temporary.write_text(json.dumps(payload), encoding="utf-8")
    os.replace(temporary, ISAAC_POLICY_SELECTION)
    current_status = _read_json(ISAAC_STATUS_PATH, {})
    # A compatible actor can be installed in the warm playback environment
    # regardless of whether it currently runs the scripted preview or another
    # trained actor. Restarting Isaac Sim here needlessly competes with an
    # active trainer for several gigabytes of GPU memory.
    hot_swap = bool(
        (payload["id"] or task_catalog.runtime(task_catalog.get(current_task)))
        and current_status.get("status") == "ready"
    )
    if hot_swap:
        status_temporary = ISAAC_STATUS_PATH.with_suffix(".json.next")
        status_temporary.write_text(json.dumps({
            **current_status,
            "status": "switching_policy",
            "requested_checkpoint": payload["id"],
        }), encoding="utf-8")
        os.replace(status_temporary, ISAAC_STATUS_PATH)
        _publish_isaac_command({
            "type": "policy_load",
            "id": payload["id"],
            "path": payload["path"],
        })
        return {"selected": payload["id"], "status": "switching_policy", "hot_swap": True}
    status_temporary = ISAAC_STATUS_PATH.with_suffix(".json.next")
    status_temporary.write_text(json.dumps({
        "status": "restarting",
        "checkpoint": payload["id"],
        "requested_at": time.time(),
    }), encoding="utf-8")
    os.replace(status_temporary, ISAAC_STATUS_PATH)
    background_tasks.add_task(_restart_isaac_runtime)
    return {"selected": payload["id"], "status": "restarting", "hot_swap": False, "estimated_seconds": 45}


@router.post("/start")
def start_training(request: StartTrainingRequest) -> Dict[str, object]:
    with manager_lock:
        if request.engine == "isaaclab" and not task_catalog.catalog()[request.isaac_task]["trainable"]:
            raise HTTPException(status_code=422, detail="This task has no learning objective (scene or reference controller), so there is nothing to train.")
        user = _clean_user(request.user)
        if request.engine != "isaaclab" and (request.demo_ids or request.resume_checkpoint):
            raise HTTPException(status_code=422, detail="Demonstrations and continuing from a checkpoint are available for Isaac Lab tasks only.")
        resume_path, request.demo_ids, demo_paths = _training_inputs(user, request.isaac_task, request.resume_checkpoint, request.demo_ids)
        active = _active_run()
        if active:
            raise HTTPException(status_code=409, detail=f"Training run {active['id']} is already active.")
        RUNS_DIRECTORY.mkdir(parents=True, exist_ok=True)
        default_name = "Isaac training" if request.engine == "isaaclab" else "MuJoCo training"
        display_name = (request.name or "").strip()[:48] or f"{default_name} {time.strftime('%Y-%m-%d %H:%M')}"
        name_slug = re.sub(r"[^A-Za-z0-9_-]", "-", display_name).strip("-")[:28] or "training"
        run_id = f"{time.strftime('%Y%m%d-%H%M%S')}-{name_slug}-{uuid.uuid4().hex[:6]}"
        run_directory = RUNS_DIRECTORY / run_id
        run_directory.mkdir(mode=0o750)
        initial_config = {
            "engine": request.engine,
            "name": display_name,
            "user": user,
            "iterations": request.iterations,
            "seed": request.seed,
            **({"num_envs": request.num_envs} if request.engine == "isaaclab" else {
                "trajectories": request.trajectories,
                "horizon": request.horizon,
            }),
            "resume_checkpoint": request.resume_checkpoint,
            "isaac_task": request.isaac_task if request.engine == "isaaclab" else None,
            "demo_ids": request.demo_ids,
            "bc_epochs": request.bc_epochs if request.demo_ids else 0,
        }
        (run_directory / "config.json").write_text(json.dumps(initial_config), encoding="utf-8")
        (run_directory / "status.json").write_text(
            json.dumps({"status": "starting", "started_at": time.time(), "iteration": 0}),
            encoding="utf-8",
        )
        log_file = (run_directory / "training.log").open("ab", buffering=0)
        worker = ISAAC_WORKER if request.engine == "isaaclab" else WORKER
        command = [
            sys.executable,
            str(worker),
            "--run-directory", str(run_directory),
            "--iterations", str(request.iterations),
            "--seed", str(request.seed),
        ]
        if request.engine == "isaaclab":
            command.extend(["--num-envs", str(request.num_envs), "--isaac-task", request.isaac_task])
            if demo_paths:
                command.extend(["--bc-epochs", str(request.bc_epochs)])
                for demo_path in demo_paths:
                    command.extend(["--demo-path", str(demo_path)])
            if resume_path:
                command.extend([
                    "--resume-checkpoint", str(resume_path),
                    "--resume-checkpoint-id", request.resume_checkpoint,
                ])
        else:
            command.extend(["--trajectories", str(request.trajectories), "--horizon", str(request.horizon)])
        try:
            process = subprocess.Popen(
                command,
                cwd=str(ROOT),
                stdin=subprocess.DEVNULL,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        except OSError as exc:
            raise HTTPException(status_code=500, detail="Could not start the training process.") from exc
        finally:
            log_file.close()
        (run_directory / "process.json").write_text(json.dumps({"pid": process.pid}), encoding="utf-8")
        return _run_payload(run_directory)


@router.post("/runs/{run_id}/stop")
def stop_training(run_id: str) -> Dict[str, object]:
    """Freeze the complete trainer process tree so it can resume exactly in place."""
    if not RUN_ID_PATTERN.fullmatch(run_id):
        raise HTTPException(status_code=400, detail="Invalid training run ID.")
    run_directory = RUNS_DIRECTORY / run_id
    if not run_directory.is_dir():
        raise HTTPException(status_code=404, detail="Training run not found.")
    with manager_lock:
        payload = _run_payload(run_directory)
        if payload["status"].get("status") == "paused":
            return payload
        if payload["status"].get("status") not in {"starting", "training"}:
            return payload
        pid = int(_read_json(run_directory / "process.json", {}).get("pid", 0) or 0)
        if not pid or not _is_alive(pid):
            raise HTTPException(status_code=409, detail="The training process is no longer running.")
        try:
            os.killpg(pid, signal.SIGSTOP)
        except OSError as exc:
            raise HTTPException(status_code=409, detail="Could not pause the training process.") from exc
        current = _read_json(run_directory / "status.json", {})
        _write_json(run_directory / "status.json", {
            **current,
            "status": "paused",
            "paused_at": time.time(),
        })
        return _run_payload(run_directory)


@router.post("/runs/{run_id}/checkpoint")
def request_checkpoint(run_id: str) -> Dict[str, object]:
    """Ask a running Isaac Lab trainer to save a checkpoint at the end of its current iteration."""
    if not RUN_ID_PATTERN.fullmatch(run_id):
        raise HTTPException(status_code=400, detail="Invalid training run ID.")
    run_directory = RUNS_DIRECTORY / run_id
    if not run_directory.is_dir():
        raise HTTPException(status_code=404, detail="Training run not found.")
    payload = _run_payload(run_directory)
    if payload["config"].get("engine") != "isaaclab" or payload["status"].get("status") not in {"starting", "training"}:
        raise HTTPException(status_code=409, detail="Only a running Isaac Lab training can save a checkpoint.")
    (run_directory / "checkpoint.request").touch()
    return {"ok": True}


@router.post("/runs/{run_id}/cancel")
def cancel_training(run_id: str) -> Dict[str, object]:
    """Terminate an active trainer while retaining metrics and checkpoints."""
    if not RUN_ID_PATTERN.fullmatch(run_id):
        raise HTTPException(status_code=400, detail="Invalid training run ID.")
    run_directory = RUNS_DIRECTORY / run_id
    if not run_directory.is_dir():
        raise HTTPException(status_code=404, detail="Training run not found.")
    with manager_lock:
        payload = _run_payload(run_directory)
        state = payload["status"].get("status")
        if state not in {"starting", "training", "paused"}:
            return payload
        pid = int(_read_json(run_directory / "process.json", {}).get("pid", 0) or 0)
        if pid and _is_alive(pid):
            try:
                # A SIGSTOP-paused process cannot handle SIGTERM until it is
                # continued. The complete process group contains the wrapper
                # and Isaac/RSL-RL child, but no playback process.
                if state == "paused":
                    os.killpg(pid, signal.SIGCONT)
                os.killpg(pid, signal.SIGTERM)
                deadline = time.monotonic() + 8.0
                while _is_alive(pid) and time.monotonic() < deadline:
                    time.sleep(0.1)
                if _is_alive(pid):
                    os.killpg(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            except OSError as exc:
                raise HTTPException(status_code=409, detail="Could not cancel the training process.") from exc
        current = _read_json(run_directory / "status.json", {})
        _write_json(run_directory / "status.json", {
            **current,
            "status": "cancelled",
            "cancelled_at": time.time(),
            "error": None,
        })
        return _run_payload(run_directory)


@router.post("/runs/{run_id}/continue")
def continue_training(run_id: str) -> Dict[str, object]:
    """Resume a SIGSTOP-paused trainer without replacing its state or metrics."""
    if not RUN_ID_PATTERN.fullmatch(run_id):
        raise HTTPException(status_code=400, detail="Invalid training run ID.")
    run_directory = RUNS_DIRECTORY / run_id
    if not run_directory.is_dir():
        raise HTTPException(status_code=404, detail="Training run not found.")
    with manager_lock:
        payload = _run_payload(run_directory)
        if payload["status"].get("status") != "paused":
            return payload
        pid = int(_read_json(run_directory / "process.json", {}).get("pid", 0) or 0)
        if not pid or not _is_alive(pid):
            raise HTTPException(status_code=409, detail="The paused training process is no longer available. Resume from its latest checkpoint instead.")
        current = _read_json(run_directory / "status.json", {})
        _write_json(run_directory / "status.json", {
            **current,
            "status": "training",
            "continued_at": time.time(),
        })
        try:
            os.killpg(pid, signal.SIGCONT)
        except OSError as exc:
            _write_json(run_directory / "status.json", current)
            raise HTTPException(status_code=409, detail="Could not continue the training process.") from exc
        return _run_payload(run_directory)
