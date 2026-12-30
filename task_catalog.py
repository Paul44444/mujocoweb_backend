"""The one list of Isaac Lab tasks. Everything else reads it.

A task exists because its file exists:

* ``tasks/<id>.json`` describes a task (title, module, environment ids, ...), or
* an ``isaac_<id>_task.py`` that registers ``Isaac-...-v0`` environments and is
  not mentioned by any description is picked up by itself.

The website, the live simulation, training on this PC, training on RunPod and
the code editor all use this catalog, so a new file is enough to add a task
everywhere. Standard library only and Python 3.8: it also runs in RunPod pods.

Description fields (all optional except ``play_env``):
  title, detail, name      texts on the website (``name`` is the longer one)
  row, row_detail          environment row on the board; based_on, tags, seconds
  order                    position on the board
  module                   Python module that registers the environments
  play_env                 environment shown in the live simulation
  train_env, experiment    set for tasks with a learning objective
  trainer                  own launch script; default is isaac_task_train.py
  iterations, envs         suggested training size
  synchronized_episodes    true when all environments must reset together
  camera                   {"target": [x, y, z], "orbit": [azimuth, elevation, distance]}
  live_device              "cpu": physics of the live simulation on the CPU (one robot, many solver steps)
  files                    further files or folders the task needs (relative paths)
  runtime                  "isaaclab3" for tasks that need Isaac Lab 3 (cloth); default is the first installation
  policies_from            other tasks whose policies fit this one (same observations and actions)
  default_checkpoint       run/model of the policy that plays when the task is opened, if it is on this PC
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
from pathlib import Path
import re
import subprocess
import time
from typing import Dict, List, Optional

ROOT = Path(__file__).resolve().parent
TASK_ID = re.compile(r"^[a-z][a-z0-9_]{0,47}$")
ENV_ID = re.compile(r"""["'](Isaac-[A-Za-z0-9-]+-v\d+)["']""")
IMPORT = re.compile(r"^\s*(?:from|import)\s+(isaac_[a-z0-9_]+)", re.MULTILINE)
ASSET = re.compile(r"""["']([A-Za-z0-9_./-]+\.(?:usda?|usdc|usdz|json|stl|obj|png|jpg|yaml|npz))["']""")
MAX_BUNDLE = 3_000_000  # bytes; the website's functions accept about 4.5 MB per request


def _read(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return ""


def _described() -> Dict[str, dict]:
    result = {}
    for path in sorted((ROOT / "tasks").glob("*.json")):
        try:
            entry = json.loads(_read(path))
        except ValueError:
            continue
        module = entry.get("module") if isinstance(entry, dict) else None
        if not isinstance(entry, dict) or not TASK_ID.match(path.stem) or not entry.get("play_env"):
            continue
        if module and not (ROOT / f"{module}.py").is_file():
            continue  # described, but its code is not on this machine
        result[path.stem] = {**entry, "id": path.stem, "manifest": f"tasks/{path.name}"}
    return result


def _discovered(known: Dict[str, dict]) -> Dict[str, dict]:
    claimed = {entry.get("module") for entry in known.values()}
    result = {}
    for path in sorted(ROOT.glob("isaac_*_task.py")):
        task = path.stem[len("isaac_"):-len("_task")]
        if path.stem in claimed or task in known or not TASK_ID.match(task):
            continue
        text = _read(path)
        ids = list(dict.fromkeys(ENV_ID.findall(text)))
        play = [name for name in ids if "-Play-" in name]
        train = [name for name in ids if "-Play-" not in name]
        if not ids or "register" not in text:
            continue
        title = task.replace("_", " ").capitalize()
        summary = re.search(r'^\s*(?:"""|\'\'\')\s*([^\n]+)', text)
        experiment = re.search(r"""experiment_name\s*=\s*["']([\w-]+)["']""", text)
        entry = {"id": task, "title": title, "name": title, "module": path.stem,
                 "detail": summary.group(1).strip(" .\"'")[:90] if summary else "New task",
                 "play_env": (play or train)[0]}
        if train and "rsl_rl_cfg_entry_point" in text and experiment:
            entry.update(train_env=train[0], experiment=experiment.group(1))
        result[task] = entry
    return result


def catalog() -> Dict[str, dict]:
    """All tasks by id, read fresh so new files count without a restart."""
    tasks = _described()
    tasks.update(_discovered(tasks))
    for entry in tasks.values():
        entry["trainable"] = bool(entry.get("train_env") and entry.get("experiment"))
        entry.setdefault("title", entry["id"].replace("_", " ").capitalize())
        entry.setdefault("name", entry["title"])
        entry.setdefault("detail", "")
        entry.setdefault("row", "New tasks")
        entry.setdefault("iterations", 300)
        entry.setdefault("envs", 256)
    return dict(sorted(tasks.items(), key=lambda item: (item[1].get("order", 1000), item[0])))


def runtime(entry: Optional[dict]) -> Optional[dict]:
    """Installation a task needs besides the usual one, else None: its folder and its Python."""
    if not entry or entry.get("runtime") != "isaaclab3":
        return None
    root = Path(os.environ.get("ISAACLAB3_ROOT", "/home/paul/IsaacLab31"))
    return {"root": root, "python": Path(os.environ.get("ISAACLAB3_PYTHON", str(root / ".venv" / "bin" / "python"))),
            "live_worker": ROOT / "isaac3_web_worker.py"}


def get(task: str) -> Optional[dict]:
    return catalog().get(task)


def public() -> List[dict]:
    fields = ("id", "title", "name", "detail", "row", "row_detail", "based_on", "tags", "seconds", "trainable", "iterations", "envs")
    return [{key: entry[key] for key in fields if key in entry} for entry in catalog().values()]


def task_files(task: str) -> List[str]:
    """Every project file the task uses: description, modules it imports, named assets."""
    entry = get(task)
    if entry is None:
        return []
    found: List[str] = []
    queue = [name for name in (entry.get("manifest"), entry.get("trainer")) if name]
    if entry.get("module"):
        queue.append(f"{entry['module']}.py")
    queue.extend(entry.get("files", []))
    while queue:
        name = queue.pop(0)
        path = (ROOT / name).resolve()
        if name in found or ROOT not in path.parents or any(part.startswith(".") for part in Path(name).parts):
            continue
        if path.is_dir():
            queue.extend(str(item.relative_to(ROOT)) for item in sorted(path.rglob("*")) if item.is_file())
            continue
        if not path.is_file():
            continue
        found.append(name)
        if path.suffix == ".py":
            text = _read(path)
            queue.extend(f"{module}.py" for module in IMPORT.findall(text))
            for asset in ASSET.findall(text):
                queue.extend((asset, f"assets/{asset}", f"assets/labware/{asset}"))
    return found


def _published() -> Dict[str, str]:
    """path -> git blob hash of what RunPod pods download (the pushed main branch)."""
    try:
        listing = subprocess.run(["git", "ls-tree", "-r", "origin/main"], cwd=str(ROOT), stdout=subprocess.PIPE,
                                 stderr=subprocess.DEVNULL, timeout=20, check=True).stdout.decode("utf-8", "replace")
    except (OSError, subprocess.SubprocessError):
        return {}
    result = {}
    for line in listing.splitlines():
        meta, _, name = line.partition("\t")
        result[name] = meta.split()[2]
    return result


def bundle(task: str, secret: bytes, extra: Optional[Dict[str, bytes]] = None) -> Optional[dict]:
    """Files of a task that differ from the published code, signed for the website's GPU broker.

    ``extra`` files (a checkpoint to continue, demonstrations) are always sent along.
    None when a pod already gets everything from the repository. The signature proves the
    code comes from this PC: nobody else can make a rented GPU run their files.
    """
    published = _published()
    files = {name: base64.b64encode(data).decode("ascii") for name, data in (extra or {}).items()}
    size = sum(len(data) for data in (extra or {}).values())
    for name in task_files(task):
        data = (ROOT / name).read_bytes()
        if published.get(name) == hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest():
            continue
        size += len(data)
        files[name] = base64.b64encode(data).decode("ascii")
    if not files:
        return None
    if size > MAX_BUNDLE:
        raise ValueError(f"The new files of this task are {size / 1e6:.1f} MB; at most 3 MB can be sent along with a training.")
    payload = json.dumps({"task": task, "files": files, "created": int(time.time())}, sort_keys=True)
    return {"payload": payload, "signature": hmac.new(secret, payload.encode("utf-8"), hashlib.sha256).hexdigest()}


def unpack(files: Dict[str, str], destination: Path) -> None:
    """Write bundle files into a private code copy (replacing links instead of writing through them)."""
    root = destination.resolve()
    for name, content in files.items():
        parts = Path(name).parts
        if Path(name).is_absolute() or not parts or any(part.startswith(".") for part in parts):
            raise ValueError(f"unsafe path {name}")
        path = root.joinpath(*parts)
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists() or path.is_symlink():
            path.unlink()
        path.write_bytes(base64.b64decode(content))
