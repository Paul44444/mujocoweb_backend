"""Task-scoped file view for the code editor.

For the task that is loaded in the live simulation, list
  * own files: used only by this task,
  * shared files: also used by other tasks (with the list of those tasks),
  * engine files: run every task of the engine.
Shared files are found from the imports, so the view stays right when the code
changes. Nothing is moved or copied; this is only a view.
"""
from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import task_catalog

ROOT = Path(__file__).resolve().parent
ROBOHIVE = Path("/home/paul/robohive")
HANDS = "robohive/envs/hands"
LIFT = "isaac-lift-task"

TASK_NAMES = {
    "state": "Cube Lift · State",
    "vision": "Cube Lift · Vision",
    "labware_lift": "Stage 1 · Lift test tube",
    "graspgen": "GraspGenX tube pick",
    "labware": "Stage 2 · Place in rack",
    "rack_insert": "Upright tube → rack hole",
    "rack_vision": "Vision · Tube → rack",
    "rack_five": "Five tubes + incubator",
    "incubator": "Rack → incubator",
    "cell_lab": "Cube lift in the lab",
    "cell_lab_incubator": "Lab · Tube → incubator",
    "relocate": "Relocate",
    "hammer": "Hammer",
    "door": "Door",
    "pen": "Pen",
}

# Entry files per task (editor file ids). Their isaac_* imports are added automatically.
ISAAC_ENTRIES: Dict[str, List[str]] = {
    "state": [f"{LIFT}:lift_env_cfg.py", f"{LIFT}:config/franka/joint_pos_env_cfg.py"],
    "vision": ["isaac-web:isaac_vision_task.py", "isaac-web:isaac_vision_train.py"],
    "labware_lift": ["isaac-web:isaac_labware_task.py"],
    "graspgen": ["isaac-web:isaac_graspgen_task.py", "isaac-web:isaac_graspgen_controller.py",
                 "isaac-web:graspgenx_prepare.py", "isaac-web:test_graspgen_pickup.py", "isaac-web:GRASPGENX_PICKUP.md"],
    "labware": ["isaac-web:isaac_labware_task.py"],
    "rack_insert": ["isaac-web:isaac_rack_insert_task.py", "isaac-web:isaac_rack_controller.py",
                    "isaac-web:test_rack_controller.py", "isaac-web:test_rack_insert_physics.py",
                    "isaac-web:build_rack_insert_asset.py"],
    "rack_vision": ["isaac-web:isaac_rack_vision_task.py", "isaac-web:isaac_rack_vision_controller.py",
                    "isaac-web:test_rack_vision.py", "isaac-web:test_rack_perception.py"],
    "rack_five": ["isaac-web:isaac_rack_five_task.py", "isaac-web:test_rack_five_physics.py",
                  "isaac-web:build_incubator_asset.py"],
    "incubator": ["isaac-web:isaac_incubator_task.py", "isaac-web:isaac_incubator_controller.py",
                  "isaac-web:test_incubator_loading.py", "isaac-web:build_centrifuge_asset.py"],
    "cell_lab": ["isaac-web:isaac_cell_lab_task.py", "isaac-web:isaac_cell_lab_controller.py",
                 "isaac-web:isaac_cell_lab_render.py", "isaac-web:test_cell_lab.py", "isaac-web:CELL_LAB.md"],
    "cell_lab_incubator": ["isaac-web:isaac_cell_lab_incubator_task.py", "isaac-web:isaac_cell_lab_incubator_controller.py",
                           "isaac-web:test_cell_lab_incubator.py"],
}
CLOTH = "isaac3-lift-task:config/franka_soft"
ISAAC_ENTRIES["cloth_lift"] = ["isaac-web:tasks/cloth_lift.json", f"{CLOTH}/franka_cloth_env_cfg.py", f"{CLOTH}/franka_soft_env_cfg.py",
                               f"{CLOTH}/agents/rsl_rl_ppo_cfg.py"]
ISAAC_ENTRIES["cloth_cotton"] = ["isaac-web:tasks/cloth_cotton.json", "isaac-web:isaac_cotton_task.py", "isaac-web:isaac_cloth_solver.py", *ISAAC_ENTRIES["cloth_lift"][1:]]
for _task in ("sew_align", "sew_seam"):
    ISAAC_ENTRIES[_task] = [f"isaac-web:tasks/{_task}.json", "isaac-web:isaac_sewing_tasks.py", "isaac-web:isaac_cotton_task.py", "isaac-web:isaac_cloth_solver.py"]
ISAAC3_ENGINE = ["isaac-web:isaac3_web_worker.py", "isaac-web:isaac3_train.py", "isaac-web:isaac_training_worker.py"]
ISAAC_ENGINE = ["isaac-web:isaac_web_worker.py", "isaac-web:isaac_training_worker.py",
                "isaac-franka-robot:franka.py"]

MUJOCO_ENTRIES: Dict[str, List[str]] = {
    "relocate": [f"live-robohive:{HANDS}/relocate_v1.py", f"live-robohive:{HANDS}/assets/DAPG_relocate.xml",
                 "dapg:relocate_clean.xml"],
    "hammer": [f"live-robohive:{HANDS}/hammer_v1.py", f"live-robohive:{HANDS}/assets/DAPG_hammer.xml"],
    "door": [f"live-robohive:{HANDS}/door_v1.py", f"live-robohive:{HANDS}/assets/DAPG_door.xml"],
    "pen": [f"live-robohive:{HANDS}/pen_v1.py", f"live-robohive:{HANDS}/assets/DAPG_pen.xml"],
}
MUJOCO_SHARED = [f"live-robohive:{HANDS}/assets/DAPG_Adroit.xml", f"live-robohive:{HANDS}/assets/DAPG_assets.xml",
                 f"live-robohive:{HANDS}/__init__.py"]
MUJOCO_ENGINE = ["dapg:server.py", "dapg:muj1.py"]

IMPORT = re.compile(r"^\s*(?:from|import)\s+(isaac_[a-z0-9_]+)", re.MULTILINE)


def _entries() -> Dict[str, List[str]]:
    """Entry files of every task: the hand-picked ones above, the catalog for all others."""
    result = dict(ISAAC_ENTRIES)
    for task, entry in task_catalog.catalog().items():
        files = [name for name in (f"{entry['module']}.py" if entry.get("module") else None, entry.get("manifest")) if name]
        result.setdefault(task, [f"isaac-web:{name}" for name in files])
        TASK_NAMES.setdefault(task, entry["title"])
    return result


def _path(file_id: str, roots: Dict[str, Path]) -> Optional[Path]:
    root_id, _, relative = file_id.partition(":")
    root = roots.get(root_id)
    path = (root / relative) if root else None
    return path if path and path.is_file() else None


@lru_cache(maxsize=1)
def _isaac_closure(stamp: Tuple[float, ...]) -> Dict[str, List[str]]:
    """task -> all isaac-web files it uses (entries plus transitive isaac_* imports)."""
    del stamp  # only part of the cache key: changes when any isaac_* file changes
    result: Dict[str, List[str]] = {}
    for task, entries in _entries().items():
        seen: List[str] = []
        queue = list(entries)
        while queue:
            file_id = queue.pop(0)
            if file_id in seen:
                continue
            seen.append(file_id)
            if not file_id.startswith("isaac-web:") or not file_id.endswith(".py"):
                continue
            path = ROOT / file_id.partition(":")[2]
            try:
                text = path.read_text(encoding="utf-8")
            except OSError:
                continue
            if "manipulation.lift" in text:  # builds on Isaac Lab's own lift task config
                queue.extend(ISAAC_ENTRIES["state"])
            for module in IMPORT.findall(text):
                if (ROOT / f"{module}.py").is_file():
                    queue.append(f"isaac-web:{module}.py")
        result[task] = seen
    return result


def task_files(engine: str, task: str, roots: Dict[str, Path]) -> dict:
    if engine == "isaaclab":
        stamp = tuple(p.stat().st_mtime for p in sorted([*ROOT.glob("isaac_*.py"), *ROOT.glob("tasks/*.json")]))
        closure = _isaac_closure(stamp)
        engine_files = ISAAC3_ENGINE if task_catalog.runtime(task_catalog.get(task)) else ISAAC_ENGINE
    elif engine == "mujoco":
        closure = {name: list(entries) + MUJOCO_SHARED for name, entries in MUJOCO_ENTRIES.items()}
        engine_files = MUJOCO_ENGINE
    else:
        raise KeyError("Unknown engine")
    if task not in closure:
        raise KeyError("Unknown task")

    def entry(file_id: str) -> Optional[dict]:
        path = _path(file_id, roots)
        if path is None:
            return None
        return {"id": file_id, "name": path.name, "path": file_id.partition(":")[2]}

    own, shared = [], []
    for file_id in closure[task]:
        item = entry(file_id)
        if item is None:
            continue
        users = [other for other, files in closure.items() if file_id in files and other != task]
        if users:
            item["usedBy"] = [TASK_NAMES.get(u, u) for u in users]
            shared.append(item)
        else:
            own.append(item)
    return {
        "engine": engine,
        "task": task,
        "taskName": TASK_NAMES.get(task, task),
        "own": own,
        "shared": shared,
        "engineFiles": [item for item in (entry(f) for f in engine_files) if item],
    }
