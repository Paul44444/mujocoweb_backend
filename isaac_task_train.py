"""Train any task of the catalog with Isaac Lab's official RSL-RL trainer.

``ISAAC_TASK_KEY`` names the task; its module is imported so its environments
are registered. Nothing task-specific belongs here, so new tasks need no
launcher of their own, on this PC or on a RunPod pod.
"""
from pathlib import Path
import os
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import task_catalog  # noqa: E402

task = task_catalog.get(os.environ["ISAAC_TASK_KEY"])
if task is None:
    raise SystemExit(f"Unknown task {os.environ['ISAAC_TASK_KEY']}")
root = Path(os.environ.get("ISAACLAB_ROOT", "/home/paul/IsaacLab"))
script = root / "scripts" / "reinforcement_learning" / "rsl_rl" / "train.py"
sys.path.insert(0, str(script.parent))
source = script.read_text(encoding="utf-8")


def patch(old: str, new: str) -> None:
    global source
    if old not in source:
        raise RuntimeError(f"Isaac Lab train.py changed: {old!r} not found")
    source = source.replace(old, new, 1)


marker = "import isaaclab_tasks  # noqa: F401"
patch(marker, marker + "\nimport isaac_rsl_compat" + (f"\nimport {task['module']}  # register the task" if task.get("module") else ""))
patch("    # create isaac environment", "    isaac_rsl_compat.finish(agent_cfg)\n    # create isaac environment")
if task.get("synchronized_episodes"):
    patch("init_at_random_ep_len=True", "init_at_random_ep_len=False")
exec(compile(source, str(script), "exec"), {"__name__": "__main__", "__file__": str(script)})
