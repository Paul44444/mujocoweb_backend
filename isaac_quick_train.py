"""Run Isaac Lab's official RSL-RL trainer with the quick cart-pole registered.

Kept separate from isaac_vision_train.py so it works anywhere Isaac Lab is
installed (home PC or a RunPod pod): the Isaac Lab location comes from
ISAACLAB_ROOT and no labware/vision modules or local assets are imported.
"""
from pathlib import Path
import os
import sys

root = Path(os.environ.get("ISAACLAB_ROOT", "/home/paul/IsaacLab"))
script = root / "scripts" / "reinforcement_learning" / "rsl_rl" / "train.py"
sys.path.insert(0, str(script.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
source = script.read_text(encoding="utf-8")
marker = "import isaaclab_tasks  # noqa: F401"
if marker not in source:
    raise RuntimeError("Isaac Lab train.py registration marker changed")
source = source.replace(marker, marker + "\nimport isaac_quick_cartpole_task  # register quick-learning cart-pole", 1)
exec(compile(source, str(script), "exec"), {"__name__": "__main__", "__file__": str(script)})
