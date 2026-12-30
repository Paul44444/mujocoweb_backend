"""Trains a task of the catalog with Isaac Lab 3's own trainer (cloth physics, without Isaac Sim).

Started through isaac_train_launcher.py by isaac_training_worker.py, on this PC and on RunPod.
"""
import importlib
import os
import sys

import warp as wp

# As in Isaac Lab's train.py: must be set before anything defines physics kernels, and halves their compile time.
wp.config.enable_backward = False

if os.environ.get("ISAAC_TASK_MODULE"):
    importlib.import_module(os.environ["ISAAC_TASK_MODULE"])  # registers the task's environments

from isaaclab_rl.entrypoints import run_train_cli  # noqa: E402

print("The cloth physics is compiled on the first start; the curve begins with the first iteration.", flush=True)
raise SystemExit(run_train_cli(["--rl_library", "rsl_rl", *sys.argv[1:]]))
