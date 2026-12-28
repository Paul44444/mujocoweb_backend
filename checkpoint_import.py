"""Turns a checkpoint from the website's storage into one this PC may open.

Usage: checkpoint_import.py <downloaded file> <destination>

PyTorch files can carry code that runs when they are opened. This reads only plain
numbers and text (``weights_only``) and writes a new file from them; anything else
is refused. Runs in Isaac Lab's Python, whose PyTorch has the hardened reader.
"""
import os
import sys

import torch

source, destination = sys.argv[1:3]
payload = torch.load(source, map_location="cpu", weights_only=True)
state = payload.get("model_state_dict") if isinstance(payload, dict) else None
if not state or not all(isinstance(name, str) and isinstance(value, torch.Tensor) for name, value in state.items()):
    sys.exit("not a policy checkpoint")
clean = {key: payload.get(key) for key in ("model_state_dict", "optimizer_state_dict", "iter", "infos")}
torch.save(clean, destination + ".next")
os.replace(destination + ".next", destination)
