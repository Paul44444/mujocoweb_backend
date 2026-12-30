"""Installs Isaac Lab 3 (without Isaac Sim) into a folder. Used on rented GPUs.

Usage: isaac3_install.py <folder>

Fetches the fixed release and the exact package versions of its lock file, the
same ones the home PC uses. Standard library only.
"""
import io
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.request

VERSION = "v3.1.0"
UV = f"https://github.com/astral-sh/uv/releases/latest/download/uv-{platform.machine()}-unknown-linux-gnu.tar.gz"
SOURCE = f"https://codeload.github.com/isaac-sim/IsaacLab/tar.gz/refs/tags/{VERSION}"


def fetch(url, destination, keep=lambda name: True):
    with urllib.request.urlopen(url, timeout=600) as response:
        data = response.read()
    destination.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as archive:
        for member in archive.getmembers():
            name = member.name.partition("/")[2]
            if not name or not keep(name) or ".." in Path(name).parts or member.islnk() or (member.issym() and (os.path.isabs(member.linkname) or ".." in Path(member.linkname).parts)):
                continue
            member.name = name
            archive.extract(member, destination)


try:
    driver = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], stdout=subprocess.PIPE, check=True, timeout=30).stdout.decode().split()[0]
except (OSError, subprocess.SubprocessError, IndexError):
    driver = "999"  # unknown: just try
if int(driver.split(".")[0]) < 580:
    sys.exit(f"[install] This machine's NVIDIA driver ({driver}) is too old for the cloth physics, which needs 580 or newer. Give this GPU back and rent another one.")
root = Path(sys.argv[1]).resolve()
started = time.time()
part = root.with_name(root.name + ".part")
shutil.rmtree(part, ignore_errors=True)
print(f"[install] Downloading Isaac Lab {VERSION}", flush=True)
fetch(SOURCE, part)
fetch(UV, part / ".uv")
print(f"[install] Installing its packages (about 7 GB) after {time.time() - started:.0f} s", flush=True)
environment = {**os.environ, "UV_CACHE_DIR": str(part / ".uv-cache"), "UV_PYTHON_INSTALL_DIR": str(root.parent / "python"), "UV_LINK_MODE": "hardlink"}
for name in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV", "LD_LIBRARY_PATH", "CONDA_PREFIX"):  # Isaac Sim's Python sets some of them
    environment.pop(name, None)
part.rename(root)  # the environment remembers its folder, so it is created in the final place
environment["UV_CACHE_DIR"] = str(root / ".uv-cache")
result = subprocess.run([str(root / ".uv" / "uv"), "sync", "--extra", "rsl-rl", "--frozen", "--no-progress"], cwd=str(root), env=environment, check=False)
if result.returncode:
    shutil.rmtree(root, ignore_errors=True)
    sys.exit(result.returncode)
shutil.rmtree(root / ".uv-cache", ignore_errors=True)
print(f"[install] Isaac Lab {VERSION} is ready after {time.time() - started:.0f} s", flush=True)
