"""Runs any RSL-RL trainer script and lets it save a checkpoint on request.

Usage: isaac_train_launcher.py <trainer script> [trainer arguments]

When the file named by CHECKPOINT_REQUEST_FILE appears, the running trainer saves
``model_<iteration>.pt`` at the end of the current iteration, in addition to its
regular checkpoints. It hooks into RSL-RL itself, so it works for every task.
"""
import importlib.abc
import importlib.util
import os
from pathlib import Path
import runpy
import sys

REQUEST = Path(os.environ.get("CHECKPOINT_REQUEST_FILE", "") or "/nonexistent")
TARGET = "rsl_rl.runners.on_policy_runner"


def save_on_request(runner) -> None:
    if not REQUEST.is_file():
        return
    REQUEST.unlink()
    name = f"model_{runner.current_learning_iteration}.pt"
    log_dir = getattr(runner, "log_dir", None) or runner.logger.log_dir
    temporary = os.path.join(log_dir, f"requested_{name}")
    try:
        runner.save(temporary)
        os.replace(temporary, os.path.join(log_dir, name))
        print(f"[checkpoint] saved {name}", flush=True)
    except Exception as error:  # noqa: BLE001 - never end a training because of an extra checkpoint
        print(f"[checkpoint] could not save {name}: {type(error).__name__}: {error}", flush=True)


def install(module) -> None:
    if not hasattr(module.OnPolicyRunner, "log"):  # RSL-RL 6: a separate logger writes the iteration
        create = module.OnPolicyRunner.__init__

        def __init__(self, *args, **kwargs):
            create(self, *args, **kwargs)
            write = self.logger.log

            def log(*log_args, **log_kwargs):
                result = write(*log_args, **log_kwargs)
                save_on_request(self)
                return result

            self.logger.log = log

        module.OnPolicyRunner.__init__ = __init__
        return
    original = module.OnPolicyRunner.log  # called once at the end of every iteration

    def log(self, *args, **kwargs):
        result = original(self, *args, **kwargs)
        save_on_request(self)
        return result

    module.OnPolicyRunner.log = log


class Hook(importlib.abc.MetaPathFinder):
    """Patches RSL-RL when the trainer imports it; importing it earlier would disturb Isaac Sim's start."""

    def find_spec(self, name, path=None, target=None):
        if name != TARGET:
            return None
        sys.meta_path.remove(self)
        spec = importlib.util.find_spec(name)
        if spec and spec.loader:
            execute = spec.loader.exec_module

            def exec_module(module):
                execute(module)
                try:
                    install(module)
                except AttributeError as error:
                    print(f"[checkpoint] not available with this RSL-RL version: {error}", flush=True)

            spec.loader.exec_module = exec_module
        return spec


if __name__ == "__main__":
    script = sys.argv[1]
    sys.argv = sys.argv[1:]
    sys.path[0] = str(Path(script).resolve().parent)
    sys.meta_path.insert(0, Hook())
    runpy.run_path(script, run_name="__main__")
