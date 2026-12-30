"""Persistent Isaac Lab renderer for the public web demo.

The worker deliberately runs in Isaac Lab's own Python environment.  It keeps
Isaac Sim warm and publishes the newest JPEG plus lightweight metadata through
atomic files.  The FastAPI process can therefore remain in the DAPG/MuJoCo
environment and relay either engine through the same browser WebSocket.
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import socket
import time

clean_environment = os.environ.copy()  # before Isaac Sim adds its own library paths

from isaaclab.app import AppLauncher
import faulthandler

faulthandler.register(signal.SIGUSR1, all_threads=True)


def notify_service(message: str) -> None:
    """Only acknowledge health from the rendering loop, never a timer thread."""
    address = os.environ.get("NOTIFY_SOCKET")
    if not address:
        return
    if address.startswith("@"):
        address = "\0" + address[1:]
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as notifier:
            notifier.sendto(message.encode(), address)
    except OSError:
        pass


parser = argparse.ArgumentParser(description="Warm Isaac Lab web renderer")
parser.add_argument("--output-directory", default="/tmp/mujocoweb-isaac")
parser.add_argument("--task", default="Isaac-Lift-Cube-Franka-v0")
parser.add_argument("--jpeg-quality", type=int, default=86)
parser.add_argument("--max-fps", type=float, default=20.0)
parser.add_argument("--training-max-fps", type=float, default=12.0)
parser.add_argument("--desktop", action="store_true", help="Open Isaac Sim as a local desktop window")
parser.add_argument("--task-mode")
parser.add_argument("--selection-directory")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import task_catalog  # noqa: E402  (the one list of tasks)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.enable_cameras = True
args.headless = not args.desktop

launcher = AppLauncher(args)
simulation_app = launcher.app

# Isaac/Omniverse modules must be imported only after AppLauncher.
import gymnasium as gym
import numpy as np
import omni.usd
from PIL import Image
import torch

import isaaclab.sim as sim_utils
from isaaclab_assets.robots import KUKA_ALLEGRO_CFG
from isaaclab.controllers import DifferentialIKController, DifferentialIKControllerCfg
from isaaclab.sensors import CameraCfg
import isaaclab.utils.math as math_utils
import isaaclab_tasks  # noqa: F401
import isaac_vision_task
import isaac_labware_task  # noqa: F401
import isaac_rack_insert_task  # noqa: F401
from isaaclab_tasks.utils import parse_env_cfg
from isaacsim.core.utils.stage import create_new_stage
import isaac_cell_lab_render
import isaac_fast_load

# Identical scene, much faster load (verified attribute-for-attribute).
isaac_fast_load.install_usd_path_cache()
isaac_cell_lab_render.split_material_meshes = isaac_fast_load.split_material_meshes_fast


output_directory = Path(args.output_directory)
output_directory.mkdir(parents=True, exist_ok=True)
frame_path = output_directory / "frame.jpg"
vision_frame_path = output_directory / "vision_frame.jpg"
metadata_path = output_directory / "metadata.json"
status_path = output_directory / "status.json"
control_directory = output_directory / "commands"
training_runs_directory = Path(__file__).resolve().parent / "web_training_runs"
control_directory.mkdir(parents=True, exist_ok=True)
selection_directory = Path(args.selection_directory) if args.selection_directory else output_directory
policy_selection_path = selection_directory / "selected_policy.json"
task_selection_path = selection_directory / "selected_task.json"
task_mode = args.task_mode or "state"
if args.task_mode is None:
    try:
        selected_task = json.loads(task_selection_path.read_text(encoding="utf-8"))
        if task_catalog.get(str(selected_task.get("task"))):
            task_mode = selected_task["task"]
    except (OSError, ValueError, TypeError):
        pass


def read_policy_selection():
    """Path and id of the policy the website selected, or (None, None)."""
    try:
        selection = json.loads(policy_selection_path.read_text(encoding="utf-8"))
        path = Path(selection.get("path") or "")
    except (OSError, ValueError, TypeError, AttributeError):
        return None, None
    return (path, selection.get("id")) if path.is_file() else (None, None)


checkpoint_path, checkpoint_id = read_policy_selection()
stopping = False
simulation_paused = False
demo_directory = Path(os.environ.get("ISAAC_DEMO_DIRECTORY", Path.home() / ".local/share/mujocoweb/demos"))
demo_directory.mkdir(parents=True, exist_ok=True)


def atomic_write(path: Path, data: bytes) -> None:
    temporary = path.with_suffix(path.suffix + ".next")
    temporary.write_bytes(data)
    os.replace(temporary, path)


def atomic_json(path: Path, data: dict) -> None:
    atomic_write(path, json.dumps(data, separators=(",", ":")).encode("utf-8"))


def stop_worker(_signum: int, _frame: object) -> None:
    global stopping
    stopping = True


def playback_mode(actor):
    return "reference_controller" if getattr(actor, "web_reference_control", False) else ("trained_policy" if actor else "scripted_preview")


def observation_normalizer(model_state):
    """Mean and scale of a policy trained with observation normalization, else None."""
    for prefix in ("actor_obs_normalizer.", "obs_normalizer."):
        if prefix + "_mean" in model_state:
            return model_state[prefix + "_mean"].cpu(), model_state[prefix + "_std"].cpu() + 1.0e-2
    return None


def elu_layers(model_state):
    keys = sorted((key for key in model_state if key.startswith("actor.") and key.endswith(".weight")),
                  key=lambda key: int(key.split(".")[1]))
    layers = []
    for index, key in enumerate(keys):
        layer = torch.nn.Linear(model_state[key].shape[1], model_state[key].shape[0])
        layer.weight.data.copy_(model_state[key].cpu())
        layer.bias.data.copy_(model_state[key[:-len("weight")] + "bias"].cpu())
        layers.extend([layer] if index == len(keys) - 1 else [layer, torch.nn.ELU()])
    return torch.nn.Sequential(*layers)


class RecurrentActor(torch.nn.Module):
    """Playback of an RSL-RL policy with an LSTM or GRU in front of its layers."""

    web_demo_control = False

    def __init__(self, model_state):
        super().__init__()
        weights = {key[len("memory_a.rnn."):]: value.cpu() for key, value in model_state.items() if key.startswith("memory_a.rnn.")}
        first = weights["weight_ih_l0"]
        hidden = weights["weight_hh_l0"].shape[1]
        kind = {4: torch.nn.LSTM, 3: torch.nn.GRU}[first.shape[0] // hidden]
        self.rnn = kind(first.shape[1], hidden, num_layers=sum(key.startswith("weight_ih_l") for key in weights))
        self.rnn.load_state_dict(weights)
        self.layers = elu_layers(model_state)
        self.normalizer = observation_normalizer(model_state)
        self.memory = None

    def reset(self):
        self.memory = None

    def forward(self, observations):
        if self.normalizer:
            observations = (observations - self.normalizer[0]) / self.normalizer[1]
        output, self.memory = self.rnn(observations.unsqueeze(0), self.memory)
        return self.layers(output.squeeze(0))


def load_actor(checkpoint: Path) -> torch.nn.Module:
    """Load only the compact playback actor, avoiding the training-time RSL wrapper."""
    if checkpoint.suffix == ".json":
        if json.loads(checkpoint.read_text()).get("controller") == "cell_lab_incubator_ik":
            from isaac_cell_lab_incubator_controller import CellLabIncubatorController
            return CellLabIncubatorController(env)
        if json.loads(checkpoint.read_text()).get("controller") == "cell_lab_cube_ik":
            from isaac_cell_lab_controller import CellLabCubeController
            return CellLabCubeController(env)
        if json.loads(checkpoint.read_text()).get("controller") == "incubator_loading_ik":
            from isaac_incubator_controller import IncubatorLoadingController
            return IncubatorLoadingController(env)
        if json.loads(checkpoint.read_text()).get("controller") == "rack_insertion_rgbd":
            from isaac_rack_vision_controller import VisionRackController
            return VisionRackController(env)
        if json.loads(checkpoint.read_text()).get("controller") == "rack_insertion_ik":
            from isaac_rack_controller import RackInsertionController
            return RackInsertionController(env)
        from isaac_graspgen_controller import GraspGenTubeController
        return GraspGenTubeController(env, checkpoint)
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model_state = payload["model_state_dict"]
    actor_state = {key.removeprefix("actor."): value.cpu() for key, value in model_state.items() if key.startswith("actor.")}
    if any(key.startswith("memory_a.") for key in model_state):
        return RecurrentActor(model_state).eval()
    linear_keys = sorted(
        (key for key in actor_state if key.endswith(".weight")),
        key=lambda key: int(key.split(".", 1)[0]),
    )
    layers = []
    for layer_index, key in enumerate(linear_keys):
        output_size, input_size = actor_state[key].shape
        layers.append(torch.nn.Linear(input_size, output_size))
        if layer_index < len(linear_keys) - 1:
            layers.append(torch.nn.ELU())
    actor = torch.nn.Sequential(*layers)
    actor.load_state_dict(actor_state)
    normalizer = observation_normalizer(model_state)
    if normalizer:
        actor.register_forward_pre_hook(lambda module, inputs: ((inputs[0] - normalizer[0]) / normalizer[1],))
    actor.web_demo_control = bool((payload.get("infos") or {}).get("demo_control", False))
    if (payload.get("infos") or {}).get("demo_duration"):
        duration = float(payload["infos"]["demo_duration"])
        def mask_previous_action(module, inputs):
            observations = inputs[0].clone()
            observations[:, -8:] = 0.0
            observations[:, -8] = min(1.0, globals().get("step", 0) * 0.02 / duration)
            return (observations,)
        actor.register_forward_pre_hook(mask_previous_action)
    actor.eval()
    return actor


def run_other_runtime(task: str) -> str | None:
    """Live view of a task that needs another Isaac Lab installation: its own worker shows it.

    Returns the task selected next, or None when this service is stopped.
    Isaac Sim stays loaded here, so switching back is quick.
    """
    environment = {key: value for key, value in clean_environment.items() if key not in {"NOTIFY_SOCKET", "WATCHDOG_USEC", "WATCHDOG_PID"}}
    environment.setdefault("CUDA_VISIBLE_DEVICES", "0")
    pause = 5.0
    while not stopping:
        installation = task_catalog.runtime(task_catalog.get(task))
        if installation is None:
            return task
        atomic_json(status_path, {"status": "starting", "task": task})
        print(f"Starting the {installation['root'].name} live view for {task}", flush=True)
        started = time.time()
        error = "The live view of this task stopped"
        try:
            child = subprocess.Popen(
                [str(installation["python"]), "-u", str(installation["live_worker"]), "--task-mode", task,
                 "--output-directory", str(output_directory), "--selection-directory", str(selection_directory),
                 "--jpeg-quality", str(args.jpeg_quality)],
                cwd=str(installation["root"]), env=environment, stdin=subprocess.DEVNULL)
        except OSError as exc:
            child, error = None, f"Isaac Lab 3 could not be started: {exc}"
        while child is not None and child.poll() is None:
            if stopping:
                child.terminate()
                try:
                    child.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    child.kill()
                return None
            try:
                last_sign = metadata_path.stat().st_mtime
            except OSError:
                last_sign = 0.0
            # The first start compiles the cloth physics (several minutes); later the images are the sign of life.
            if time.time() - last_sign < 60 or time.time() - started < 900 and last_sign < started:
                notify_service("READY=1\nWATCHDOG=1")
            else:
                print("The live view no longer draws; restarting it", flush=True)
                child.kill()
                child.wait()
            time.sleep(0.25)
        try:
            selected = json.loads(task_selection_path.read_text(encoding="utf-8")).get("task")
        except (OSError, ValueError):
            selected = task
        if selected != task and task_catalog.get(str(selected)):
            return selected
        for command_path in control_directory.glob("*.json"):
            command_path.unlink(missing_ok=True)  # meant for the view that ended
        atomic_json(status_path, {"status": "error", "task": task, "error": error})
        waited_until = time.time() + pause
        pause = 5.0 if time.time() - started > 300 else min(60.0, pause * 2)
        while time.time() < waited_until and not stopping:
            notify_service("READY=1\nWATCHDOG=1")
            time.sleep(0.5)
    return None


signal.signal(signal.SIGTERM, stop_worker)
signal.signal(signal.SIGINT, stop_worker)
atomic_json(status_path, {"status": "starting", "task": task_mode})

env = None
# A "task_switch" command rebuilds the environment inside this process, so
# Kit/Omniverse, the extensions and all Python modules stay warm.
pending_task = None
blas_limiter = None
default_torch_threads = torch.get_num_threads()
loop_baseline_names = set(globals()) | {"loop_baseline_names", "next_task", "stale_path"}
try:
    while not stopping:
        if task_catalog.runtime(task_catalog.get(task_mode)):
            next_task = run_other_runtime(task_mode)
            if next_task is None:
                break
            task_mode = next_task
            for stale_path in (frame_path, vision_frame_path, metadata_path):
                stale_path.unlink(missing_ok=True)
            atomic_json(status_path, {"status": "switching", "task": task_mode})
            checkpoint_path, checkpoint_id = read_policy_selection()
            continue
        started_at = time.monotonic()
        if task_mode in {"cell_lab", "cell_lab_incubator"}:
            torch.set_num_threads(1)
            from threadpoolctl import threadpool_limits
            blas_limiter = blas_limiter or threadpool_limits(limits=1, user_api="blas")
            if task_mode == "cell_lab_incubator":
                import isaac_cell_lab_incubator_task
                effective_task = "Isaac-Franka-Cell-Lab-Incubator-Play-v0"
            else:
                import isaac_cell_lab_task
                effective_task = "Isaac-Franka-Cell-Lab-Play-v0"
        elif task_mode == "vision":
            effective_task = "Isaac-Lift-Cube-Franka-Vision-Play-v0"
        elif task_mode == "graspgen":
            import isaac_graspgen_task
            effective_task = "Isaac-Franka-GraspGenX-Tube-Pick-Play-v0"
        elif task_mode == "incubator":
            torch.set_num_threads(1)
            from threadpoolctl import threadpool_limits
            blas_limiter = blas_limiter or threadpool_limits(limits=1, user_api="blas")
            import isaac_incubator_task
            effective_task = "Isaac-Franka-Tube-Incubator-Play-v0"
        elif task_mode == "rack_five":
            import isaac_rack_five_task
            effective_task = "Isaac-Franka-Five-Tube-Rack-Play-v0"
        elif task_mode == "rack_vision":
            torch.set_num_threads(1)
            from threadpoolctl import threadpool_limits
            blas_limiter = blas_limiter or threadpool_limits(limits=1, user_api="blas")
            import isaac_rack_vision_task
            effective_task = "Isaac-Franka-Rack-Insert-Vision-Play-v0"
        elif task_mode == "rack_insert":
            effective_task = "Isaac-Franka-Upright-Tube-Rack-Insert-Play-v0"
        elif task_mode == "labware_lift":
            effective_task = "Isaac-Franka-Test-Tube-Lift-Play-v0"
        elif task_mode == "labware":
            effective_task = "Isaac-Franka-Labware-Placement-Play-v0"
        elif task_mode == "cartpole":
            import isaac_quick_cartpole_task  # noqa: F401
            effective_task = "Isaac-Quick-Cartpole-Play-v0"
        elif task_mode != "state":
            # Any other task of the catalog needs no code here.
            entry = task_catalog.get(task_mode)
            if entry is None:
                raise RuntimeError(f"Task {task_mode} is no longer in the catalog")
            if entry.get("module"):
                importlib.import_module(entry["module"])
            effective_task = entry["play_env"]
        else:
            effective_task = "Isaac-Lift-Cube-Franka-Play-v0" if checkpoint_id else args.task
        # A single robot with many solver iterations runs several times faster on
        # the CPU. Only tasks that ask for it: contacts can differ from training.
        live_device = (task_catalog.get(task_mode) or {}).get("live_device") or args.device
        env_cfg = parse_env_cfg(effective_task, device=live_device, num_envs=1)
        # Isaac Lab renders after every physics step by default (8 images per
        # action in the Factory tasks). Render only what is shown, about 30
        # images per simulated second.
        images_per_step = 1
        if env_cfg.sim.render_interval < env_cfg.decimation:
            wanted = max(1, round(env_cfg.sim.dt * env_cfg.decimation * 30.0))
            images_per_step = next(n for n in range(min(wanted, env_cfg.decimation), 0, -1) if env_cfg.decimation % n == 0)
            env_cfg.sim.render_interval = env_cfg.decimation // images_per_step
        env_cfg.seed = 42
        # The public viewer is an interactive session, not a fixed-horizon RL
        # rollout. It ends only through an explicit reset (apart from physical
        # failure terminations such as dropping the task object).
        env_cfg.episode_length_s = 24.0 * 60.0 * 60.0
        if hasattr(env_cfg, "commands") and hasattr(env_cfg.commands, "object_pose"):
            env_cfg.commands.object_pose.debug_vis = False
        env_cfg.scene.web_camera = CameraCfg(
            prim_path="{ENV_REGEX_NS}/WebCamera",
            update_period=0.0,
            height=720,
            width=1280,
            data_types=["rgb"],
            spawn=sim_utils.PinholeCameraCfg(
                focal_length=24.0,
                focus_distance=400.0,
                horizontal_aperture=20.955,
                clipping_range=(0.1, 100.0),
            ),
            offset=CameraCfg.OffsetCfg(
                pos=(1.4, 1.8, 1.2),
                rot=(-0.1393, 0.2025, 0.8185, -0.5192),
                convention="ros",
            ),
        )
        env = gym.make(effective_task, cfg=env_cfg)
        reset_observations, _ = env.reset()
        if task_mode == "rack_vision":
            isaac_rack_vision_task.aim_cameras(env)
        camera = env.unwrapped.scene["web_camera"]
        if task_mode == "vision":
            vision_camera = env.unwrapped.scene["vision_camera"]
            vision_camera_side = env.unwrapped.scene["vision_camera_side"]
            perception_target = torch.tensor([[0.48, 0.0, 0.16]], dtype=torch.float32, device=env.unwrapped.device)
            vision_camera.set_world_poses_from_view(
                torch.tensor([[1.25, 0.90, 0.90]], dtype=torch.float32, device=env.unwrapped.device),
                perception_target,
            )
            vision_camera_side.set_world_poses_from_view(
                torch.tensor([[1.0, -0.90, 0.85]], dtype=torch.float32, device=env.unwrapped.device),
                perception_target,
            )
            # Camera images follow new Xforms immediately, while CameraData keeps
            # initialization poses unless explicitly reset/synchronized.
            vision_camera.reset()
            vision_camera_side.reset()
        # Keep camera framing independent per environment.  In particular, the
        # long-standing cube preset stays byte-for-byte unchanged while labware is
        # framed closer and lower around the tube/rack workspace.
        camera_preset = (task_catalog.get(task_mode) or {}).get("camera") or {"target": (0.45, 0.0, 0.45), "orbit": (62.0, 20.0, 2.15)}
        default_camera_target = torch.tensor(
            [camera_preset["target"]], dtype=torch.float32, device=env.unwrapped.device
        )
        camera_target = default_camera_target.clone()
        default_camera = camera_preset["orbit"]
        camera_state = {
            "azimuth": default_camera[0],
            "elevation": default_camera[1],
            "distance": default_camera[2],
            "position": [1.4, 1.8, 1.2],
        }
        inference_policy = None
        policy_observations = reset_observations.get("policy") if isinstance(reset_observations, dict) else reset_observations

        def apply_vision_estimate(observations):
            if task_mode != "vision" or observations is None:
                return observations
            observations[:, 18:21] = isaac_vision_task.camera_object_position(env.unwrapped)
            return observations

        if task_mode == "vision":
            # Render the newly positioned perception camera before the first policy
            # action.  Otherwise Isaac exposes one stale frame from its configured
            # spawn pose and the actor can react to a wildly incorrect coordinate.
            warmup_actions = torch.zeros(env.action_space.shape, device=env.unwrapped.device)
            for _ in range(3):
                warmup_observations, _, _, _, _ = env.step(warmup_actions)
            policy_observations = (
                warmup_observations.get("policy")
                if isinstance(warmup_observations, dict)
                else warmup_observations
            )
            policy_observations = apply_vision_estimate(policy_observations)

        if checkpoint_id and checkpoint_path:
            inference_policy = load_actor(checkpoint_path)
            print(f"Loaded Isaac web policy checkpoint {checkpoint_id}", flush=True)
        web_assets = []
        # Never reuse a USD prim path during the worker lifetime. Hydra/RTX keeps
        # renderer-side mesh caches, and removing then recreating (for example)
        # WebAsset_1 with a different geometry can corrupt unrelated visuals.
        web_asset_serial = [0]

        def euler_degrees_to_quaternion(rotation: list[float]) -> tuple[float, float, float, float]:
            roll, pitch, yaw = (math.radians(float(value)) * 0.5 for value in rotation)
            cr, sr = math.cos(roll), math.sin(roll)
            cp, sp = math.cos(pitch), math.sin(pitch)
            cy, sy = math.cos(yaw), math.sin(yaw)
            return (
                cr * cp * cy + sr * sp * sy,
                sr * cp * cy - cr * sp * sy,
                cr * sp * cy + sr * cp * sy,
                cr * cp * sy - sr * sp * cy,
            )

        def update_camera_pose() -> None:
            azimuth = math.radians(camera_state["azimuth"])
            elevation = math.radians(camera_state["elevation"])
            horizontal_distance = camera_state["distance"] * math.cos(elevation)
            camera_position = torch.tensor(
                [[
                    float(camera_target[0, 0]) + horizontal_distance * math.cos(azimuth),
                    float(camera_target[0, 1]) + horizontal_distance * math.sin(azimuth),
                    float(camera_target[0, 2]) + camera_state["distance"] * math.sin(elevation),
                ]],
                dtype=torch.float32,
                device=env.unwrapped.device,
            )
            camera.set_world_poses_from_view(camera_position, camera_target)
            camera_state["position"] = camera_position[0].tolist()

        def render_camera_metadata() -> dict:
            position = np.asarray(camera_state["position"], dtype=np.float64)
            target = np.asarray(camera_target[0].tolist(), dtype=np.float64)
            forward = target - position
            forward /= np.linalg.norm(forward)
            right = np.cross(forward, np.asarray([0.0, 0.0, 1.0]))
            right /= np.linalg.norm(right)
            up = np.cross(right, forward)
            half_width = 20.955 / (2.0 * 24.0)
            half_height = half_width * 720.0 / 1280.0
            return {
                "position": position.tolist(),
                "forward": forward.tolist(),
                "up": up.tolist(),
                "near": 1.0,
                "top": half_height,
                "bottom": -half_height,
                "center": 0.0,
            }

        def spawn_web_asset(command: dict) -> None:
            if len(web_assets) >= 32:
                print("Ignoring Isaac web asset: the 32-object limit was reached", flush=True)
                return
            asset = command["asset"]
            position = [float(value) for value in command["position"]]
            rotation = [float(value) for value in command.get("rotation", [0.0, 0.0, 0.0])]
            scale = [float(value) for value in command.get("scale", [0.04, 0.04, 0.04])]
            if asset != "kuka_allegro":
                position[2] = max(position[2], scale[2] + 0.006)
            default_colors = {
                "box": (0.15, 0.55, 0.95),
                "sphere": (0.95, 0.35, 0.18),
                "cylinder": (0.35, 0.8, 0.35),
            }
            color = tuple(float(value) for value in command.get("color", default_colors.get(asset, (0.8, 0.45, 0.12))))
            web_asset_serial[0] += 1
            prim_path = f"/World/envs/env_0/WebAsset_{web_asset_serial[0]}"
            orientation = euler_degrees_to_quaternion(rotation)
            if asset == "kuka_allegro":
                spawn_cfg = KUKA_ALLEGRO_CFG.spawn
                spawn_cfg.func(
                    prim_path,
                    spawn_cfg,
                    translation=tuple(position),
                    orientation=orientation,
                )
                web_assets.append({
                    "id": command["id"], "asset": asset, "prim_path": prim_path,
                    "position": position, "rotation": rotation, "scale": [1.0, 1.0, 1.0],
                })
                print(f"Spawned Isaac scene robot {command['id']} ({asset}) at {position}", flush=True)
                return
            common = {
                "rigid_props": sim_utils.RigidBodyPropertiesCfg(
                    solver_position_iteration_count=8,
                    solver_velocity_iteration_count=2,
                    max_depenetration_velocity=3.0,
                    disable_gravity=False,
                ),
                "mass_props": sim_utils.MassPropertiesCfg(mass=0.12),
                "collision_props": sim_utils.CollisionPropertiesCfg(
                    collision_enabled=True,
                    contact_offset=0.004,
                    rest_offset=0.0,
                ),
                "visual_material": sim_utils.PreviewSurfaceCfg(
                    diffuse_color=color, metallic=0.05, roughness=0.35
                ),
                "physics_material": sim_utils.RigidBodyMaterialCfg(
                    static_friction=0.6,
                    dynamic_friction=0.45,
                    restitution=0.12,
                ),
            }
            if asset == "box":
                spawn_cfg = sim_utils.CuboidCfg(size=tuple(2.0 * value for value in scale), **common)
            elif asset == "sphere":
                spawn_cfg = sim_utils.SphereCfg(radius=scale[0], **common)
            else:
                spawn_cfg = sim_utils.CylinderCfg(radius=scale[0], height=2.0 * scale[2], axis="Z", **common)
            spawn_cfg.func(prim_path, spawn_cfg, translation=tuple(position), orientation=orientation)
            web_assets.append({
                "id": command["id"], "asset": asset, "prim_path": prim_path,
                "position": position, "rotation": rotation, "scale": scale,
            })
            print(
                f"Spawned Isaac web asset {command['id']} ({asset}) at {position}",
                flush=True,
            )

        def replace_web_scene(commands: list[dict]) -> None:
            stage = omni.usd.get_context().get_stage()
            for item in reversed(web_assets):
                stage.RemovePrim(item["prim_path"])
            web_assets.clear()
            for command in commands:
                try:
                    spawn_web_asset(command)
                except Exception as exc:
                    print(
                        f"Could not spawn Isaac scene asset {command.get('id', '?')}: "
                        f"{type(exc).__name__}: {exc}",
                        flush=True,
                    )
            if any(command.get("asset") == "kuka_allegro" for command in commands):
                camera_target[0] = torch.tensor(
                    [0.15, 0.0, 0.72], dtype=torch.float32, device=env.unwrapped.device
                )
                camera_state["distance"] = max(camera_state["distance"], 3.4)
                update_camera_pose()
            print(f"Replaced Isaac web scene with {len(web_assets)} assets", flush=True)

        demo_state = {
            "active": False, "recording": False, "name": "Demo", "user": "Guest",
            "movement": np.zeros(3, dtype=np.float32), "gripper": 1.0,
            "observations": [], "actions": [], "ee_positions": [], "object_positions": [],
            "playback": None, "playback_index": 0, "playback_last_action": None,
            "initial_state": None,
            "normal_episode_length_s": float(env.unwrapped.cfg.episode_length_s),
        }
        robot = env.unwrapped.scene["robot"]
        # Teleoperation, demos and the scripted arm preview need the Franka;
        # other robots (the quick cart-pole) skip them.
        is_franka = "panda_hand" in robot.body_names
        has_object = "object" in env.unwrapped.scene.keys()
        hand_body_index = robot.body_names.index("panda_hand") if is_franka else 0
        jacobian_body_index = hand_body_index - 1 if robot.is_fixed_base else hand_body_index
        teleop_ik = DifferentialIKController(
            DifferentialIKControllerCfg(command_type="pose", use_relative_mode=False, ik_method="dls"),
            num_envs=1,
            device=env.unwrapped.device,
        )
        teleop_target_pose_b = torch.zeros((1, 7), dtype=torch.float32, device=env.unwrapped.device)
        normal_arm_stiffness = robot.data.joint_stiffness[:, :7].clone()
        normal_arm_damping = robot.data.joint_damping[:, :7].clone()
        robot_prim_path = robot.root_physx_view.prim_paths[0]

        def set_teleop_drive_gains(enabled: bool) -> None:
            """Use Isaac's recommended stiff Franka gains only for task-space teleoperation."""
            if not is_franka:
                return
            if enabled:
                robot.write_joint_stiffness_to_sim(400.0, joint_ids=list(range(7)))
                robot.write_joint_damping_to_sim(80.0, joint_ids=list(range(7)))
            else:
                robot.write_joint_stiffness_to_sim(normal_arm_stiffness, joint_ids=list(range(7)))
                robot.write_joint_damping_to_sim(normal_arm_damping, joint_ids=list(range(7)))
            sim_utils.modify_rigid_body_properties(
                robot_prim_path,
                sim_utils.RigidBodyPropertiesCfg(disable_gravity=enabled),
            )

        def reset_teleop_target() -> None:
            root_pose_w = robot.data.root_pose_w[:1]
            hand_pose_w = robot.data.body_pose_w[:1, hand_body_index]
            ee_pos_b, ee_quat_b = math_utils.subtract_frame_transforms(
                root_pose_w[:, :3], root_pose_w[:, 3:7], hand_pose_w[:, :3], hand_pose_w[:, 3:7]
            )
            teleop_target_pose_b[:, :3] = ee_pos_b
            teleop_target_pose_b[:, 3:7] = ee_quat_b
            teleop_ik.reset()
            teleop_ik.set_command(teleop_target_pose_b)

        reset_teleop_target()
        if inference_policy is not None:
            set_teleop_drive_gains(bool(getattr(inference_policy, "web_demo_control", False)))

        def capture_demo_initial_state() -> dict[str, np.ndarray]:
            """Capture enough simulator state to replay a demo from its exact start pose."""
            object_asset = env.unwrapped.scene["object"]
            initial_state = {
                "initial_previous_action": env.unwrapped.action_manager.action[0].detach().cpu().numpy().copy(),
                "initial_robot_joint_pos": robot.data.joint_pos[0].detach().cpu().numpy().copy(),
                "initial_robot_joint_vel": robot.data.joint_vel[0].detach().cpu().numpy().copy(),
                "initial_robot_root_pose": robot.data.root_pose_w[0].detach().cpu().numpy().copy(),
                "initial_robot_root_velocity": robot.data.root_vel_w[0].detach().cpu().numpy().copy(),
                "initial_object_root_pose": object_asset.data.root_pose_w[0].detach().cpu().numpy().copy(),
                "initial_object_root_velocity": object_asset.data.root_vel_w[0].detach().cpu().numpy().copy(),
                "initial_end_effector_pose": robot.data.body_pose_w[0, hand_body_index].detach().cpu().numpy().copy(),
            }
            if "object_pose" in env.unwrapped.command_manager.active_terms:
                command_term = env.unwrapped.command_manager.get_term("object_pose")
                initial_state["initial_task_target_pose"] = (
                    command_term.command[0].detach().cpu().numpy().copy()
                )
            return initial_state

        def freeze_demo_task_target() -> None:
            """Prevent Isaac Lab from choosing a new task target during recording/playback."""
            if "object_pose" in env.unwrapped.command_manager.active_terms:
                command_term = env.unwrapped.command_manager.get_term("object_pose")
                command_term.time_left.fill_(24.0 * 60.0 * 60.0)

        def restore_demo_initial_state(initial_state: dict[str, np.ndarray]) -> None:
            """Restore a modern demonstration's robot, object, and task-target state."""
            device = env.unwrapped.device
            object_asset = env.unwrapped.scene["object"]

            def tensor(name: str) -> torch.Tensor:
                return torch.as_tensor(initial_state[name], dtype=torch.float32, device=device).reshape(1, -1)

            robot.write_root_pose_to_sim(tensor("initial_robot_root_pose"))
            robot.write_root_velocity_to_sim(tensor("initial_robot_root_velocity"))
            robot.write_joint_state_to_sim(
                tensor("initial_robot_joint_pos"), tensor("initial_robot_joint_vel")
            )
            object_asset.write_root_pose_to_sim(tensor("initial_object_root_pose"))
            object_asset.write_root_velocity_to_sim(tensor("initial_object_root_velocity"))
            if "initial_previous_action" in initial_state:
                env.unwrapped.action_manager.action.copy_(tensor("initial_previous_action"))
                env.unwrapped.action_manager.prev_action.copy_(tensor("initial_previous_action"))
            if "initial_task_target_pose" in initial_state:
                command_term = env.unwrapped.command_manager.get_term("object_pose")
                command_term.command.copy_(tensor("initial_task_target_pose"))
                freeze_demo_task_target()
                env.unwrapped.command_manager.compute(dt=0.0)
            env.unwrapped.episode_length_buf.zero_()
            env.unwrapped.sim.forward()
            env.unwrapped.scene.update(dt=0.0)

        def save_demo() -> None:
            if not demo_state["recording"] or not demo_state["actions"]:
                return
            user = str(demo_state["user"])
            user_directory = demo_directory / user
            user_directory.mkdir(parents=True, exist_ok=True)
            slug = "-".join(str(demo_state["name"]).strip().split()) or "Demo"
            slug = "".join(char for char in slug if char.isalnum() or char in "-_.")[:64]
            stamp = time.strftime("%Y%m%d-%H%M%S")
            stem = f"{stamp}-{slug}"
            initial_state = demo_state.get("initial_state") or capture_demo_initial_state()
            np.savez_compressed(
                user_directory / f"{stem}.npz",
                observations=np.asarray(demo_state["observations"], dtype=np.float32),
                actions=np.asarray(demo_state["actions"], dtype=np.float32),
                ee_positions=np.asarray(demo_state["ee_positions"], dtype=np.float32),
                object_positions=np.asarray(demo_state["object_positions"], dtype=np.float32),
                **initial_state,
            )
            atomic_json(user_directory / f"{stem}.json", {
                "name": demo_state["name"], "task": task_mode, "steps": len(demo_state["actions"]),
                "duration": round(len(demo_state["actions"]) * float(env.unwrapped.step_dt), 3),
                "created_at": time.time(), "format": "isaaclab-observation-action-v3",
            })
            print(f"Saved web demonstration {user}/{stem} ({len(demo_state['actions'])} steps)", flush=True)

        def teleop_action() -> torch.Tensor:
            movement = torch.as_tensor(demo_state["movement"], dtype=torch.float32, device=env.unwrapped.device)
            if torch.linalg.vector_norm(movement) > 0:
                # About 9 cm/s at the 20 Hz web loop: responsive while remaining
                # slow enough for precise demonstrations and stable IK tracking.
                teleop_target_pose_b[:, :3] += movement.unsqueeze(0) * 0.0045
                teleop_target_pose_b[:, 0].clamp_(0.20, 0.85)
                teleop_target_pose_b[:, 1].clamp_(-0.55, 0.55)
                teleop_target_pose_b[:, 2].clamp_(0.03, 0.90)
                teleop_ik.set_command(teleop_target_pose_b)

            root_pose_w = robot.data.root_pose_w[:1]
            hand_pose_w = robot.data.body_pose_w[:1, hand_body_index]
            ee_pos_b, ee_quat_b = math_utils.subtract_frame_transforms(
                root_pose_w[:, :3], root_pose_w[:, 3:7], hand_pose_w[:, :3], hand_pose_w[:, 3:7]
            )
            jacobian = robot.root_physx_view.get_jacobians()[:1, jacobian_body_index, :, :7].clone()
            base_rotation = math_utils.matrix_from_quat(math_utils.quat_inv(root_pose_w[:, 3:7]))
            jacobian[:, :3, :] = torch.bmm(base_rotation, jacobian[:, :3, :])
            jacobian[:, 3:, :] = torch.bmm(base_rotation, jacobian[:, 3:, :])
            desired_joint_pos = teleop_ik.compute(
                ee_pos_b, ee_quat_b, jacobian, robot.data.joint_pos[:1, :7]
            )
            action = torch.zeros(env.action_space.shape, device=env.unwrapped.device)
            # JointPositionActionCfg applies: target = default + action * 0.5.
            # Do not clamp the inverse mapping to policy-style [-1, 1]: a valid
            # current/IK joint pose can be farther than 0.5 rad from the default,
            # and clipping it couples otherwise independent Cartesian axes.
            action[0, :7] = (desired_joint_pos[0] - robot.data.default_joint_pos[0, :7]) / 0.5
            action[0, 7] = float(demo_state["gripper"])
            return action

        def apply_camera_commands() -> bool:
            """Apply everything the page sent; True if there was something."""
            global inference_policy, policy_observations, checkpoint_id, checkpoint_path, simulation_paused, step, episode, pending_task
            camera_changed = False
            commands = sorted(control_directory.glob("*.json"))
            for command_path in commands:
                try:
                    command = json.loads(command_path.read_text(encoding="utf-8"))
                    command_type = command.get("type")
                    if command_type == "camera_orbit":
                        camera_state["azimuth"] -= float(command["delta_x"]) * 0.25
                        camera_state["elevation"] = max(
                            -10.0,
                            min(85.0, camera_state["elevation"] + float(command["delta_y"]) * 0.2),
                        )
                        camera_changed = True
                    elif command_type == "camera_pan":
                        camera_metadata = render_camera_metadata()
                        forward = np.asarray(camera_metadata["forward"], dtype=np.float64)
                        up = np.asarray(camera_metadata["up"], dtype=np.float64)
                        right = np.cross(forward, up)
                        scale = camera_state["distance"] * 0.0012
                        translation = (
                            -right * float(command["delta_x"]) * scale
                            + up * float(command["delta_y"]) * scale
                        )
                        target = np.asarray(camera_target[0].tolist()) + translation
                        target = np.clip(target, (-4., -3., -1.) if task_mode.startswith("cell_lab") else (-1.5, -2.0, -0.5),
                            (4., 4., 3.) if task_mode.startswith("cell_lab") else (2.5, 2.0, 2.0))
                        camera_target[0] = torch.as_tensor(
                            target, dtype=torch.float32, device=env.unwrapped.device
                        )
                        camera_changed = True
                    elif command_type == "camera_zoom":
                        camera_state["distance"] = max(
                            0.65,
                            min(8.0 if task_mode.startswith("cell_lab") else 5.0, camera_state["distance"] * (1.12 ** float(command["delta"]))),
                        )
                        camera_changed = True
                    elif command_type == "camera_reset":
                        if task_mode.startswith("cell_lab") and command.get("view") == "overview":
                            camera_state.update(azimuth=-65., elevation=20., distance=7.)
                            camera_target[0] = camera_target.new_tensor([0., 1., .4])
                        elif task_mode.startswith("cell_lab") and command.get("view") == "workbench":
                            if task_mode == "cell_lab_incubator":
                                camera_state.update(azimuth=-110., elevation=18., distance=2.8)
                                camera_target[0] = camera_target.new_tensor([.28, .20, .26])
                            else:
                                camera_state.update(azimuth=-60., elevation=25., distance=2.25)
                                camera_target[0] = camera_target.new_tensor([.25, .15, .22])
                        else:
                            camera_state["azimuth"], camera_state["elevation"], camera_state["distance"] = default_camera
                            camera_target.copy_(default_camera_target)
                        camera_changed = True
                    elif command_type == "incubator_inspect" and task_mode == "cell_lab_incubator":
                        if getattr(inference_policy, "stage", None) == "done":
                            inference_policy.inspect = command.get("open") is True
                    elif command_type == "incubator_door" and task_mode == "rack_five":
                        door = env.unwrapped.scene["incubator"]
                        door.set_joint_position_target(torch.full((1, 1), -math.radians(110.) if command.get("open") is True else 0., device=env.unwrapped.device))
                        print("Incubator door opening" if command.get("open") is True else "Incubator door closing", flush=True)
                    elif command_type == "task_switch":
                        if task_catalog.get(str(command.get("task"))) is None:
                            raise ValueError(f"Unknown task {command.get('task')!r}")
                        if command["task"] != task_mode:
                            pending_task = command["task"]
                            break
                    elif command_type == "scene_spawn":
                        spawn_web_asset(command)
                    elif command_type == "scene_replace":
                        replace_web_scene(command.get("assets", []))
                    elif command_type == "set_paused":
                        simulation_paused = bool(command["paused"])
                        print(
                            "Isaac web simulation paused" if simulation_paused else "Isaac web simulation resumed",
                            flush=True,
                        )
                    elif command_type == "reset_episode":
                        if demo_state["recording"]:
                            print("Ignoring episode reset while a demonstration is recording", flush=True)
                        else:
                            demo_state["playback"] = None
                            demo_state["playback_last_action"] = None
                            set_teleop_drive_gains(bool(getattr(inference_policy, "web_demo_control", False)))
                            reset = env.reset()
                            if task_mode == "graspgen":
                                from isaac_graspgen_task import vary_pickup_layout
                                layout = vary_pickup_layout(env, command.get("position_variation", 0.), command.get("yaw_variation", 0.))
                                reset = (env.unwrapped.observation_manager.compute(update_history=True), {})
                                print(f"GraspGenX reset layout: {layout}", flush=True)
                            if hasattr(inference_policy, "reset"):
                                inference_policy.reset()
                            policy_observations = reset[0].get("policy") if isinstance(reset, tuple) and isinstance(reset[0], dict) else (reset[0] if isinstance(reset, tuple) else reset)
                            step = 0
                            episode += 1
                            print("Isaac web episode reset manually", flush=True)
                    elif command_type == "policy_load":
                        set_teleop_drive_gains(False)
                        requested_path = Path(str(command["path"])).resolve()
                        if not requested_path.is_file():
                            raise FileNotFoundError(f"Policy checkpoint not found: {requested_path}")
                        inference_policy = load_actor(requested_path)
                        set_teleop_drive_gains(bool(getattr(inference_policy, "web_demo_control", False)))
                        checkpoint_path = requested_path
                        checkpoint_id = str(command["id"])
                        atomic_json(status_path, {
                            "status": "ready",
                            "task": task_mode,
                            "mode": playback_mode(inference_policy),
                            "checkpoint": checkpoint_id,
                            "hot_swapped_at": time.time(),
                        })
                        print(f"Hot-swapped Isaac web policy to {checkpoint_id}", flush=True)
                    elif command_type == "policy_evaluate":
                        if inference_policy is None:
                            raise RuntimeError("Load a trained policy before starting demonstration evaluation")
                        with np.load(command["path"]) as payload:
                            state_keys = (
                                "initial_robot_joint_pos", "initial_robot_joint_vel",
                                "initial_robot_root_pose", "initial_robot_root_velocity",
                                "initial_object_root_pose", "initial_object_root_velocity",
                            )
                            if not all(key in payload.files for key in state_keys):
                                raise ValueError("This legacy demonstration has no recorded initial state")
                            initial_state = {
                                key: np.asarray(payload[key], dtype=np.float32).copy()
                                for key in state_keys
                            }
                            if "initial_task_target_pose" in payload.files:
                                initial_state["initial_task_target_pose"] = np.asarray(
                                    payload["initial_task_target_pose"], dtype=np.float32
                                ).copy()
                            # Legacy v3 demos already store this observation field:
                            # the final eight values are Isaac's previous action.
                            initial_state["initial_previous_action"] = np.asarray(
                                payload["initial_previous_action"] if "initial_previous_action" in payload.files
                                else payload["observations"][0, -8:], dtype=np.float32
                            ).copy()
                        variation = max(0.0, min(0.15, float(command.get("position_variation", 0.0))))
                        offset = np.zeros(3, dtype=np.float32)
                        if variation > 0.0:
                            offset[:2] = np.random.uniform(-variation, variation, size=2)
                            initial_state["initial_object_root_pose"][:2] += offset[:2]
                        demo_state["playback"] = None
                        demo_state["playback_last_action"] = None
                        demo_state["active"] = False
                        demo_state["recording"] = False
                        set_teleop_drive_gains(True)
                        reset = env.reset()
                        policy_observations = reset[0].get("policy") if isinstance(reset, tuple) and isinstance(reset[0], dict) else (reset[0] if isinstance(reset, tuple) else reset)
                        restore_demo_initial_state(initial_state)
                        observations = env.unwrapped.observation_manager.compute(update_history=True)
                        policy_observations = observations.get("policy") if isinstance(observations, dict) else observations
                        policy_observations = apply_vision_estimate(policy_observations)
                        # Present the restored state before the policy takes its
                        # first action. The normal Start simulation button resumes
                        # from this exact pose.
                        simulation_paused = bool(command.get("pause_after_load", True))
                        step = 0
                        episode += 1
                        print(
                            f"Evaluating policy from demo {command['id']} with object XY offset "
                            f"({offset[0]:+.4f}, {offset[1]:+.4f}) m",
                            flush=True,
                        )
                    elif command_type.startswith("demo_") and not is_franka:
                        print(f"Ignoring {command_type}: demonstrations need the Franka arm", flush=True)
                    elif command_type == "demo_start":
                        demo_state.update({"active": True, "recording": True, "name": command["name"], "user": command["user"],
                            "movement": np.zeros(3, dtype=np.float32), "gripper": 1.0, "observations": [], "actions": [],
                            "ee_positions": [], "object_positions": [], "playback": None, "playback_index": 0,
                            "playback_last_action": None})
                        reset_teleop_target()
                        set_teleop_drive_gains(True)
                        demo_state["initial_state"] = capture_demo_initial_state()
                        freeze_demo_task_target()
                        # Human teleoperation must not race the six-second RL
                        # horizon. Keep physical failure terminations active, but
                        # move the timeout far beyond any practical demo length.
                        env.unwrapped.cfg.episode_length_s = 24.0 * 60.0 * 60.0
                        simulation_paused = False
                        print(f"Started web demonstration recording: {command['user']}/{command['name']}", flush=True)
                    elif command_type == "demo_control":
                        if demo_state["active"]:
                            demo_state["movement"] = np.asarray(command["movement"], dtype=np.float32)
                            if float(command.get("gripper", 0)) != 0:
                                demo_state["gripper"] = float(command["gripper"])
                    elif command_type == "demo_stop":
                        save_demo()
                        set_teleop_drive_gains(False)
                        env.unwrapped.cfg.episode_length_s = demo_state["normal_episode_length_s"]
                        demo_state["active"] = False
                        demo_state["recording"] = False
                        demo_state["movement"] = np.zeros(3, dtype=np.float32)
                        print("Stopped web demonstration recording", flush=True)
                    elif command_type == "demo_play":
                        with np.load(command["path"]) as payload:
                            playback = np.asarray(payload["actions"], dtype=np.float32).copy()
                            state_keys = (
                                "initial_robot_joint_pos", "initial_robot_joint_vel",
                                "initial_robot_root_pose", "initial_robot_root_velocity",
                                "initial_object_root_pose", "initial_object_root_velocity",
                            )
                            initial_state = (
                                {key: np.asarray(payload[key], dtype=np.float32).copy() for key in state_keys}
                                if all(key in payload.files for key in state_keys) else None
                            )
                            if initial_state is not None and "initial_task_target_pose" in payload.files:
                                initial_state["initial_task_target_pose"] = np.asarray(
                                    payload["initial_task_target_pose"], dtype=np.float32
                                ).copy()
                            if initial_state is not None:
                                initial_state["initial_previous_action"] = np.asarray(
                                    payload["initial_previous_action"] if "initial_previous_action" in payload.files
                                    else payload["observations"][0, -8:], dtype=np.float32
                                ).copy()
                        set_teleop_drive_gains(True)
                        env.unwrapped.cfg.episode_length_s = 24.0 * 60.0 * 60.0
                        demo_state["playback"] = playback
                        demo_state["playback_index"] = 0
                        demo_state["playback_last_action"] = playback[-1:].copy() if len(playback) else None
                        demo_state["active"] = False
                        demo_state["recording"] = False
                        simulation_paused = False
                        reset = env.reset()
                        freeze_demo_task_target()
                        policy_observations = reset[0].get("policy") if isinstance(reset, tuple) and isinstance(reset[0], dict) else (reset[0] if isinstance(reset, tuple) else reset)
                        if initial_state is not None:
                            restore_demo_initial_state(initial_state)
                            observations = env.unwrapped.observation_manager.compute(update_history=True)
                            policy_observations = observations.get("policy") if isinstance(observations, dict) else observations
                            print(f"Playing web demonstration {command['id']} from its recorded initial state", flush=True)
                        else:
                            print(
                                f"Playing legacy web demonstration {command['id']} from the task reset state; "
                                "record it again for exact start-pose playback",
                                flush=True,
                            )
                except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError) as exc:
                    print(f"Ignoring invalid Isaac web command: {exc}", flush=True)
                except Exception as exc:
                    print(f"Isaac web command failed: {type(exc).__name__}: {exc}", flush=True)
                    if command.get("type") == "policy_load":
                        atomic_json(status_path, {
                            "status": "error",
                            "mode": playback_mode(inference_policy),
                            "checkpoint": checkpoint_id,
                            "error": f"{type(exc).__name__}: {exc}",
                        })
                finally:
                    try:
                        command_path.unlink()
                    except FileNotFoundError:
                        pass
            if camera_changed:
                update_camera_pose()
            return bool(commands)

        update_camera_pose()
        atomic_json(
            status_path,
            {
                "status": "ready",
                "task": task_mode,
                "mode": playback_mode(inference_policy),
                "checkpoint": checkpoint_id,
                "startup_seconds": round(time.monotonic() - started_at, 3),
            },
        )

        step = 0
        episode = 0
        next_frame_at = time.monotonic()
        training_check_at = [0.0]
        training_is_active = [False]

        def refresh_training_activity(now: float) -> bool:
            if now < training_check_at[0]:
                return training_is_active[0]
            training_check_at[0] = now + 2.0
            training_is_active[0] = False
            try:
                for run_status_path in training_runs_directory.glob("*/status.json"):
                    run_status = json.loads(run_status_path.read_text(encoding="utf-8"))
                    if run_status.get("status") in {"starting", "training"}:
                        training_is_active[0] = True
                        break
            except (OSError, ValueError, TypeError):
                pass
            return training_is_active[0]

        def publish_frame() -> None:
            frame = env.unwrapped.scene["web_camera"].data.output["rgb"][0].detach().cpu().numpy()
            image_path = frame_path.with_suffix(".jpg.next")
            Image.fromarray(np.asarray(frame, dtype=np.uint8)).save(
                image_path,
                format="JPEG",
                quality=max(50, min(95, args.jpeg_quality)),
            )
            os.replace(image_path, frame_path)

        if images_per_step > 1:
            # Also show the images in the middle of a long action, so the
            # movement looks smooth. The last one is published by the loop.
            render_simulation = env.unwrapped.sim.render

            def render_and_publish(*render_args, **render_kwargs):
                render_simulation(*render_args, **render_kwargs)
                if env.unwrapped._sim_step_counter % env.unwrapped.cfg.decimation:
                    publish_frame()

            env.unwrapped.sim.render = render_and_publish

        rewards = torch.zeros(1, dtype=torch.float32, device=env.unwrapped.device)
        terminated = torch.zeros(1, dtype=torch.bool, device=env.unwrapped.device)
        truncated = torch.zeros(1, dtype=torch.bool, device=env.unwrapped.device)
        paused_images = 0
        with torch.inference_mode():
            while simulation_app.is_running() and not stopping and pending_task is None:
                if apply_camera_commands():
                    # RTX shows a change a few images later and then sharpens it.
                    paused_images = 30
                if simulation_paused:
                    if paused_images and pending_task is None:
                        # Only draws, for example from a new camera angle; physics stands still.
                        paused_images -= 1
                        env.unwrapped.sim.render()
                        camera.update(float(env.unwrapped.step_dt), force_recompute=True)
                else:
                    if demo_state["playback"] is not None:
                        index = int(demo_state["playback_index"])
                        if index < len(demo_state["playback"]):
                            actions = torch.as_tensor(demo_state["playback"][index:index + 1], device=env.unwrapped.device)
                            demo_state["playback_index"] = index + 1
                        else:
                            demo_state["playback"] = None
                            set_teleop_drive_gains(False)
                            env.unwrapped.cfg.episode_length_s = demo_state["normal_episode_length_s"]
                            last_action = demo_state.get("playback_last_action")
                            actions = (
                                torch.as_tensor(last_action, device=env.unwrapped.device)
                                if last_action is not None
                                else torch.zeros(env.action_space.shape, device=env.unwrapped.device)
                            )
                            demo_state["playback_last_action"] = None
                        step_observations, rewards, terminated, truncated, _ = env.step(actions)
                        policy_observations = step_observations.get("policy") if isinstance(step_observations, dict) else step_observations
                    elif demo_state["active"]:
                        actions = teleop_action()
                        if demo_state["recording"] and policy_observations is not None:
                            demo_state["observations"].append(policy_observations[0].detach().cpu().numpy())
                            demo_state["actions"].append(actions[0].detach().cpu().numpy())
                            demo_state["ee_positions"].append(robot.data.body_pos_w[0, hand_body_index].detach().cpu().numpy())
                            demo_state["object_positions"].append(env.unwrapped.scene["object"].data.root_pos_w[0].detach().cpu().numpy())
                        step_observations, rewards, terminated, truncated, _ = env.step(actions)
                        policy_observations = step_observations.get("policy") if isinstance(step_observations, dict) else step_observations
                    elif inference_policy is not None and policy_observations is not None:
                        actions = inference_policy(policy_observations.cpu()).to(env.unwrapped.device)
                        step_observations, rewards, terminated, truncated, _ = env.step(actions)
                        policy_observations = step_observations.get("policy") if isinstance(step_observations, dict) else step_observations
                        policy_observations = apply_vision_estimate(policy_observations)
                    else:
                        phase = step * 0.018
                        actions = torch.zeros(env.action_space.shape, device=env.unwrapped.device)
                        if is_franka and actions.shape[1] == 8:
                            actions[:, 0] = 0.22 * math.sin(phase)
                            actions[:, 1] = 0.16 * math.sin(phase * 0.73 + 0.8)
                            actions[:, 3] = 0.18 * math.sin(phase * 0.51)
                            actions[:, 5] = 0.12 * math.cos(phase * 0.67)
                            actions[:, 7] = 1.0 if math.sin(phase * 0.35) > 0 else -1.0
                        if is_franka and task_mode in {"rack_insert", "rack_vision", "rack_five", "incubator", "cell_lab", "cell_lab_incubator"}:
                            # No pretending a sinusoidal preview is a trained
                            # insertion policy. Hold the arm until teleop or a
                            # separately trained checkpoint is selected.
                            actions.zero_()
                            actions[:, 7] = 1.0
                        step_observations, rewards, terminated, truncated, _ = env.step(actions)
                        policy_observations = step_observations.get("policy") if isinstance(step_observations, dict) else step_observations
                        policy_observations = apply_vision_estimate(policy_observations)

                publish_frame()
                if task_mode in {"vision", "rack_vision"} and step % 3 == 0:
                    vision_frame = (
                        env.unwrapped.scene["rack_camera_a" if task_mode == "rack_vision" else "vision_camera"]
                        .data.output["rgb"][0]
                        .detach()
                        .cpu()
                        .numpy()
                    )
                    vision_image_path = vision_frame_path.with_suffix(".jpg.next")
                    Image.fromarray(np.asarray(vision_frame, dtype=np.uint8)).save(
                        vision_image_path,
                        format="JPEG",
                        quality=max(50, min(92, args.jpeg_quality)),
                    )
                    os.replace(vision_image_path, vision_frame_path)

                simulation_time = step * float(env.unwrapped.step_dt)
                atomic_json(
                    metadata_path,
                    {
                        "engine": "isaaclab",
                        "task": task_mode,
                        "episode": episode,
                        "step": step,
                        "reward": float(rewards[0].item()),
                        "simulation_time": simulation_time,
                        "paused": simulation_paused,
                        "mode": "demo_recording" if demo_state["recording"] else ("demo_playback" if demo_state["playback"] is not None else playback_mode(inference_policy)),
                        "demo_recording": demo_state["recording"],
                        "demo_steps": len(demo_state["actions"]),
                        "demo_playback_step": int(demo_state["playback_index"]) if demo_state["playback"] is not None else None,
                        "demo_playback_steps": len(demo_state["playback"]) if demo_state["playback"] is not None else None,
                        "checkpoint": checkpoint_id,
                        "grasp_controller_stage": getattr(inference_policy, "stage", None),
                        "rack_perception": getattr(getattr(inference_policy, "perception", None), "last_error", None),
                        "rack_estimated_tube": inference_policy.measured_pose[0, :3].tolist() if task_mode == "rack_vision" and hasattr(inference_policy, "measured_pose") else None,
                        "rack_estimated_goal": inference_policy.measured_destination[0].tolist() if task_mode == "rack_vision" and hasattr(inference_policy, "measured_destination") else None,
                        "vision_estimated_position": policy_observations[0, 18:21].tolist() if task_mode == "vision" and policy_observations is not None else None,
                        "object_position": env.unwrapped.scene["object"].data.root_pos_w[0].tolist() if has_object else None,
                        "object_velocity": env.unwrapped.scene["object"].data.root_vel_w[0].tolist() if has_object else None,
                        "incubator_door_angle": -math.degrees(float(env.unwrapped.scene["incubator"].data.joint_pos[0, 0])) if task_mode in {"rack_five", "incubator"} else None,
                        "incubator_inspect": bool(getattr(inference_policy, "inspect", False)) if task_mode == "cell_lab_incubator" else None,
                        "end_effector_position": robot.data.body_pos_w[0, hand_body_index].tolist(),
                        "demo_target_position": teleop_target_pose_b[0, :3].tolist() if demo_state["active"] else None,
                        "camera": {
                            "azimuth": camera_state["azimuth"],
                            "elevation": camera_state["elevation"],
                            "distance": camera_state["distance"],
                            "lookat": camera_target[0].tolist(),
                        },
                        "render_camera": render_camera_metadata(),
                        "web_assets": web_assets,
                    },
                )
                # RTX rendering used to run without a frame limit and could
                # starve a simultaneous multi-environment trainer on the same GPU.
                # Keep playback usable, but explicitly yield most GPU time while a
                # training run is active. These are separate processes and no
                # trainer state, environment, or metric file is touched here.
                notify_service("READY=1\nWATCHDOG=1")
                now = time.monotonic()
                frame_rate = args.training_max_fps if refresh_training_activity(now) else args.max_fps
                frame_period = images_per_step / max(1.0, frame_rate)
                next_frame_at = max(next_frame_at + frame_period, now)
                remaining = next_frame_at - time.monotonic()
                if remaining > 0.0:
                    time.sleep(remaining)
                if simulation_paused:
                    continue
                step += 1
                if bool(terminated[0].item() or truncated[0].item()):
                    if hasattr(inference_policy, "reset"):
                        inference_policy.reset()
                    if inference_policy is None:
                        env.reset()
                    step = 0
                    episode += 1
        if pending_task is None:
            break
        next_task, pending_task = pending_task, None
        resident_gb = int(Path("/proc/self/statm").read_text().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 1e9
        if resident_gb > float(os.environ.get("ISAAC_WEB_MAX_RSS_GB", "10")):
            # Each in-process switch keeps a few dozen MB; recycle the process
            # occasionally. The API restarts it with the selected task.
            print(f"Isaac web worker uses {resident_gb:.1f} GB; cold restart for {next_task}", flush=True)
            atomic_json(status_path, {"status": "restarting", "task": next_task})
            break
        print(f"Isaac web worker switching task in-process: {task_mode} -> {next_task}", flush=True)
        atomic_json(status_path, {"status": "switching", "task": next_task})
        for stale_path in (frame_path, vision_frame_path, metadata_path):
            stale_path.unlink(missing_ok=True)
        env.close()
        env = None
        # Drop every name the task block created (cameras, policies, robot
        # handles...). Otherwise the old sensors are only garbage-collected
        # once the new task reassigns those names, and their destructors then
        # detach Replicator nodes that the new cameras already share.
        for task_name in [name for name in globals() if name not in loop_baseline_names]:
            del globals()[task_name]
        import gc
        gc.collect()
        create_new_stage()
        torch.set_num_threads(default_torch_threads)
        if blas_limiter is not None:
            blas_limiter.restore_original_limits()
            blas_limiter = None
        task_mode = next_task
        simulation_paused = False
        checkpoint_path, checkpoint_id = read_policy_selection()
except BaseException:
    # SimulationApp.close() ends the interpreter before Python would print this.
    import traceback
    traceback.print_exc()
    sys.stdout.flush()
    raise
finally:
    atomic_json(status_path, {"status": "stopped", "task": args.task})
    if env is not None:
        env.close()
    simulation_app.close()
