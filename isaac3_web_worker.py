"""Live view for tasks that need Isaac Lab 3 (cloth physics on Newton, without Isaac Sim).

``isaac_web_worker.py`` starts this file for every task whose description says
``"runtime": "isaaclab3"``, in that installation's own Python. It writes the
same files (image, metadata, status) and reads the same commands, so the
website does not notice the difference. When another task is selected it ends
and the first worker takes over again.
"""
import argparse
import ctypes
import functools
import json
import math
import os
from pathlib import Path
import signal
import sys
import time

# The first worker started this one: never keep running (and using the GPU) without it.
ctypes.CDLL(None).prctl(1, signal.SIGTERM)

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import task_catalog  # noqa: E402  (the one list of tasks)

parser = argparse.ArgumentParser(description="Isaac Lab 3 web renderer")
parser.add_argument("--task-mode", required=True)
parser.add_argument("--output-directory", default="/tmp/mujocoweb-isaac")
parser.add_argument("--selection-directory")
parser.add_argument("--jpeg-quality", type=int, default=86)
parser.add_argument("--max-fps", type=float, default=30.0)
parser.add_argument("--training-max-fps", type=float, default=15.0)
parser.add_argument("--desktop", action="store_true", help="Also open Newton's viewer as a local window")
args = parser.parse_args()

import warp as wp  # noqa: E402

wp.config.enable_backward = False  # as in Isaac Lab's trainer: the compiled physics can be shared with it
import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402
import torch  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
import isaaclab.utils.math as math_utils  # noqa: E402  (quaternions are x, y, z, w here)
from isaaclab.sensors import CameraCfg  # noqa: E402
from isaaclab_newton.renderers import NewtonWarpRendererCfg  # noqa: E402
import isaaclab_tasks  # noqa: E402, F401
from isaaclab_tasks.utils.hydra import resolve_presets  # noqa: E402

WIDTH, HEIGHT = 1280, 720
HALF_WIDTH = 20.955 / (2.0 * 24.0)
HALF_HEIGHT = HALF_WIDTH * HEIGHT / WIDTH
TCP_OFFSET = (0.0, 0.0, 0.1034)
FINGERTIP = 0.009  # the very tip of the fingers is this much below the point between them
TOP_DOWN = (1.0, 0.0, 0.0, 0.0)
DAY = 24.0 * 60.0 * 60.0

output = Path(args.output_directory)
selection_directory = Path(args.selection_directory or args.output_directory)
control_directory = output / "commands"
control_directory.mkdir(parents=True, exist_ok=True)
demo_directory = Path(os.environ.get("ISAAC_DEMO_DIRECTORY", Path.home() / ".local/share/mujocoweb/demos"))
stopping = False


def atomic_write(path, data):
    temporary = path.with_suffix(path.suffix + ".next")
    temporary.write_bytes(data)
    os.replace(temporary, path)


def atomic_json(path, data):
    atomic_write(path, json.dumps(data, separators=(",", ":")).encode("utf-8"))


def read_json(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def stop_worker(_signum, _frame):
    global stopping
    stopping = True


def load_actor(path):
    """The policy of an RSL-RL checkpoint, as a plain network for one robot."""
    state = torch.load(path, map_location="cpu", weights_only=True)["actor_state_dict"]
    keys = sorted((key for key in state if key.startswith("mlp.") and key.endswith(".weight")), key=lambda key: int(key.split(".")[1]))
    layers = []
    for key in keys:
        layer = torch.nn.Linear(state[key].shape[1], state[key].shape[0])
        layer.weight.data.copy_(state[key])
        layer.bias.data.copy_(state[key[:-len("weight")] + "bias"])
        layers += [layer, torch.nn.ELU()]
    network = torch.nn.Sequential(*layers[:-1])
    mean, scale = state.get("obs_normalizer._mean"), state.get("obs_normalizer._std")
    if keys[0] and layers[0].in_features != observation_size:
        raise ValueError(f"This checkpoint expects {layers[0].in_features} observations, the task has {observation_size}")
    network.to(device).eval()
    if mean is None:
        return network
    mean, scale = mean.to(device), scale.to(device) + 1.0e-2
    return lambda observations: network((observations - mean) / scale)


class Camera:
    def __init__(self, preset):
        self.default_target = np.array(preset["target"], dtype=np.float64)
        self.default_orbit = tuple(float(value) for value in preset["orbit"])
        self.reset()

    def reset(self):
        self.target = self.default_target.copy()
        self.azimuth, self.elevation, self.distance = self.default_orbit
        self.apply()

    def apply(self):
        azimuth, elevation = math.radians(self.azimuth), math.radians(self.elevation)
        flat = self.distance * math.cos(elevation)
        self.position = self.target + [flat * math.cos(azimuth), flat * math.sin(azimuth), self.distance * math.sin(elevation)]
        self.forward = (self.target - self.position) / np.linalg.norm(self.target - self.position)
        self.right = np.cross(self.forward, [0.0, 0.0, 1.0])
        self.right /= np.linalg.norm(self.right)
        self.up = np.cross(self.right, self.forward)
        sensor.set_world_poses_from_view(torch.tensor(self.position[None], dtype=torch.float32, device=device),
                                         torch.tensor(self.target[None], dtype=torch.float32, device=device))

    def orbit(self, dx, dy):
        self.azimuth -= dx * 0.25
        self.elevation = max(-10.0, min(85.0, self.elevation + dy * 0.2))

    def pan(self, dx, dy):
        scale = self.distance * 0.0012
        self.target = np.clip(self.target - self.right * dx * scale + self.up * dy * scale, (-1.5, -2.0, -0.5), (2.5, 2.0, 2.0))

    def zoom(self, delta):
        self.distance = max(0.35, min(5.0, self.distance * 1.12 ** delta))

    def pixel(self, point):
        offset = np.asarray(point, dtype=np.float64) - self.position
        depth = float(offset @ self.forward)
        if depth < 0.05:
            return None
        return (WIDTH / 2 * (1 + offset @ self.right / depth / HALF_WIDTH), HEIGHT / 2 * (1 - offset @ self.up / depth / HALF_HEIGHT), depth)

    def metadata(self):
        return {"position": self.position.tolist(), "forward": self.forward.tolist(), "up": self.up.tolist(),
                "near": 1.0, "top": HALF_HEIGHT, "bottom": -HALF_HEIGHT, "center": 0.0}


class Arm:
    """Moves the gripper to a pose. The action space stays the one policies are trained with."""

    def __init__(self):
        self.hand = robot.body_names.index("panda_hand")
        self.row = self.hand - 1 if robot.is_fixed_base else self.hand
        self.offset = torch.tensor([TCP_OFFSET])
        self.wanted = torch.tensor([TOP_DOWN])
        self.scale = None if board else float(u.action_manager.get_term("arm_action").cfg.scale)
        self.reset()

    def reset(self):
        self.reference = None  # joint angles the arm is told to take

    def look(self):
        """Fetch everything the logic needs in one transfer; many small ones cost more than the physics."""
        nodes = cloth.data.nodal_pos_w.torch[0]
        values = torch.cat([part.reshape(-1) for part in (
            robot.data.root_pose_w.torch[0], robot.data.body_link_pose_w.torch[0, self.hand], goal_position(),
            robot.data.body_link_jacobian_w.torch[0, self.row, :, :7], robot.data.joint_pos.torch[0, :7], nodes)]).cpu()
        self.valid = bool(torch.isfinite(values).all())
        if not self.valid:
            return
        root, hand, self.goal, jacobian, self.joints, self.nodes = values.split((7, 7, 3, 42, 7, nodes.numel()))
        self.nodes = self.nodes.view(-1, 3)
        self.cloth = self.nodes.mean(dim=0)
        jacobian = jacobian.view(6, 7)
        position, self.rotation = math_utils.subtract_frame_transforms(root[None, :3], root[None, 3:7], hand[None, :3], hand[None, 3:7])
        lever = math_utils.quat_apply(self.rotation, self.offset)
        self.position = position + lever
        base = math_utils.matrix_from_quat(math_utils.quat_inv(root[None, 3:7]))[0]
        linear, angular = base @ jacobian[:3], base @ jacobian[3:]
        self.jacobian = torch.cat([linear + torch.linalg.cross(angular, lever.T.expand_as(angular), dim=0), angular])

    def action(self, target, gripper, step_limit=0.07):
        """Next action towards a target position with the gripper pointing down.

        The joint targets themselves are moved a little every step until the
        gripper is where it should be. That also carries the arm's weight.
        """
        if board:  # the task's own hand moves by position; the fingers open and close step by step
            wanted = board.hand.target.clone()
            wanted[0, :3] = target[0].to(device) - torch.tensor([0.0, 0.0, FINGERTIP], device=device)
            action = board.steer(wanted, 1.0)
            action[0, 4] = gripper
            return action
        error, turn = math_utils.compute_pose_error(self.position, self.rotation, target, self.wanted, rot_error_type="axis_angle")
        error = error * min(1.0, step_limit / max(float(error.norm()), 1e-6))
        turn = turn * min(1.0, 0.4 / max(float(turn.norm()), 1e-6))
        damped = self.jacobian @ self.jacobian.T + 0.05 ** 2 * torch.eye(6)
        delta = self.jacobian.T @ torch.linalg.solve(damped, torch.cat([error, turn], dim=1)[0])
        if self.reference is None:
            self.reference = self.joints.clone()
        # Never far ahead of the arm, so it does not press hard when something is in the way.
        ahead = (self.reference + 0.12 * delta - self.joints).clamp(-0.15, 0.15)
        self.reference = self.joints + ahead
        action = torch.zeros((1, 8))
        action[0, :7] = ahead / self.scale
        action[0, 7] = gripper
        return action.to(device)


class Hold:
    """Without a policy the arm waits above the cloth, ready to be moved by hand. Nothing pretends to be learned."""

    def __init__(self):
        self.target = None

    def action(self):
        if self.target is None:
            self.target = arm.cloth[None].clone()
            self.target[0, 2] += 0.22
        if board:
            return board.scripted()  # simple fixed rules, shown as a scripted preview
        return arm.action(self.target, 1.0)


def goal_position():
    """Where the middle of the cloth should go (the robot's base is the origin)."""
    return board.center_of_goal()[None] if board else u.command_manager.get_command(goal_name)[:1, :3]


def hold_goal():
    if not board:
        u.command_manager.get_term(goal_name).time_left.fill_(DAY)


def observe():
    result = u.observation_manager.compute(update_history=True)
    return result["policy"]


def restart():
    """New episode with a new cloth position."""
    global observations, step, episode
    observations = env.reset()[0]["policy"]
    hold.target = None
    arm.reset()
    if policy is None or demo["active"] or demo["playback"] is not None:
        hold_goal()
    arm.look()
    step = 0
    episode += 1


def capture_state():
    return {
        "initial_robot_joint_pos": robot.data.joint_pos.torch[0].cpu().numpy().copy(),
        "initial_robot_joint_vel": robot.data.joint_vel.torch[0].cpu().numpy().copy(),
        "initial_cloth_nodal_state": cloth.data.nodal_state_w.torch[0].cpu().numpy().copy(),
        "initial_support_poses": np.stack([item.data.root_pose_w.torch[0].cpu().numpy() for item in supports]) if supports else np.zeros((0, 7)),
        "initial_task_target_pose": (board.memory() if board else u.command_manager.get_command(goal_name)[0]).cpu().numpy().copy(),
        "initial_previous_action": u.action_manager.action[0].cpu().numpy().copy(),
    }


def restore_state(state, offset=(0.0, 0.0)):
    def tensor(name):
        return torch.as_tensor(np.array(state[name]), dtype=torch.float32, device=device)

    everything = torch.zeros(1, dtype=torch.long, device=device)
    robot.write_joint_position_to_sim_index(position=tensor("initial_robot_joint_pos")[None], env_ids=everything)
    robot.write_joint_velocity_to_sim_index(velocity=tensor("initial_robot_joint_vel")[None], env_ids=everything)
    shift = torch.tensor(offset, dtype=torch.float32, device=device)
    nodes = tensor("initial_cloth_nodal_state")[None]
    nodes[..., :2] += shift
    cloth.write_nodal_state_to_sim_index(nodes, env_ids=everything)
    for item, pose in zip(supports, tensor("initial_support_poses")):
        pose[:2] += shift
        item.write_root_pose_to_sim_index(root_pose=pose[None], env_ids=everything)
    if board:
        board.remember(tensor("initial_task_target_pose"))
    else:
        u.command_manager.get_command(goal_name).copy_(tensor("initial_task_target_pose")[None])
    u.action_manager.action.copy_(tensor("initial_previous_action")[None])
    hold_goal()
    u.sim.forward()
    u.scene.update(dt=0.0)
    arm.look()


def load_demo(path):
    with np.load(path) as payload:
        values = {key: np.array(payload[key]) for key in payload.files}
    if "initial_cloth_nodal_state" not in values or values["initial_cloth_nodal_state"].shape != tuple(cloth.data.nodal_state_w.torch[0].shape) \
            or np.asarray(values["actions"]).shape[-1] != u.action_manager.total_action_dim:
        raise ValueError("This demonstration was not recorded in this cloth task")
    return values


def save_demo():
    if not demo["recording"] or not demo["actions"]:
        return
    folder = demo_directory / demo["user"]
    folder.mkdir(parents=True, exist_ok=True)
    slug = "-".join(demo["name"].strip().split()) or "Demo"
    slug = "".join(char for char in slug if char.isalnum() or char in "-_.")[:64]
    stem = f"{time.strftime('%Y%m%d-%H%M%S')}-{slug}"
    np.savez_compressed(folder / f"{stem}.npz", **{name: np.asarray(demo[name], dtype=np.float32) for name in ("observations", "actions", "ee_positions", "object_positions")}, **demo["initial"])
    atomic_json(folder / f"{stem}.json", {
        "name": demo["name"], "task": args.task_mode, "steps": len(demo["actions"]),
        "duration": round(len(demo["actions"]) * float(u.step_dt), 3), "created_at": time.time(), "format": "isaaclab3-cloth-v1"})
    print(f"Saved web demonstration {demo['user']}/{stem} ({len(demo['actions'])} steps)", flush=True)


def select_policy(path, name):
    global policy, checkpoint
    policy = load_actor(path)
    checkpoint = name
    u.cfg.episode_length_s = training_episode_s  # the policy knows only episodes of this length
    print(f"Loaded web policy {name}", flush=True)


def play_mode():
    if demo["recording"]:
        return "demo_recording"
    if demo["playback"] is not None:
        return "demo_playback"
    return "trained_policy" if policy else "scripted_preview"


def handle(command):
    """Apply one command of the website. True when only the picture has to be drawn again."""
    global paused, switch_requested, observations, step, policy, checkpoint
    kind = command.get("type")
    if kind == "camera_orbit":
        camera.orbit(float(command["delta_x"]), float(command["delta_y"]))
    elif kind == "camera_pan":
        camera.pan(float(command["delta_x"]), float(command["delta_y"]))
    elif kind == "camera_zoom":
        camera.zoom(float(command["delta"]))
    elif kind == "camera_reset":
        camera.reset()
    elif kind == "task_switch":
        if task_catalog.get(str(command.get("task"))) is None:
            raise ValueError(f"Unknown task {command.get('task')!r}")
        switch_requested = command["task"] != args.task_mode
    elif kind == "set_paused":
        paused = bool(command["paused"])
    elif kind == "reset_episode":
        if demo["recording"]:
            print("Ignoring episode reset while a demonstration is recording", flush=True)
        else:
            demo["playback"] = None
            restart()
    elif kind == "policy_load":
        if command.get("id"):
            select_policy(Path(str(command["path"])).resolve(), str(command["id"]))
        else:
            policy = checkpoint = None
            u.cfg.episode_length_s = DAY
        demo["active"], demo["playback"] = False, None
        restart()
        atomic_json(output / "status.json", {"status": "ready", "task": args.task_mode, "mode": play_mode(),
                                             "checkpoint": checkpoint, "hot_swapped_at": time.time()})
    elif kind == "policy_evaluate":
        if policy is None:
            raise RuntimeError("Load a trained policy before starting demonstration evaluation")
        values = load_demo(command["path"])
        variation = max(0.0, min(0.15, float(command.get("position_variation", 0.0))))
        demo["active"], demo["playback"] = False, None
        restart()
        restore_state(values, np.random.uniform(-variation, variation, size=2))
        observations = observe()
        paused = bool(command.get("pause_after_load", True))
    elif kind == "demo_start":
        if not demo["recording"]:
            demo.update(active=True, recording=True, playback=None, name=str(command["name"]), user=str(command["user"]), movement=np.zeros(3), gripper=1.0,
                        observations=[], actions=[], ee_positions=[], object_positions=[], target=arm.position.clone())
            arm.reset()
            hold_goal()
            u.cfg.episode_length_s = DAY
            demo["initial"] = capture_state()
            paused = False
    elif kind == "demo_control":
        if demo["active"]:
            demo["movement"] = np.asarray(command["movement"], dtype=np.float32)
            if float(command.get("gripper", 0)) != 0:
                demo["gripper"] = float(command["gripper"])
    elif kind == "demo_stop":
        save_demo()
        demo.update(active=False, recording=False)
        u.cfg.episode_length_s = training_episode_s if policy else DAY
        hold.target = arm.position.clone()
    elif kind == "demo_play":
        values = load_demo(command["path"])
        u.cfg.episode_length_s = DAY
        demo.update(active=False, recording=False, playback=values["actions"], index=0)
        restart()
        restore_state(values)
        observations = observe()
        paused = False
    elif kind == "scene_replace" and not command.get("assets"):
        pass
    elif kind in {"scene_replace", "scene_spawn"}:
        print("Added scene objects are not shown in cloth tasks yet", flush=True)
    else:
        print(f"Ignoring command {kind}", flush=True)
    return str(kind).startswith("camera_")


def read_commands():
    changed = moved = False
    for path in sorted(control_directory.glob("*.json")):
        command = {}
        try:
            command = json.loads(path.read_text(encoding="utf-8"))
            moved |= handle(command)
        except Exception as error:  # noqa: BLE001 - a wrong command must not end the live view
            print(f"Isaac web command failed: {type(error).__name__}: {error}", flush=True)
            if command.get("type") == "policy_load":
                atomic_json(output / "status.json", {"status": "error", "task": args.task_mode, "mode": play_mode(),
                                                     "checkpoint": checkpoint, "error": f"{type(error).__name__}: {error}"})
        path.unlink(missing_ok=True)
        changed = True
        if switch_requested:
            break
    if moved:
        camera.apply()
    return changed


def next_action():
    """What the arm does now: recorded, by hand, by the policy or waiting."""
    if demo["playback"] is not None:
        if demo["index"] < len(demo["playback"]):
            demo["index"] += 1
            return torch.as_tensor(demo["playback"][demo["index"] - 1][None], device=device)
        demo["playback"] = None
        u.cfg.episode_length_s = training_episode_s if policy else DAY
        hold.target = arm.position.clone()
    if demo["active"]:
        target = demo["target"]
        target += torch.as_tensor(demo["movement"], dtype=torch.float32)[None] * 0.0045
        target[0] = torch.minimum(torch.maximum(target[0], torch.tensor([0.20, -0.45, 0.0 if board else 0.008])), torch.tensor([0.80, 0.45, 0.80]))
        action = arm.action(target, demo["gripper"])
        if demo["recording"]:
            demo["observations"].append(observations[0].cpu().numpy())
            demo["actions"].append(action[0].cpu().numpy())
            demo["ee_positions"].append(arm.position[0].numpy().copy())
            demo["object_positions"].append(arm.cloth.numpy().copy())
        return action
    if policy is not None:
        return policy(observations)
    return hold.action()


def draw_lines(image):
    """Markings and stitches of the task, hidden where something is in front of them."""
    depth = sensor.data.output["distance_to_image_plane"]
    depth = getattr(depth, "torch", depth)[0, ..., 0].cpu().numpy()
    draw = ImageDraw.Draw(image)
    for points, color, width in board.drawing():
        points = points.cpu().numpy()
        fine = np.concatenate([np.linspace(a, b, 6)[:-1] for a, b in zip(points[:-1], points[1:])] + [points[-1:]])
        spots = [camera.pixel(point + [0.0, 0.0, 0.001]) for point in fine]
        seen = [spot is not None and 0 <= spot[0] < WIDTH and 0 <= spot[1] < HEIGHT and not 0 < depth[int(spot[1]), int(spot[0])] < spot[2] - 0.012 for spot in spots]
        for a, b, first, second in zip(spots[:-1], spots[1:], seen[:-1], seen[1:]):
            if first and second:
                draw.line([a[:2], b[:2]], fill=color, width=width)


def publish_frame():
    pixels = sensor.data.output["rgb"]
    pixels = getattr(pixels, "torch", pixels)[0, ..., :3].cpu().numpy()
    image = Image.fromarray(np.ascontiguousarray(pixels, dtype=np.uint8))
    # The goal is only a number in the simulation; draw it as a ring.
    if board:
        draw_lines(image)
    goal = arm.goal.numpy()
    spot = None if board else camera.pixel(goal)
    if spot:
        reached = float((arm.cloth - arm.goal).norm()) < 0.05
        color = (46, 204, 113) if reached else (255, 140, 0)
        radius = max(6.0, 0.05 / spot[2] / HALF_WIDTH * WIDTH / 2)
        draw = ImageDraw.Draw(image)
        draw.ellipse([spot[0] - radius, spot[1] - radius, spot[0] + radius, spot[1] + radius], outline=color, width=4)
        draw.ellipse([spot[0] - 3, spot[1] - 3, spot[0] + 3, spot[1] + 3], fill=color)
    temporary = output / "frame.jpg.next"
    image.save(temporary, format="JPEG", quality=max(50, min(95, args.jpeg_quality)))
    os.replace(temporary, output / "frame.jpg")


def publish_metadata():
    playing = demo["playback"] is not None
    atomic_json(output / "metadata.json", {
        "engine": "isaaclab", "task": args.task_mode, "episode": episode, "step": step, "reward": reward,
        "simulation_time": step * float(u.step_dt), "paused": paused, "mode": play_mode(),
        "demo_recording": demo["recording"], "demo_steps": len(demo["actions"]),
        "demo_playback_step": demo["index"] if playing else None,
        "demo_playback_steps": len(demo["playback"]) if playing else None,
        "checkpoint": checkpoint,
        "object_position": arm.cloth.tolist(),
        "object_velocity": None,
        "end_effector_position": arm.position[0].tolist(),
        "demo_target_position": demo["target"][0].tolist() if demo["active"] else None,
        "goal_position": arm.goal.tolist(),
        "camera": {"azimuth": camera.azimuth, "elevation": camera.elevation, "distance": camera.distance, "lookat": camera.target.tolist()},
        "render_camera": camera.metadata(), "web_assets": [],
    })


def only_for_policies(function):
    """Training ends an episode at the slightest overspeed; people may go on."""
    @functools.wraps(function)
    def check(*arguments, **parameters):
        ended = function(*arguments, **parameters)
        return ended if policy is not None and not demo["active"] and demo["playback"] is None else torch.zeros_like(ended)
    return check


def training_active():
    global training_checked, training_running
    if time.monotonic() > training_checked + 2.0:
        training_checked = time.monotonic()
        training_running = any(read_json(path).get("status") in {"starting", "training"} for path in (ROOT / "web_training_runs").glob("*/status.json"))
    return training_running


signal.signal(signal.SIGTERM, stop_worker)
signal.signal(signal.SIGINT, stop_worker)
started = time.monotonic()
entry = task_catalog.get(args.task_mode)
if entry is None:
    raise SystemExit(f"Unknown task {args.task_mode}")
if entry.get("module"):
    __import__(entry["module"])

config_name = gym.spec(entry["play_env"]).kwargs["env_cfg_entry_point"]
module_name, class_name = config_name.split(":")
config = resolve_presets(getattr(__import__(module_name, fromlist=[class_name]), class_name)())
config.play_mode()
config.scene.num_envs = 1
config.seed = int(time.time()) % 100000
training_episode_s = float(config.episode_length_s)
config.episode_length_s = DAY
policy = checkpoint = None
demo = {"active": False, "recording": False, "playback": None, "index": 0, "actions": []}
for name, term in vars(config.terminations).items():
    if term is not None and name not in ("time_out", "seam_finished"):
        term.func = only_for_policies(term.func)
has_board = hasattr(config, "board")  # tasks with their own hand, goal and drawing (isaac_sewing_tasks.py)
if not has_board:
    goal_name = next(name for name, term in vars(config.commands).items() if term is not None)
    getattr(config.commands, goal_name).debug_vis = False
    getattr(config.commands, goal_name).success_vis_colors = ((0.58, 0.45, 0.34), (0.42, 0.62, 0.40))  # the table turns green at the goal
config.scene.web_camera = CameraCfg(
    prim_path="{ENV_REGEX_NS}/WebCamera", width=WIDTH, height=HEIGHT, data_types=["rgb", "distance_to_image_plane"] if has_board else ["rgb"],
    spawn=sim_utils.PinholeCameraCfg(focal_length=24.0, horizontal_aperture=20.955, clipping_range=(0.05, 100.0)),
    offset=CameraCfg.OffsetCfg(pos=(1.4, 1.0, 0.8), convention="opengl"),
    renderer_cfg=NewtonWarpRendererCfg(enable_shadows=True),
)
env = gym.make(entry["play_env"], cfg=config)
u = env.unwrapped
device = u.device
robot, cloth, sensor = u.scene["robot"], u.scene["deformable"], u.scene["web_camera"]
supports = [u.scene[name] for name in ("support_neg_y", "support_pos_y") if name in u.scene.keys()]

paused = switch_requested = False
step, episode, reward = 0, -1, 0.0
training_checked, training_running = 0.0, False
hold = Hold()

try:
    with torch.inference_mode():
        env.reset()
        board = sys.modules[entry["module"]].board(u) if has_board else None
        arm = Arm()
        restart()
        observation_size = observations.shape[1]
        camera = Camera(entry.get("camera") or {"target": (0.4, 0.0, 0.15), "orbit": (40.0, 25.0, 1.3)})
        selected = read_json(selection_directory / "selected_policy.json")
        if selected.get("path") and Path(selected["path"]).is_file():
            try:
                select_policy(Path(selected["path"]), selected.get("id"))
                restart()
            except Exception as error:  # noqa: BLE001 - show the task even if the policy does not fit
                print(f"Could not load policy {selected.get('id')}: {type(error).__name__}: {error}", flush=True)
        ready = False
        redraw = 0
        next_frame = time.monotonic()
        while not stopping and not switch_requested:
            if read_commands():
                redraw = 2
            if switch_requested:
                break
            if not paused:
                result = env.step(next_action())
                observations, reward = result[0]["policy"], float(result[1][0])
                step += 1
                if bool(result[2][0] or result[3][0]):  # the environment has already started a new episode
                    hold.target = None
                    if policy is None or demo["active"]:
                        hold_goal()
                    arm.reset()
                    step = 0
                    episode += 1
                arm.look()
                if not arm.valid:
                    # The cloth contact can blow up numerically. A fresh episode repairs it; otherwise start over completely.
                    print("The physics became unstable; starting a new episode", flush=True)
                    demo.update(active=False, recording=False, playback=None)
                    reward = 0.0
                    restart()
                    if not arm.valid:
                        raise RuntimeError("The physics stayed unstable after a reset")
            elif redraw:
                redraw -= 1
                sensor.update(float(u.step_dt), force_recompute=True)
            # When the GPU is busy (training), every second image is left out so the movement stays closer to real time.
            late = time.monotonic() > next_frame + 0.01
            if (redraw or not ready) if paused else not (late and step % 2):
                publish_frame()
            publish_metadata()
            if not ready:
                ready = True
                atomic_json(output / "status.json", {"status": "ready", "task": args.task_mode, "mode": play_mode(), "checkpoint": checkpoint,
                                                     "startup_seconds": round(time.monotonic() - started, 3)})
                print(f"Live view of {args.task_mode} ready after {time.monotonic() - started:.1f} s", flush=True)
            period = 1.0 / max(1.0, args.training_max_fps if training_active() else args.max_fps)
            next_frame = max(next_frame + period, time.monotonic())
            time.sleep(max(0.0, next_frame - time.monotonic()))
except BaseException:
    import traceback
    traceback.print_exc()
    sys.stdout.flush()
    os._exit(1)
print(f"Live view of {args.task_mode} ends", flush=True)
sys.stdout.flush()
os._exit(0)  # the process owns nothing that needs closing; tearing down the GPU context takes seconds
