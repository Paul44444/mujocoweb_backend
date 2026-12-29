"""Physics check of the task ``gear_rod`` without any learned policy.

A scripted controller that knows the exact gear pose must be able to seat the
gear, and one that aims beside the rod must not count as a success.

Run: test_gear_rod.py [--image /tmp/gear.png --enable_cameras] with Isaac Lab's Python.
"""
import argparse
import os

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--num_envs", type=int, default=16)
parser.add_argument("--image", default="")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.headless = True
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from isaaclab_tasks.direct.factory import factory_utils  # noqa: E402

import isaac_gear_rod_task as task  # noqa: E402


def main():
    cfg = task.FrankaGearRodEnvCfg()
    cfg.scene.num_envs = args.num_envs
    cfg.seed = 3
    if args.image:
        cfg.viewer.eye, cfg.viewer.lookat = (0.95, 0.28, 0.22), (0.6, 0.0, 0.05)
        cfg.viewer.origin_type, cfg.viewer.env_index = "env", 0
        cfg.viewer.resolution = (960, 720)
    env = gym.make(task.TRAIN_TASK_ID, cfg=cfg, render_mode="rgb_array" if args.image else None)
    raw = env.unwrapped

    def picture(name):
        if args.image:
            from PIL import Image

            for _ in range(8):
                frame = env.render()
            Image.fromarray(frame).save(args.image.replace(".png", f"_{name}.png"))

    def hole_and_goal():
        common = (raw.cfg_task.name, raw.cfg_task.fixed_asset_cfg, raw.num_envs, raw.device)
        return (factory_utils.get_held_base_pose(raw.held_pos, raw.held_quat, *common)[0],
                factory_utils.get_target_held_base_pose(raw.fixed_pos, raw.fixed_quat, *common)[0])

    def episode(offset):
        env.reset()
        hole, goal = hole_and_goal()
        start = (hole - goal)[:, 2]
        print("start: gear above seat (mm)", (start * 1000).round().tolist(), flush=True)
        assert (start > 0.03).all() and (start < 0.08).all(), "gear does not start above the rod"
        picture("start")
        integral = torch.zeros((raw.num_envs, 2), device=raw.device)
        for step in range(148):
            hole, goal = hole_and_goal()
            error = goal - hole
            error[:, 0] += offset
            side, height = error[:, :2].norm(dim=1, keepdim=True), -error[:, 2:]
            on_rod = height < 0.029
            integral = (integral + 0.05 * error[:, :2]).clamp(-0.004, 0.004) * (~on_rod)
            # Look ahead by the controller's lag so the arm does not swing around the rod.
            command = torch.zeros((raw.num_envs, 6), device=raw.device)
            command[:, :2] = torch.where(on_rod, error[:, :2], 3.0 * (error[:, :2] + integral - 0.35 * raw.ee_linvel_fd[:, :2]))
            down = on_rod | (side < 0.0006)
            hover = (0.034 - height) - 0.35 * raw.ee_linvel_fd[:, 2:]
            command[:, 2:3] = torch.where(down, torch.full_like(height, -0.02), 3.0 * hover)
            action = command.clone()
            action[:, :3] = (command[:, :3] / raw.pos_threshold).clamp(-1, 1)
            obs, reward, _, _, _ = env.step(action)
            if step % 20 == 19:
                hole, goal = hole_and_goal()
                tilt = 2 * raw.held_quat[:, 1:3].norm(dim=1).asin() * 57.3
                print('step', step + 1, 'height', ((hole - goal)[:, 2] * 1000).round().int().tolist(), 'side(um)', ((hole - goal)[:, :2].norm(dim=1) * 1e6).int().tolist(), 'tilt', tilt.round(decimals=1).tolist(), flush=True)
            assert torch.isfinite(obs["policy"]).all() and torch.isfinite(reward).all()
        hole, goal = hole_and_goal()
        height = (hole - goal)[:, 2]
        success = raw._get_curr_successes(raw.cfg_task.success_threshold)
        print("end: height (mm)", (height * 1000).round(decimals=1).tolist(), "success", success.float().mean().item(),
              "reward", reward.mean().item(), flush=True)
        return success, height, reward

    success, height, good = episode(0.0)
    picture("seated")
    assert success.float().mean() >= 0.9, "a gear held exactly over the rod must slide on"
    assert (height > -0.001).all(), "the gear sinks into the plate"
    print("PASS gear slides onto the rod", flush=True)
    miss, height, bad = episode(0.010)
    picture("missed")
    assert miss.float().mean() == 0, "beside the rod must not count"
    assert (height > 0.02).float().mean() >= 0.9, "the gear passes through the rod"
    assert good.mean() > 2 * bad.mean(), "the reward does not separate success and failure"
    print("PASS a gear beside the rod is blocked and not counted", flush=True)
    print("GEAR_ROD_TEST PASS", flush=True)


try:
    main()
except BaseException:  # noqa: BLE001
    import traceback

    traceback.print_exc()
    print("GEAR_ROD_TEST FAIL", flush=True)
finally:
    os._exit(0)
