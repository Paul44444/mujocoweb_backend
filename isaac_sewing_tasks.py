"""Two production steps of sewing, with the cotton of isaac_cotton_task.py.

Isaac-Align-Cotton-Franka: push a cut piece, lying shifted, turned and wrinkled on the table, flat onto its marking.
Isaac-Sew-Cotton-Franka:   a sewing machine transports the cloth; guide it so that the needle follows the marked line.

The gripper points down and works like two fingertips on the cloth: move, turn, press and spread. The machine is
simplified: presser foot and feed dogs hold and transport the cloth by friction, the needle does not hinder it, and
the stitches are only recorded. ``GuideActionCfg``, the scene and the physics are shared, so further steps can follow.
"""
import math

import gymnasium as gym
import numpy as np
import torch
import warp as wp

import isaaclab.sim as sim_utils
import isaaclab.utils.math as math_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.controllers import DifferentialIKControllerCfg
from isaaclab.envs import mdp as base_mdp
from isaaclab.envs.mdp.actions.actions_cfg import DifferentialInverseKinematicsActionCfg
from isaaclab.envs.mdp.actions.task_space_actions import DifferentialInverseKinematicsAction
from isaaclab.managers import EventTermCfg, ManagerTermBase, ObservationGroupCfg, ObservationTermCfg, RewardTermCfg, SceneEntityCfg, TerminationTermCfg
from isaaclab.utils import configclass
from isaaclab_tasks.core.lift.config.franka_soft.agents.rsl_rl_ppo_cfg import FrankaClothPPORunnerCfg

from isaac_cloth_solver import ClothVBD
from isaac_cotton_task import HEIGHT, WEIGHT, WIDTH, CottonLiftEnvCfg, cloth_mesh

COLUMNS_LIVE, COLUMNS_TRAIN = 28, 20  # triangles across the cloth: 7 mm and 10 mm
THICKNESS = 0.002  # the cloth rests this high above the table [m]
READY = (0.45, 0.0, 0.04)  # fingertips at the start of an episode [m]
# Friction against cotton (the contact takes the geometric mean with the cloth's own 0.6)
FRICTION = {"finger": 1.35, "Table": 0.10}  # rubber fingertips 0.9, smooth sewing table 0.25

NEEDLE = (0.55, 0.0)  # [m]
FEED = 0.020  # [m/s]: about 480 stitches of 2.5 mm per minute, a beginner's speed
FOOT_FORCE, FOOT_GRIP = 15.0, 0.4  # pressure of the presser foot [N] and friction of the feed dogs against the smooth foot
FOOT_SIZE = (0.012, 0.010)  # half of the area the feed dogs grip [m]
SEAM_POINTS = 37
CLOSEST = 0.035  # the hand stays this far in front of the needle [m]
PRESS = -0.004  # target height of the fingertips when a hand without a policy presses [m]
TURN = 4.0  # how eagerly the hand without a policy turns the cloth [1/s]
ALONE = 0.75  # share of the seam after which the machine runs without the hand


# --- The hand -------------------------------------------------------------------------------------------------------

class GuideAction(DifferentialInverseKinematicsAction):
    """Five numbers from -1 to 1: move x, y, z, turn about the vertical axis, and open or close the fingers."""

    @property
    def action_dim(self):
        return 5

    @property
    def action_names(self):
        return ["x", "y", "z", "turn", "spread"]

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.fingers = self._asset.find_joints("panda_finger_joint1")[0]
        self.low, self.high = (torch.tensor(limit, device=self.device) for limit in cfg.workspace)
        self.target = torch.zeros(self.num_envs, 5, device=self.device)  # x, y, z, yaw, finger position
        self.fresh = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        self.down = torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=self.device)

    def pose(self):
        """Position between the fingertips, yaw and finger opening."""
        position, rotation = self._compute_frame_pose()
        side = math_utils.quat_apply(rotation, torch.tensor([[0.0, -1.0, 0.0]], device=self.device).expand(self.num_envs, 3))
        yaw = torch.atan2(-side[:, 0], side[:, 1])
        return torch.cat([position, yaw[:, None], self._asset.data.joint_pos.torch[:, self.fingers]], dim=1)

    def settle(self):
        """The first target of an episode is where the hand is."""
        if self.fresh.any():
            self.target = torch.where(self.fresh[:, None], self.pose(), self.target)
            self.fresh[:] = False

    def process_actions(self, actions):
        self.settle()
        self._raw_actions[:] = actions
        now = self.pose()
        target = self.target + self._raw_actions.clamp(-1.0, 1.0) * self._scale
        # The target stays close to the hand: its lead is the force with which the hand pushes.
        reach = torch.tensor([0.03, 0.03, 0.02, 0.3, 1.0], device=self.device)
        target = torch.maximum(torch.minimum(target, now + reach), now - reach)
        self.target = torch.maximum(torch.minimum(target, self.high), self.low)

    def apply_actions(self):
        position, rotation = self._compute_frame_pose()
        turn = self.target[:, 3]
        zero = torch.zeros_like(turn)
        wanted = math_utils.quat_mul(math_utils.quat_from_euler_xyz(zero, zero, turn), self.down.expand(self.num_envs, 4))
        self._ik_controller.set_command(torch.cat([self.target[:, :3], wanted], dim=1), position, rotation)
        joints = self._asset.data.joint_pos.torch[:, self._joint_ids]
        wanted = self._ik_controller.compute(position, rotation, self._compute_frame_jacobian(), joints)
        # The motors carry the arm's own weight, as in the real Franka; otherwise the hand would sink onto the cloth.
        weight = self._asset.data.gravity_compensation_forces.torch[:, self._jacobi_joint_ids]
        self._asset.set_joint_effort_target_index(target=weight, joint_ids=self._joint_ids)
        self._asset.set_joint_position_target_index(target=wanted, joint_ids=self._joint_ids)
        self._asset.set_joint_position_target_index(target=self.target[:, 4:5], joint_ids=self.fingers)

    def reset(self, env_ids=None):
        super().reset(env_ids)
        self.fresh[slice(None) if env_ids is None else env_ids] = True


@configclass
class GuideActionCfg(DifferentialInverseKinematicsActionCfg):
    class_type: type = GuideAction
    workspace: tuple = ((0.25, -0.25, -0.012, -0.9, 0.0), (0.70, 0.25, 0.20, 0.9, 0.04))


@configclass
class ActionsCfg:
    guide = GuideActionCfg(
        asset_name="robot", joint_names=["panda_joint.*"], body_name="panda_hand", scale=(0.008, 0.008, 0.005, 0.06, 0.005),
        controller=DifferentialIKControllerCfg(command_type="pose", use_relative_mode=False, ik_method="dls", ik_params={"lambda_val": 0.05}),
        body_offset=DifferentialInverseKinematicsActionCfg.OffsetCfg(pos=(0.0, 0.0, 0.1124)))  # the very tip of the fingers


# --- What happens on the table --------------------------------------------------------------------------------------

class Board:
    """Shared part of both tasks: the cloth as an even grid of material points, however fine its mesh is."""

    GRID = (21, 19)

    def __init__(self, env):
        self.env, self.device, self.n = env, env.device, env.num_envs
        self.cloth, self.hand = env.scene["deformable"], env.action_manager.get_term("guide")
        self.origin = env.scene.env_origins
        columns = round(env.cfg.scene.deformable.spawn.edge_refinement)
        points, faces = cloth_mesh(WIDTH, HEIGHT, WIDTH / columns)
        self.rest = torch.tensor(points[:, :2], dtype=torch.float32, device=self.device)
        across, along = np.meshgrid(np.linspace(-WIDTH / 2, WIDTH / 2, self.GRID[0]), np.linspace(-HEIGHT / 2, HEIGHT / 2, self.GRID[1]), indexing="ij")
        spots = np.stack([across, along], -1).reshape(-1, 1, 2)
        a, b, c = (points[faces[:, k], :2][None] for k in range(3))
        cross = lambda u, v: u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]  # noqa: E731
        area = cross(b - a, c - a)
        weights = np.stack([cross(b - spots, c - spots), cross(c - spots, a - spots), cross(a - spots, b - spots)], -1) / area[..., None]
        best = weights.min(-1).argmax(1)
        self.corners = torch.tensor(faces[best], device=self.device).long()
        self.weights = torch.tensor(weights[np.arange(len(best)), best], dtype=torch.float32, device=self.device)[None, :, :, None]
        self.steps = torch.zeros(self.n, dtype=torch.long, device=self.device)
        self.succeeded = torch.zeros(self.n, dtype=torch.bool, device=self.device)
        self.seen = None

    def grid(self):
        nodes = self.cloth.data.nodal_pos_w.torch - self.origin[:, None]
        return (nodes[:, self.corners] * self.weights).sum(2).view(self.n, *self.GRID, 3)

    @staticmethod
    def sample(grid, spots):
        """World position of material points (E, K, 2), bilinear between the grid points."""
        e, nx, ny, _ = grid.shape
        u = ((spots[..., 0] / WIDTH + 0.5) * (nx - 1)).clamp(0, nx - 1.001)
        v = ((spots[..., 1] / HEIGHT + 0.5) * (ny - 1)).clamp(0, ny - 1.001)
        i, j = u.long(), v.long()
        u, v = (u - i)[..., None], (v - j)[..., None]
        flat = grid.view(e, -1, 3)
        take = lambda a, b: flat.gather(1, (a * ny + b)[..., None].expand(-1, -1, 3))  # noqa: E731
        return (take(i, j) * (1 - u) + take(i + 1, j) * u) * (1 - v) + (take(i, j + 1) * (1 - u) + take(i + 1, j + 1) * u) * v

    def place(self, ids, center, yaw, slack=None, direction=None):
        """Lay the cloth down turned and shifted. slack: share of its length that is gathered in waves along ``direction``."""
        flat = self.rest[None].expand(len(ids), -1, -1)
        height = torch.full(flat.shape[:2], THICKNESS + 0.0005, device=self.device)
        if slack is not None:
            axis = torch.stack([direction.cos(), direction.sin()], -1)[:, None]
            along = (flat * axis).sum(-1)
            number = 2 * math.pi / 0.05  # one wave every 5 cm
            # A sine wave of height h is longer than its base by (h * number)^2 / 4.
            swell = 2 * slack.clamp(min=0).sqrt() / number
            phase = direction * 7
            height = height + swell[:, None] * (1 + torch.sin(number * along + phase[:, None]))
            flat = flat - axis * (along * slack[:, None])[..., None]
        c, s = yaw.cos()[:, None], yaw.sin()[:, None]
        state = self.cloth.data.default_nodal_state_w.torch[ids].clone()
        state[..., 0] = c * flat[..., 0] - s * flat[..., 1] + center[:, 0:1] + self.origin[ids, 0:1]
        state[..., 1] = s * flat[..., 0] + c * flat[..., 1] + center[:, 1:2] + self.origin[ids, 1:2]
        state[..., 2] = height
        state[..., 3:] = 0.0
        self.cloth.write_nodal_state_to_sim_index(state, env_ids=ids)

    def reset(self, ids):
        self.report = {"Metrics/success_rate": self.succeeded[ids].float().mean()}
        if self.seen is not None:
            self.report.update(self.measures(ids))
        self.succeeded[ids] = False
        self.steps[ids] = 0
        self.lay(ids)
        self.seen = None

    def look(self):
        """Evaluate the situation once per step, whoever asks first."""
        if self.seen == self.env.common_step_counter:
            return self
        fresh, self.seen = self.seen is None, self.env.common_step_counter
        self.now = self.grid()
        self.tip = self.hand.pose()
        self.evaluate(fresh)
        return self

    def hand_view(self, reference):
        """What the policy knows about the hand: where it is, how it moves and how hard it pushes."""
        self.hand.settle()
        tip, target = self.tip, self.hand.target
        return torch.cat([(tip[:, :3] - reference) * 10, tip[:, 3:4], tip[:, 4:5] * 25, (target - tip)[:, :4] * 30,
                          self.env.scene["robot"].data.joint_vel.torch[:, :7] * 0.3, self.hand.raw_actions.clamp(-1, 1)], dim=1)

    def random(self, count, low, high):
        return torch.rand(count, device=self.device) * (high - low) + low

    def measures(self, ids):
        return {}

    def memory(self):
        """What a recorded demonstration needs besides robot and cloth."""
        return torch.zeros(1, device=self.device)

    def remember(self, values):
        self.steps[:] = 0
        self.hand.fresh[:] = True
        self.seen = None

    def steer(self, wanted, gain=0.6):
        """Action that brings the hand to (x, y, z, yaw, finger position)."""
        self.hand.settle()
        return ((wanted - self.hand.target) * gain / self.hand._scale).clamp(-1, 1)


class AlignBoard(Board):
    """The piece belongs on its marking, flat and without wrinkles."""

    def __init__(self, env):
        super().__init__(env)
        x, y = np.meshgrid(np.linspace(-WIDTH / 2, WIDTH / 2, 5), np.linspace(-HEIGHT / 2, HEIGHT / 2, 5), indexing="ij")
        self.marks = torch.tensor(np.stack([x, y], -1).reshape(-1, 2), dtype=torch.float32, device=self.device)[None].expand(self.n, -1, -1)
        self.center = torch.tensor([0.47, 0.0], device=self.device)
        self.goal = torch.cat([self.marks + self.center, torch.full_like(self.marks[..., :1], THICKNESS)], -1)
        self.phase = torch.zeros(self.n, dtype=torch.long, device=self.device)
        self.plan = torch.zeros(self.n, 5, device=self.device)
        self.wait = torch.zeros(self.n, dtype=torch.long, device=self.device)

    def lay(self, ids):
        k = len(ids)
        offset = torch.stack([self.random(k, -0.05, 0.05), self.random(k, -0.06, 0.06)], -1)
        self.place(ids, self.center + offset, self.random(k, -0.45, 0.45), self.random(k, -0.02, 0.05).clamp(min=0), self.random(k, 0.0, math.pi))
        self.phase[ids] = self.wait[ids] = 0

    def evaluate(self, fresh):
        self.points = self.sample(self.now, self.marks)
        self.offset = self.points - self.goal
        distance = self.offset.norm(dim=-1)
        self.error, self.worst = distance.mean(1), distance.amax(1)
        self.good = (self.error < 0.005) & (self.worst < 0.010)
        if not fresh:
            self.steps += 1
            self.succeeded = self.good  # it has to lie there at the end, not only pass by

    def measures(self, ids):
        return {"Metrics/error_mm": self.error[ids].mean() * 1000}

    def observe(self):
        self.look()
        middle = self.points.mean(1)
        return torch.cat([self.offset.flatten(1) * 20, self.hand_view(middle)], dim=1)

    def scripted(self):
        """Without a policy: press, shift and turn the middle of the piece, let go, look again."""
        self.look()
        pose = self.pose_of_cloth()
        tip, action = self.tip, None
        # 0 above the cloth, 1 press, 2 move, 3 let go
        above = torch.cat([pose[:, :2], torch.full_like(pose[:, :1], 0.03), pose[:, 2:3], torch.full_like(pose[:, :1], 0.04)], 1)
        start = self.phase == 0
        self.plan[start] = above[start]
        ready = (tip[:, :4] - self.plan[:, :4]).abs().amax(1) < 0.012
        go = start & ready
        self.phase[go], self.wait[go] = 1, 0
        press = self.phase == 1
        self.plan[press, 2] = -0.004
        self.wait += 1
        go = press & (self.wait > 12)
        # Move by what is missing at this moment.
        self.plan[go, :2] += (self.center - pose[:, :2])[go]
        self.plan[go, 3] -= pose[go, 2]
        self.phase[go], self.wait[go] = 2, 0
        move = self.phase == 2
        done = move & (((tip[:, [0, 1, 3]] - self.plan[:, [0, 1, 3]]).abs().amax(1) < 0.002) & (self.wait > 5) | (self.wait > 60))
        self.phase[done], self.wait[done] = 3, 0
        self.plan[self.phase == 3, 2] = 0.03
        back = (self.phase == 3) & (tip[:, 2] > 0.02) & (self.worst > 0.006)
        self.phase[back] = 0
        action = self.steer(self.plan)
        action[move] *= 0.5
        return action

    def pose_of_cloth(self):
        """Middle and direction of the piece (best rigid fit)."""
        middle = self.points[..., :2].mean(1)
        p, q = self.points[..., :2] - middle[:, None], self.marks
        sine = (q[..., 0] * p[..., 1] - q[..., 1] * p[..., 0]).sum(1)
        cosine = (q * p).sum((1, 2))
        return torch.cat([middle, torch.atan2(sine, cosine)[:, None]], 1)

    def drawing(self):
        """Lines for the website: (points, colour, width)."""
        self.look()
        corners = self.goal[0].view(5, 5, 3)
        outline = torch.cat([corners[:, 0], corners[-1, :], corners[:, -1].flip(0), corners[0, :].flip(0)])
        return [(outline, (46, 204, 113) if self.good[0] else (255, 140, 0), 4)]

    def center_of_goal(self):
        return torch.cat([self.center, torch.tensor([THICKNESS], device=self.device)])


class SewBoard(Board):
    """The marked line has to run through under the needle."""

    LOOK = (0.0, 0.01, 0.02, 0.03, 0.05, 0.07)

    def __init__(self, env):
        super().__init__(env)
        self.needle = torch.tensor(NEEDLE, device=self.device)
        self.q = torch.linspace(0, 1, SEAM_POINTS, device=self.device)[None]
        self.line = torch.zeros(self.n, SEAM_POINTS, 2, device=self.device)  # of the seam, on the cloth
        self.progress = torch.zeros(self.n, device=self.device)
        self.total, self.count, self.largest = (torch.zeros(self.n, device=self.device) for _ in range(3))
        self.stitches = []  # on the cloth of the first environment, for the picture
        self.speed = torch.zeros(self.n, device=self.device)
        self.finished = torch.zeros(self.n, dtype=torch.bool, device=self.device)

    def lay(self, ids):
        k = len(ids)
        # Half of the lines are nearly straight, the others curved like an armhole or a waist.
        curved = (torch.rand(k, device=self.device) < 0.5).float()
        bow, wave = self.random(k, -0.014, 0.014) * curved, self.random(k, -0.006, 0.006) * curved
        y = bow[:, None] * torch.sin(math.pi * self.q) + wave[:, None] * torch.sin(2 * math.pi * self.q)
        x = (0.5 * WIDTH - 0.01 - (WIDTH - 0.02) * self.q).expand(k, -1)
        self.line[ids] = torch.stack([x, y], -1)
        first, second = self.line[ids, 0], self.line[ids, 1]
        slope = torch.atan2(first[:, 1] - second[:, 1], first[:, 0] - second[:, 0])
        yaw = self.random(k, -0.15, 0.15) - slope
        aside = self.random(k, -0.004, 0.004)
        c, s = yaw.cos(), yaw.sin()
        center = torch.stack([self.needle[0] - c * first[:, 0] + s * first[:, 1], self.needle[1] + aside - s * first[:, 0] - c * first[:, 1]], -1)
        self.place(ids, center, yaw)
        for value in (self.progress, self.total, self.count, self.largest):
            value[ids] = 0.0
        self.finished[ids] = False
        self.speed[ids] = 0.0
        if bool((ids == 0).any()):
            self.stitches = []
        solver = ClothVBD.latest
        foot, velocity = wp.to_torch(solver.feed_foot), wp.to_torch(solver.feed_velocity)
        foot[ids] = torch.cat([self.needle.expand(k, 2) + self.origin[ids, :2], torch.full((k, 1), THICKNESS, device=self.device)], 1)
        velocity[ids] = 0.0

    def evaluate(self, fresh):
        self.points = self.sample(self.now, self.line)
        path = self.points[..., :2] - self.needle
        a, d = path[:, :-1], path[:, 1:] - path[:, :-1]
        t = (-(a * d).sum(-1) / (d * d).sum(-1).clamp(min=1e-9)).clamp(0, 1)
        nearest = a + d * t[..., None]
        distance = nearest.norm(dim=-1)
        # Only forward: a curved line may come near the needle twice.
        index = torch.arange(SEAM_POINTS - 1, device=self.device)
        distance = distance + 1.0 * (((index + t) / (SEAM_POINTS - 1) - self.progress[:, None]).abs() > 0.1)
        i = distance.argmin(1)
        row = torch.arange(self.n, device=self.device)
        spot, along = nearest[row, i], d[row, i]
        along = along / along.norm(dim=-1, keepdim=True).clamp(min=1e-9)
        # Which way the needle is off, seen along the sewing direction.
        self.off = spot[:, 1] * -along[:, 0] + spot[:, 0] * along[:, 1]
        self.turned = torch.atan2(along[:, 1], -along[:, 0])
        before, self.progress = self.progress, (i + t[row, i]) / (SEAM_POINTS - 1)
        self.gain = (self.progress - before).clamp(min=0) * (WIDTH - 0.02) / (FEED * self.env.step_dt) if not fresh else torch.zeros_like(before)
        end = self.progress > 0.985
        self.finished = self.finished | end
        if not fresh:
            self.steps += 1
            sewing = (~self.finished).float()
            self.total += self.off.abs() * sewing
            self.count += sewing
            self.largest = torch.maximum(self.largest, self.off.abs() * sewing)
        self.mean = self.total / self.count.clamp(min=1)
        self.succeeded = self.finished & (self.mean < 0.002) & (self.largest < 0.005)
        # The pedal is pressed only while the fingers guide the cloth. To take hold again one stops, with the needle down.
        # For the last bit, where no cloth is left for the hand, the machine runs by itself.
        running = ((self.tip[:, 2] < 0.004) | (self.progress > ALONE)) & ~self.finished & (self.steps > 0)
        self.speed = running.float() * FEED
        wp.to_torch(ClothVBD.latest.feed_velocity)[:, 0] = self.speed
        if bool(running[0]):
            tangent = (self.line[0, i[0]] - self.line[0, i[0] + 1])
            tangent = tangent / tangent.norm()
            place = self.line[0, i[0]] + (self.line[0, i[0] + 1] - self.line[0, i[0]]) * t[0, i[0]]
            self.stitches.append((place + torch.stack([-tangent[1], tangent[0]]) * -self.off[0]).clone())

    def memory(self):
        return self.line[0]

    def remember(self, values):
        super().remember(values)
        self.line[0] = values
        for value in (self.progress, self.total, self.count, self.largest, self.speed):
            value[:] = 0.0
        self.finished[:] = False
        self.stitches = []

    def measures(self, ids):
        return {"Metrics/deviation_mm": self.mean[ids].mean() * 1000, "Metrics/sewn": self.progress[ids].mean()}

    def ahead(self, distances):
        """Position on the table of the points of the line that come under the needle next."""
        q = self.progress[:, None] + torch.tensor(distances, device=self.device) / (WIDTH - 0.02)
        at = (q.clamp(0, 1) * (SEAM_POINTS - 1)).clamp(max=SEAM_POINTS - 1.001)
        i = at.long()
        t = (at - i)[..., None]
        pick = lambda k: self.points.gather(1, k[..., None].expand(-1, -1, 3))  # noqa: E731
        return pick(i) * (1 - t) + pick(i + 1) * t

    def observe(self):
        self.look()
        needle = torch.cat([self.needle, torch.tensor([THICKNESS], device=self.device)])
        line = self.ahead(self.LOOK) - needle
        corners = self.now[:, [0, 0, -1, -1], [0, -1, 0, -1]] - needle
        return torch.cat([line.flatten(1) * 30, corners.flatten(1) * 8, self.off[:, None] * 200, self.turned[:, None] * 5, self.progress[:, None], self.speed[:, None] * 50,
                          self.hand_view(needle)], dim=1)

    def scripted(self):
        """Without a policy: both fingertips press in front of the needle, follow the cloth and turn it about the needle, as a hand would."""
        self.look()
        self.hand.settle()
        if not hasattr(self, "hold"):
            self.hold = torch.zeros(self.n, 5, device=self.device)
            self.grip = torch.zeros(self.n, dtype=torch.bool, device=self.device)
        left = (1 - self.progress) * (WIDTH - 0.02) + 0.01  # cloth in front of the needle
        begin = torch.zeros_like(self.hold)
        begin[:, 0] = NEEDLE[0] - (left - 0.02).clamp(CLOSEST + 0.005, 0.11)
        begin[:, 1], begin[:, 2], begin[:, 4] = NEEDLE[1], 0.012, 0.04
        self.grip &= self.steps > 1
        limit = NEEDLE[0] - CLOSEST - 0.004
        release = self.grip & (self.tip[:, 0] > limit) & (left > 0.065)
        take = ~self.grip & ((self.tip - begin)[:, :4].abs().amax(1) < 0.012)
        self.grip = (self.grip & ~release) | take
        self.hold = torch.where(self.grip[:, None], self.hold, begin)
        self.hold[take] = begin[take]
        self.hold[:, 2] = torch.where(self.grip, torch.full_like(left, PRESS), self.hold[:, 2])
        # Turn the line towards the needle, looking a little ahead.
        point = self.ahead((0.015,))[:, 0, :2] - self.needle
        rate = (TURN * 1.0 * torch.atan2(point[:, 1], -point[:, 0])).clamp(-0.6, 0.6) * (self.speed > 0) * self.grip
        lever = self.tip[:, :2] - self.needle
        step = self.env.step_dt
        self.hold[:, 0] += (self.speed - rate * lever[:, 1]) * step * self.grip
        self.hold[:, 1] += rate * lever[:, 0] * step * self.grip
        self.hold[:, 3] += rate * step
        self.hold[:, 0] = self.hold[:, 0].clamp(max=NEEDLE[0] - CLOSEST)
        return self.steer(self.hold, 1.0)

    def drawing(self):
        self.look()
        lines = [(self.points[0], (40, 90, 220), 3)]
        if len(self.stitches) > 1:
            spots = torch.stack(self.stitches)[None]
            lines.append((self.sample(self.now[:1], spots)[0], (220, 40, 40), 3))
        return lines

    def center_of_goal(self):
        return torch.cat([self.needle, torch.tensor([THICKNESS], device=self.device)])


def board(env):
    if not hasattr(env, "cloth_board"):
        env.cloth_board = env.cfg.board(env)
    return env.cloth_board


# --- Terms of the environments --------------------------------------------------------------------------------------

def lay_cloth(env, env_ids):
    if hasattr(env, "action_manager"):
        board(env).reset(env_ids if isinstance(env_ids, torch.Tensor) else torch.arange(env.num_envs, device=env.device))


def view(env):
    return board(env).observe()


def near(value, scale):
    return 1.0 - torch.tanh(value / scale)


def align_coarse(env):
    return near(board(env).look().error, 0.05)


def align_fine(env):
    return near(board(env).look().error, 0.008)


class succeeded(ManagerTermBase):
    """Reward for the finished work; also reports how the last episodes went."""

    def __call__(self, env):
        return board(env).look().succeeded.float()

    def reset(self, env_ids=None):
        self._env.extras.setdefault("log", {}).update(getattr(board(self._env), "report", {}))


def hand_on_cloth(env):
    """A small hint for the beginning: the hand belongs on the cloth."""
    state = board(env).look()
    middle = state.points[..., :2].mean(1) if isinstance(state, AlignBoard) else torch.tensor([NEEDLE[0] - 0.075, NEEDLE[1]], device=env.device)
    return near((state.tip[:, :2] - middle).norm(dim=-1), 0.10) * near((state.tip[:, 2] - 0.002).clamp(min=0), 0.05)


def seam_on_line(env):
    """Counts only while the cloth moves on, so holding it back earns nothing."""
    state = board(env).look()
    return near(state.off.abs(), 0.003) * state.gain.clamp(max=1.2)


def too_close(env):
    """Fingers near the needle."""
    state = board(env).look()
    return ((state.tip[:, 0] - (NEEDLE[0] - CLOSEST)).clamp(min=0) * 100).clamp(max=1.0)


def bunched_up(env):
    """Average height of the cloth above the table [cm]: cloth pushed into waves would be sewn into folds."""
    return ((board(env).look().now[..., 2].mean((1, 2)) - 1.5 * THICKNESS) * 100).clamp(0.0, 3.0)


def cloth_lost(env):
    now = board(env).look().now
    return ~torch.isfinite(now).all(-1).all(-1).all(-1) | (now[..., 2].amax((1, 2)) > 0.15) | (now[..., 2].amin((1, 2)) < -0.05) | (now[..., :2].mean((1, 2)) - torch.tensor(NEEDLE, device=env.device)).norm(dim=-1).gt(0.35)


def seam_missed(env):
    return board(env).look().off.abs() > 0.025


def seam_finished(env):
    return board(env).look().finished


# --- Configuration --------------------------------------------------------------------------------------------------

@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObservationGroupCfg):
        everything = ObservationTermCfg(func=view)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


@configclass
class NoCommandsCfg:
    pass


@configclass
class EventsCfg:
    reset_arm = EventTermCfg(func=base_mdp.reset_joints_by_offset, mode="reset", params={
        "position_range": (-0.03, 0.03), "velocity_range": (0.0, 0.0), "asset_cfg": SceneEntityCfg("robot", joint_names="panda_joint.*")})
    reset_fingers = EventTermCfg(func=base_mdp.reset_joints_by_offset, mode="reset", params={
        "position_range": (-0.004, 0.0), "velocity_range": (0.0, 0.0), "asset_cfg": SceneEntityCfg("robot", joint_names="panda_finger_joint.*")})
    reset_cloth = EventTermCfg(func=lay_cloth, mode="reset")


@configclass
class AlignRewardsCfg:
    coarse = RewardTermCfg(func=align_coarse, weight=2.0)
    fine = RewardTermCfg(func=align_fine, weight=6.0)
    success = RewardTermCfg(func=succeeded, weight=6.0)
    hand = RewardTermCfg(func=hand_on_cloth, weight=1.0)
    action_rate = RewardTermCfg(func=base_mdp.action_rate_l2, weight=-0.01)


@configclass
class SewRewardsCfg:
    line = RewardTermCfg(func=seam_on_line, weight=8.0)
    success = RewardTermCfg(func=succeeded, weight=60.0)
    hand = RewardTermCfg(func=hand_on_cloth, weight=1.0)
    fingers = RewardTermCfg(func=too_close, weight=-2.0)
    waves = RewardTermCfg(func=bunched_up, weight=-2.0)
    action_rate = RewardTermCfg(func=base_mdp.action_rate_l2, weight=-0.01)


@configclass
class AlignTerminationsCfg:
    time_out = TerminationTermCfg(func=base_mdp.time_out, time_out=True)
    cloth_lost = TerminationTermCfg(func=cloth_lost)


@configclass
class SewTerminationsCfg(AlignTerminationsCfg):
    seam_missed = TerminationTermCfg(func=seam_missed)
    seam_finished = TerminationTermCfg(func=seam_finished, time_out=True)


@configclass
class SewingBaseCfg(CottonLiftEnvCfg):
    """Robot, table, flat cloth and physics of both tasks."""

    actions: ActionsCfg = ActionsCfg()
    observations: ObservationsCfg = ObservationsCfg()
    events: EventsCfg = EventsCfg()
    board: type = Board
    columns: int = COLUMNS_LIVE
    self_contact: bool = True
    solver_effort: tuple = (40, 6)  # conjugate-gradient iterations over the whole cloth, then sweeps
    substeps: int = 2  # with one, the cloth creeps along under a resting hand

    def __post_init__(self):
        from isaaclab_tasks.core.lift.config.franka_soft import franka_cloth_env_cfg, franka_soft_env_cfg

        own = {name: getattr(self, name) for name in ("actions", "observations", "events")}
        # The parents prepare terms of the lifting task; give them those and put ours back.
        self.actions, self.events = franka_soft_env_cfg.ActionsCfg(), franka_cloth_env_cfg.FrankaClothEventCfg()
        franka_cloth_env_cfg.FrankaClothEnvCfg.__post_init__(self)
        self.use_cotton(self.columns, *self.solver_effort, self.self_contact)
        for name, value in own.items():
            setattr(self, name, value)
        self.commands, self.curriculum = NoCommandsCfg(), None
        scene = self.scene
        scene.support_neg_y = scene.support_pos_y = scene.ee_frame = None
        scene.env_spacing = 1.5
        scene.deformable.init_state.pos = (0.45, 0.0, THICKNESS)
        scene.deformable.init_state.rot = (0.0, 0.0, 0.0, 1.0)
        scene.table.spawn.visual_material.diffuse_color = (0.62, 0.56, 0.48)
        scene.robot.init_state.joint_pos = dict(zip([f"panda_joint{k}" for k in range(1, 8)], READY_JOINTS), **{"panda_finger_joint.*": 0.04})
        self.sim.physics.num_substeps = self.substeps
        coupler = self.sim.physics.solver_cfg
        for entry in coupler.entries:
            if entry.name == "rigid":
                entry.bodies = [body for body in entry.bodies if "Support" not in body]
            else:
                entry.solver_cfg.slide = True
                entry.solver_cfg.friction = FRICTION
        for proxy in coupler.proxies:
            proxy.bodies = [body for body in proxy.bodies if "Support" not in body]


# Joint angles with the fingertips at READY, pointing down.
READY_JOINTS = (0.0, 0.3224, 0.0, -2.5443, 0.0, 2.8667, 0.785)


@configclass
class AlignEnvCfg(SewingBaseCfg):
    rewards: AlignRewardsCfg = AlignRewardsCfg()
    terminations: AlignTerminationsCfg = AlignTerminationsCfg()
    board: type = AlignBoard

    def __post_init__(self):
        super().__post_init__()
        self.episode_length_s = 8.0


def part(name, size, position, color):
    return AssetBaseCfg(prim_path="{ENV_REGEX_NS}/" + name, init_state=AssetBaseCfg.InitialStateCfg(pos=position),
                        spawn=sim_utils.CuboidCfg(size=size, visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=color)))


@configclass
class SewEnvCfg(SewingBaseCfg):
    rewards: SewRewardsCfg = SewRewardsCfg()
    terminations: SewTerminationsCfg = SewTerminationsCfg()
    board: type = SewBoard

    def __post_init__(self):
        super().__post_init__()
        self.episode_length_s = 15.0
        x, y = NEEDLE
        # The machine is only a picture; foot and feed dogs work in the solver.
        self.scene.machine_foot = part("MachineFoot", (0.024, 0.016, 0.003), (x + 0.004, y, 0.007), (0.75, 0.76, 0.78))
        self.scene.machine_bar = part("MachineBar", (0.006, 0.006, 0.11), (x + 0.010, y, 0.063), (0.75, 0.76, 0.78))
        self.scene.machine_needle = part("MachineNeedle", (0.0016, 0.0016, 0.11), (x, y, 0.063), (0.9, 0.9, 0.92))
        self.scene.machine_head = part("MachineHead", (0.10, 0.07, 0.10), (x + 0.045, y, 0.168), (0.93, 0.93, 0.90))
        self.scene.machine_arm = part("MachineArm", (0.09, 0.24, 0.07), (x + 0.05, y - 0.15, 0.183), (0.93, 0.93, 0.90))
        self.scene.machine_post = part("MachinePost", (0.09, 0.07, 0.218), (x + 0.05, y - 0.27, 0.109), (0.20, 0.45, 0.62))
        soft = next(entry for entry in self.sim.physics.solver_cfg.entries if entry.name == "soft").solver_cfg
        soft.feed_size, soft.feed_density = FOOT_SIZE, WEIGHT
        soft.feed_grip = FOOT_FORCE * FOOT_GRIP / (4 * FOOT_SIZE[0] * FOOT_SIZE[1])


@configclass
class AlignTrainEnvCfg(AlignEnvCfg):
    """The same fabric on a coarser mesh and without contact between folds, for many robots at once."""
    columns: int = COLUMNS_TRAIN
    self_contact: bool = False
    solver_effort: tuple = (8, 4)


@configclass
class SewTrainEnvCfg(SewEnvCfg):
    columns: int = COLUMNS_TRAIN
    self_contact: bool = False
    solver_effort: tuple = (8, 4)


@configclass
class AlignPPORunnerCfg(FrankaClothPPORunnerCfg):
    experiment_name = "align_cotton"


@configclass
class SewPPORunnerCfg(FrankaClothPPORunnerCfg):
    experiment_name = "sew_cotton"


for name, config, runner in (("Align", "Align", "Align"), ("Sew", "Sew", "Sew")):
    for suffix, kind in (("", ""), ("-Train", "Train")):
        gym.register(id=f"Isaac-{name}-Cotton-Franka{suffix}", entry_point="isaaclab.envs:ManagerBasedRLEnv", disable_env_checker=True, kwargs={
            "env_cfg_entry_point": f"{__name__}:{config}{kind}EnvCfg", "rsl_rl_cfg_entry_point": f"{__name__}:{runner}PPORunnerCfg", "default_agent": "rsl_rl"})
