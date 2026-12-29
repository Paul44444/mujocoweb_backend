"""Franka puts a gear with a centre hole onto an upright rod (task key ``gear_rod``).

The counterpart of ``peg_insert``: here the held part has the hole. It uses
NVIDIA's Isaac Lab *Factory* environment (contact-rich physics, Franka with
task-space impedance control) and its medium gear, but a stand of our own with
one single rod (``build_gear_rod_asset.py``) instead of the three-peg gear base
with neighbouring gears. Upstream files are not modified.

Geometry: gear 42 mm wide with a 10 mm bore, rod 9.5 mm thick and 30 mm tall.
Start: the gear is already in the gripper, 14-34 mm above the rod and up to
2 cm to the side; the stand moves by up to 5 cm per episode, and the gear sits
up to 3 mm off-centre in the gripper.

Learning: PPO with an LSTM actor-critic. The actor gets 19 values: fingertip
position relative to a *noisy* rod estimate (1 mm), fingertip orientation,
end-effector velocities and its previous action. It is not told how the gear
sits in the gripper, so it has to find the rod by contact. The critic sees the
exact poses, during training only. Actions (6): small Cartesian moves.
"""

from __future__ import annotations

from pathlib import Path

import gymnasium as gym
import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation
from isaaclab.sim.spawners.from_files import GroundPlaneCfg, spawn_ground_plane
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR
from isaaclab_rl.rsl_rl import (
    RslRlOnPolicyRunnerCfg,
    RslRlPpoActorCriticRecurrentCfg,
    RslRlPpoAlgorithmCfg,
)
from isaaclab_tasks.direct.factory.factory_env import FactoryEnv
from isaaclab_tasks.direct.factory.factory_env_cfg import FactoryTaskGearMeshCfg
from isaaclab_tasks.direct.factory.factory_tasks_cfg import GearBase, GearMesh

TRAIN_TASK_ID = "Isaac-Franka-Gear-Rod-v0"
PLAY_TASK_ID = "Isaac-Franka-Gear-Rod-Play-v0"
STAND_USD = str(Path(__file__).resolve().parent / "assets/gear_rod_stand.usda")


@configclass
class RodStand(GearBase):
    usd_path = STAND_USD
    height = 0.03  # rod above the plate
    base_height = 0.005  # plate


@configclass
class GearRod(GearMesh):
    """Keeps the name ``gear_mesh``: Factory derives the gear's hole offset from it."""

    fixed_asset_cfg = RodStand()
    duration_s = 10.0
    add_flanking_gears = False
    # The stand stays on the table instead of floating at random heights.
    fixed_asset_init_pos_noise: list = [0.05, 0.05, 0.0]

    def __post_init__(self):
        self.fixed_asset.spawn.usd_path = STAND_USD
        self.fixed_asset.init_state.pos = (0.6, 0.0, 0.001)


class FrankaGearRodEnv(FactoryEnv):
    """Factory gear task with one rod and success statistics in ``extras['log']``."""

    def _setup_scene(self):
        # Same as FactoryEnv, without the two neighbouring gears.
        spawn_ground_plane(prim_path="/World/ground", cfg=GroundPlaneCfg(), translation=(0.0, 0.0, -1.05))
        table = sim_utils.UsdFileCfg(usd_path=f"{ISAAC_NUCLEUS_DIR}/Props/Mounts/SeattleLabTable/table_instanceable.usd")
        table.func(
            "/World/envs/env_.*/Table", table, translation=(0.55, 0.0, 0.0), orientation=(0.70711, 0.0, 0.0, 0.70711)
        )
        self._robot = Articulation(self.cfg.robot)
        self._fixed_asset = Articulation(self.cfg_task.fixed_asset)
        self._held_asset = Articulation(self.cfg_task.held_asset)
        self.scene.clone_environments(copy_from_source=False)
        if self.device == "cpu":
            self.scene.filter_collisions()
        self.scene.articulations["robot"] = self._robot
        self.scene.articulations["fixed_asset"] = self._fixed_asset
        self.scene.articulations["held_asset"] = self._held_asset
        light = sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75))
        light.func("/World/Light", light)

    def _get_dones(self):
        terminated, time_out = super()._get_dones()
        if self.cfg.replay_after_s > 0.0:
            # The live view has no time limit; start the next attempt by itself.
            time_out = time_out | (self.episode_length_buf >= round(self.cfg.replay_after_s / self.step_dt))
            terminated = time_out
        return terminated, time_out

    def _get_rewards(self):
        reward = super()._get_rewards()
        # All environments reset together, so this is the last step of every episode.
        if torch.any(self.reset_buf):
            seated = self._get_curr_successes(self.cfg_task.success_threshold)
            engaged = self._get_curr_successes(self.cfg_task.engage_threshold)
            self.extras["log"] = {
                "Episode_Success/gear_on_rod": seated.float().mean(),
                "Episode_Success/gear_on_rod_any_time": self.ep_succeeded.float().mean(),
                "Episode_Success/rod_in_hole": engaged.float().mean(),
            }
        else:
            self.extras.pop("log", None)
        return reward


@configclass
class FrankaGearRodEnvCfg(FactoryTaskGearMeshCfg):
    task = GearRod()
    episode_length_s = 10.0
    replay_after_s: float = 0.0  # live view only, see _get_dones


@configclass
class FrankaGearRodEnvCfg_PLAY(FrankaGearRodEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 1
        self.scene.env_spacing = 2.5
        self.replay_after_s = 12.0


@configclass
class GearRodPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    """PPO + LSTM with a privileged critic (NVIDIA's Factory recipe in RSL-RL)."""

    num_steps_per_env = 128
    max_iterations = 200
    save_interval = 25
    experiment_name = "franka_gear_rod"
    obs_groups = {"policy": ["policy"], "critic": ["critic"]}
    clip_actions = 1.0
    policy = RslRlPpoActorCriticRecurrentCfg(
        init_noise_std=1.0,
        noise_std_type="log",
        actor_obs_normalization=True,
        critic_obs_normalization=True,
        actor_hidden_dims=[512, 128, 64],
        critic_hidden_dims=[512, 128, 64],
        activation="elu",
        rnn_type="lstm",
        rnn_hidden_dim=256,
        rnn_num_layers=2,
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.0,
        num_learning_epochs=4,
        num_mini_batches=4,
        learning_rate=1.0e-4,
        schedule="adaptive",
        gamma=0.995,
        lam=0.95,
        desired_kl=0.008,
        max_grad_norm=1.0,
    )


for _task_id, _cfg in ((TRAIN_TASK_ID, FrankaGearRodEnvCfg), (PLAY_TASK_ID, FrankaGearRodEnvCfg_PLAY)):
    if _task_id not in gym.registry:
        gym.register(
            id=_task_id,
            entry_point=f"{__name__}:FrankaGearRodEnv",
            disable_env_checker=True,
            kwargs={"env_cfg_entry_point": _cfg, "rsl_rl_cfg_entry_point": GearRodPPORunnerCfg},
        )
