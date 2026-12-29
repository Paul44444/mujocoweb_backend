"""Gear onto rod, quick version: learns within a few minutes on the home GPU.

Same robot, gear and rod as ``gear_rod`` but an easier exercise with faster
physics, meant for checking the task and trying the training:

* the gear starts 3-9 mm above the rod and up to 6 mm beside it;
* it sits exactly centred in the gripper and the rod position is known exactly,
  so nothing has to be felt out by contact;
* the arm reacts faster and starts at rest; episodes last 3 seconds;
* fewer solver iterations, a small network without memory (PPO + MLP).

``gear_rod`` remains the full task.
"""

from __future__ import annotations

import gymnasium as gym

from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlPpoActorCriticCfg, RslRlPpoAlgorithmCfg
from isaaclab_tasks.direct.factory.factory_env_cfg import CtrlCfg, ObsRandCfg

from isaac_gear_rod_task import FrankaGearRodEnv, FrankaGearRodEnvCfg, GearRod

TRAIN_TASK_ID = "Isaac-Franka-Gear-Rod-Quick-v0"
PLAY_TASK_ID = "Isaac-Franka-Gear-Rod-Quick-Play-v0"


@configclass
class QuickGearRod(GearRod):
    duration_s = 3.0
    hand_init_pos: list = [0.0, 0.0, 0.0175]  # fingertips; the gear's underside is 11.5 mm lower
    hand_init_pos_noise: list = [0.006, 0.006, 0.003]
    hand_init_orn_noise: list = [0.0, 0.0, 0.3]
    held_asset_pos_noise: list = [0.0, 0.0, 0.0]


@configclass
class ExactObservation(ObsRandCfg):
    fixed_asset_pos = [0.0, 0.0, 0.0]


@configclass
class QuickControl(CtrlCfg):
    ema_factor = 0.5
    # Resting posture = start posture, so the arm does not swing at the start.
    default_dof_pos_tensor = [1.5178e-03, -1.9651e-01, -1.4364e-03, -1.9761, -2.7717e-04, 1.7796, 7.8556e-01]


@configclass
class QuickGearRodEnvCfg(FrankaGearRodEnvCfg):
    task = QuickGearRod()
    obs_rand = ExactObservation()
    ctrl = QuickControl()
    episode_length_s = 3.0
    solver_iterations: int = 32

    def __post_init__(self):
        super().__post_init__()
        self.use_solver_iterations(self.solver_iterations)
        # Factory reserves GPU memory for far more contacts than these scenes have.
        self.sim.physx.gpu_max_rigid_contact_count = 2**22
        self.sim.physx.gpu_max_rigid_patch_count = 2**20
        self.sim.physx.gpu_collision_stack_size = 2**27

    def use_solver_iterations(self, count: int):
        self.sim.physx.max_position_iteration_count = count
        self.robot.spawn.rigid_props.solver_position_iteration_count = count
        self.robot.spawn.articulation_props.solver_position_iteration_count = count
        for asset in (self.task.fixed_asset, self.task.held_asset):
            asset.spawn.rigid_props.solver_position_iteration_count = count


@configclass
class QuickGearRodEnvCfg_PLAY(QuickGearRodEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 1
        self.scene.env_spacing = 2.5
        self.replay_after_s = 4.0


@configclass
class QuickGearRodPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 44  # one whole episode
    max_iterations = 40
    save_interval = 5
    experiment_name = "franka_gear_rod_quick"
    obs_groups = {"policy": ["policy"], "critic": ["critic"]}
    clip_actions = 1.0
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=0.7,
        noise_std_type="log",
        actor_obs_normalization=True,
        critic_obs_normalization=True,
        actor_hidden_dims=[128, 128, 64],
        critic_hidden_dims=[128, 128, 64],
        activation="elu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.0,
        num_learning_epochs=8,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.98,
        lam=0.95,
        desired_kl=0.015,
        max_grad_norm=1.0,
    )


for _task_id, _cfg in ((TRAIN_TASK_ID, QuickGearRodEnvCfg), (PLAY_TASK_ID, QuickGearRodEnvCfg_PLAY)):
    if _task_id not in gym.registry:
        gym.register(
            id=_task_id,
            entry_point="isaac_gear_rod_task:FrankaGearRodEnv",
            disable_env_checker=True,
            kwargs={"env_cfg_entry_point": _cfg, "rsl_rl_cfg_entry_point": QuickGearRodPPORunnerCfg},
        )
