"""Quick-learning cart-pole for trying the training panel.

Isaac Lab's unmodified cart-pole, registered under its own ids so the web
training saves a checkpoint every 5 iterations (many points on the curve).
PPO balances the pole after about 30 iterations, i.e. well under a minute
on the home RTX 3060 including the trainer start.
"""
import gymnasium as gym
from isaaclab.utils import configclass

from isaaclab_tasks.manager_based.classic.cartpole.cartpole_env_cfg import CartpoleEnvCfg
from isaaclab_tasks.manager_based.classic.cartpole.agents.rsl_rl_ppo_cfg import CartpolePPORunnerCfg


@configclass
class QuickCartpoleEnvCfg_PLAY(CartpoleEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 1
        self.scene.env_spacing = 4.0


@configclass
class QuickCartpolePPORunnerCfg(CartpolePPORunnerCfg):
    experiment_name = "cartpole_quick"
    max_iterations = 60
    save_interval = 5


for task_id, config in (
    ("Isaac-Quick-Cartpole-v0", "isaaclab_tasks.manager_based.classic.cartpole.cartpole_env_cfg:CartpoleEnvCfg"),
    ("Isaac-Quick-Cartpole-Play-v0", f"{__name__}:QuickCartpoleEnvCfg_PLAY"),
):
    if task_id not in gym.registry:
        gym.register(
            id=task_id,
            entry_point="isaaclab.envs:ManagerBasedRLEnv",
            disable_env_checker=True,
            kwargs={
                "env_cfg_entry_point": config,
                "rsl_rl_cfg_entry_point": f"{__name__}:QuickCartpolePPORunnerCfg",
            },
        )
