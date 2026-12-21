"""Standard Atari preprocessing (Machado et al., 2018 evaluation protocol).

Training env: 84x84 grayscale, frame skip 4 with max-pooling, up to 30 no-op starts,
sticky actions (ALE v5 default, p=0.25), reward clipping to [-1, 1], optional
terminal-on-life-loss. Evaluation env: identical except rewards are NOT clipped and
an episode is a full game, so reported scores are real game scores.
"""

from __future__ import annotations

import gymnasium as gym
import numpy as np


def _register() -> None:
    import ale_py

    gym.register_envs(ale_py)


class ClipReward(gym.RewardWrapper):
    def reward(self, reward: float) -> float:
        return float(np.sign(reward))


def make_env(env_id: str, seed: int, train: bool, terminal_on_life_loss: bool = True, max_episode_steps: int = 27_000):
    _register()
    env = gym.make(env_id, frameskip=1, max_num_frames_per_episode=max_episode_steps * 4)
    env = gym.wrappers.AtariPreprocessing(
        env,
        noop_max=30,
        frame_skip=4,
        screen_size=84,
        grayscale_obs=True,
        terminal_on_life_loss=train and terminal_on_life_loss,
    )
    if train:
        env = ClipReward(env)
    env = gym.wrappers.FrameStackObservation(env, stack_size=4)
    env.reset(seed=seed)
    env.action_space.seed(seed)
    return env
