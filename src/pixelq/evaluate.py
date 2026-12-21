"""Evaluation with real (unclipped) game scores, full games, epsilon = 0.05.

python -m pixelq.evaluate runs/rainbow_lite/best.pt --episodes 30 --video demo.mp4
"""

from __future__ import annotations

import argparse
import json

import numpy as np

from .config import Config
from .envs import make_env


def evaluate(
    agent, cfg: Config, episodes: int, env_factory=make_env, seed: int = 0, video: str | None = None
) -> list[float]:
    env = env_factory(cfg.env_id, seed, train=False, max_episode_steps=cfg.max_episode_steps)
    scores, frames = [], []
    for ep in range(episodes):
        obs, _ = env.reset(seed=seed + ep)
        done, total = False, 0.0
        while not done:
            obs, r, term, trunc, _ = env.step(agent.act(obs, cfg.eval_epsilon))
            total += r
            done = term or trunc
            if video and ep == 0 and len(frames) < 4000:
                frames.append(np.asarray(obs)[-1])
        scores.append(float(total))
    env.close()
    if video and frames:
        import imageio

        imageio.mimsave(video, frames, fps=15)
    return scores


def random_baseline(cfg: Config, episodes: int, env_factory=make_env, seed: int = 0) -> list[float]:
    class _Random:
        def __init__(self, n):
            self.rng, self.n = np.random.default_rng(seed), n

        def act(self, obs, eps):
            return int(self.rng.integers(self.n))

    env = env_factory(cfg.env_id, seed, train=False, max_episode_steps=cfg.max_episode_steps)
    n = env.action_space.n
    env.close()
    return evaluate(_Random(n), cfg, episodes, env_factory, seed)


def main(argv: list[str] | None = None) -> None:
    from .agent import DQNAgent

    ap = argparse.ArgumentParser(prog="pixelq.evaluate")
    ap.add_argument("checkpoint", nargs="?")
    ap.add_argument("--episodes", type=int, default=30)
    ap.add_argument("--random", action="store_true", help="evaluate a uniformly random policy instead")
    ap.add_argument("--video")
    args = ap.parse_args(argv)
    if args.random:
        scores = random_baseline(Config(), args.episodes)
    else:
        agent = DQNAgent.load(args.checkpoint)
        scores = evaluate(agent, agent.cfg, args.episodes, video=args.video)
    print(
        json.dumps(
            {
                "episodes": len(scores),
                "mean": float(np.mean(scores)),
                "std": float(np.std(scores)),
                "min": min(scores),
                "max": max(scores),
            }
        )
    )


if __name__ == "__main__":
    main()
