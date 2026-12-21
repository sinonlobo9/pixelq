"""Training loop.

python -m pixelq.train --config configs/rainbow_lite.yaml
python -m pixelq.train --config configs/smoke.yaml        # 2 minutes on CPU
"""

from __future__ import annotations

import argparse
import json
import random
import time

import numpy as np
import torch

from .agent import DQNAgent
from .config import Config
from .envs import make_env
from .evaluate import evaluate
from .replay import ReplayBuffer


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _writer(cfg: Config):
    if not cfg.tensorboard:
        return None
    try:
        from torch.utils.tensorboard import SummaryWriter
    except ImportError:
        return None
    return SummaryWriter(str(cfg.run_dir / "tb"))


def save_checkpoint(path, agent: DQNAgent, step: int, evals: list, best: float) -> None:
    torch.save(
        {
            "q": agent.q.state_dict(),
            "target": agent.target.state_dict(),
            "opt": agent.opt.state_dict(),
            "step": step,
            "evals": evals,
            "best": best,
            "rng": {"numpy": agent.rng.bit_generator.state, "torch": torch.get_rng_state()},
        },
        path,
    )


def load_checkpoint(path, agent: DQNAgent) -> tuple[int, list, float]:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    agent.q.load_state_dict(ck["q"])
    agent.target.load_state_dict(ck["target"])
    agent.opt.load_state_dict(ck["opt"])
    agent.rng.bit_generator.state = ck["rng"]["numpy"]
    torch.set_rng_state(ck["rng"]["torch"].cpu())
    return ck["step"], ck["evals"], ck["best"]


def train(cfg: Config, env_factory=make_env, log_every: int = 10_000, resume: bool = False) -> dict:
    """Train; with ``resume=True`` continue from ``run_dir/checkpoint.pt``.

    The replay buffer (GBs) is not checkpointed: after resuming, learning pauses until it
    has been refilled with ``learning_starts`` fresh transitions from the current policy.
    """
    set_seed(cfg.seed)
    run_dir = cfg.run_dir
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2))

    env = env_factory(
        cfg.env_id,
        cfg.seed,
        train=True,
        terminal_on_life_loss=cfg.terminal_on_life_loss,
        max_episode_steps=cfg.max_episode_steps,
    )
    agent = DQNAgent(env.action_space.n, cfg)
    buf = ReplayBuffer(
        cfg.buffer_size, cfg.n_step, cfg.gamma, prioritized=cfg.prioritized, alpha=cfg.per_alpha, seed=cfg.seed
    )

    evals: list[dict] = []
    best = -float("inf")
    first_step = 1
    ckpt = run_dir / "checkpoint.pt"
    if resume and ckpt.exists():
        last, evals, best = load_checkpoint(ckpt, agent)
        first_step = last + 1
    log = (run_dir / "train_log.jsonl").open("a" if first_step > 1 else "w")
    tb = _writer(cfg)
    obs, _ = env.reset(seed=cfg.seed + first_step)
    start, ep_ret, losses, t0 = True, 0.0, [], time.time()

    for step in range(first_step, cfg.total_steps + 1):
        eps = cfg.epsilon(step)
        a = agent.act(obs, eps)
        next_obs, r, term, trunc, _ = env.step(a)
        buf.add(np.asarray(obs), a, r, term or trunc, start)
        start, obs, ep_ret = False, next_obs, ep_ret + r
        if term or trunc:
            if tb:
                tb.add_scalar("train/episode_return_clipped", ep_ret, step)
            obs, _ = env.reset()
            start, ep_ret = True, 0.0

        if len(buf) >= cfg.learning_starts and step % cfg.train_freq == 0:
            beta = cfg.per_beta_start + (1 - cfg.per_beta_start) * min(1.0, step / cfg.total_steps)
            batch = buf.sample(cfg.batch_size, beta)
            loss, td = agent.learn(batch)
            buf.update_priorities(batch["indices"], td)
            losses.append(loss)
        if step % cfg.target_update == 0:
            agent.sync_target()

        if step % log_every == 0:
            log.write(
                json.dumps(
                    {
                        "step": step,
                        "epsilon": round(eps, 4),
                        "loss": float(np.mean(losses)) if losses else None,
                        "steps_per_sec": round(step / (time.time() - t0), 1),
                    }
                )
                + "\n"
            )
            log.flush()
            losses = []

        if step % cfg.eval_every == 0 or step == cfg.total_steps:
            scores = evaluate(agent, cfg, cfg.eval_episodes, env_factory=env_factory, seed=10_000 + step)
            evals.append({"step": step, "mean": float(np.mean(scores)), "std": float(np.std(scores)), "scores": scores})
            if evals[-1]["mean"] > best:
                best = evals[-1]["mean"]
                agent.save(run_dir / "best.pt")
            (run_dir / "eval.json").write_text(json.dumps(evals, indent=2))
            if tb:
                tb.add_scalar("eval/mean_score", evals[-1]["mean"], step)
        if step % cfg.checkpoint_every == 0:
            save_checkpoint(ckpt, agent, step, evals, best)

    agent.save(run_dir / "final.pt")
    save_checkpoint(ckpt, agent, cfg.total_steps, evals, best)
    env.close()
    log.close()
    if tb:
        tb.close()
    return {"evals": evals, "best_mean_score": best}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="pixelq.train")
    ap.add_argument("--config", default="configs/rainbow_lite.yaml")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--resume", action="store_true", help="continue from run_dir/checkpoint.pt")
    args = ap.parse_args(argv)
    cfg = Config.from_yaml(args.config)
    if args.seed is not None:
        cfg.seed, cfg.run_name = args.seed, f"{cfg.run_name}_s{args.seed}"
    out = train(cfg, resume=args.resume)
    print(json.dumps({"best_mean_score": out["best_mean_score"], "run_dir": str(cfg.run_dir)}))


if __name__ == "__main__":
    main()
