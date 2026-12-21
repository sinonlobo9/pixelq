"""Runs the real ALE Amidar environment (ROMs ship with ale-py >= 0.9)."""

import json

import numpy as np
import pytest

pytest.importorskip("ale_py")

from pixelq.config import Config  # noqa: E402
from pixelq.envs import make_env  # noqa: E402
from pixelq.evaluate import random_baseline  # noqa: E402
from pixelq.train import train  # noqa: E402


def test_observation_and_reward_processing():
    env = make_env("ALE/Amidar-v5", seed=0, train=True)
    obs, _ = env.reset(seed=0)
    assert np.asarray(obs).shape == (4, 84, 84) and np.asarray(obs).dtype == np.uint8
    assert np.array_equal(np.asarray(obs)[0], np.asarray(obs)[-1])  # reset padding repeats the first frame
    rewards = set()
    for _ in range(300):
        obs, r, term, trunc, _ = env.step(env.action_space.sample())
        rewards.add(r)
        if term or trunc:
            env.reset()
    assert rewards <= {-1.0, 0.0, 1.0}  # clipped during training
    env.close()


def test_eval_env_reports_raw_scores():
    scores = random_baseline(Config(max_episode_steps=300), episodes=2)
    assert len(scores) == 2 and all(s >= 0 for s in scores)


def test_smoke_training_run(tmp_path):
    cfg = Config(
        run_name="t",
        output_dir=str(tmp_path),
        total_steps=600,
        buffer_size=1024,
        learning_starts=200,
        batch_size=8,
        target_update=200,
        eps_decay_steps=500,
        eval_every=600,
        eval_episodes=1,
        max_episode_steps=200,
    )
    out = train(cfg, log_every=200)
    assert (tmp_path / "t" / "best.pt").exists() and (tmp_path / "t" / "final.pt").exists()
    logs = [json.loads(line) for line in (tmp_path / "t" / "train_log.jsonl").read_text().splitlines()]
    assert logs[-1]["step"] == 600 and logs[-1]["loss"] is not None
    assert len(out["evals"]) == 1


def test_resume_continues_from_checkpoint(tmp_path):
    common = dict(
        run_name="r",
        output_dir=str(tmp_path),
        buffer_size=1024,
        learning_starts=100,
        batch_size=8,
        target_update=100,
        eps_decay_steps=300,
        eval_every=10_000,
        eval_episodes=1,
        max_episode_steps=150,
        checkpoint_every=200,
    )
    train(Config(total_steps=200, **common), log_every=100)
    assert (tmp_path / "r" / "checkpoint.pt").exists()
    out = train(Config(total_steps=400, **common), log_every=100, resume=True)
    steps = [json.loads(line)["step"] for line in (tmp_path / "r" / "train_log.jsonl").read_text().splitlines()]
    assert steps == [100, 200, 300, 400]  # appended, not restarted
    assert [e["step"] for e in out["evals"]] == [200, 400]  # history carried over from the checkpoint
    import importlib.util

    if importlib.util.find_spec("tensorboard") is not None:
        assert (tmp_path / "r" / "tb").exists()
