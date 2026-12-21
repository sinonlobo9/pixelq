from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import yaml


@dataclass
class Config:
    run_name: str = "rainbow_lite"
    env_id: str = "ALE/Amidar-v5"
    seed: int = 0

    total_steps: int = 2_000_000  # agent steps (= 8M emulator frames with frame skip 4)
    buffer_size: int = 500_000  # frames are stored once, so this needs ~3.5 GB RAM
    batch_size: int = 32
    learning_starts: int = 50_000
    train_freq: int = 4
    target_update: int = 8_000  # hard update period, in agent steps
    lr: float = 6.25e-5
    adam_eps: float = 1.5e-4
    gamma: float = 0.99
    n_step: int = 3
    grad_clip: float = 10.0

    double: bool = True
    dueling: bool = True
    prioritized: bool = True
    per_alpha: float = 0.5
    per_beta_start: float = 0.4

    eps_start: float = 1.0
    eps_end: float = 0.01
    eps_decay_steps: int = 250_000

    terminal_on_life_loss: bool = True  # training only; evaluation always plays full games
    eval_every: int = 100_000
    eval_episodes: int = 10
    eval_epsilon: float = 0.05
    max_episode_steps: int = 27_000  # 108k frames, the standard ALE cap
    checkpoint_every: int = 100_000  # full training state, for resuming after a Colab disconnect
    tensorboard: bool = True
    output_dir: str = "runs"

    @classmethod
    def from_yaml(cls, path: str | Path) -> Config:
        raw = yaml.safe_load(Path(path).read_text()) or {}
        unknown = set(raw) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"unknown config keys: {sorted(unknown)}")
        return cls(**raw)

    def epsilon(self, step: int) -> float:
        frac = min(1.0, step / self.eps_decay_steps)
        return self.eps_start + frac * (self.eps_end - self.eps_start)

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def run_dir(self) -> Path:
        return Path(self.output_dir) / self.run_name
