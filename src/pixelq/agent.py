"""Rainbow-lite DQN agent: Double DQN targets, dueling head, PER weights, n-step returns."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from .config import Config
from .networks import QNetwork


class DQNAgent:
    def __init__(self, n_actions: int, cfg: Config, device: str | None = None) -> None:
        self.cfg = cfg
        self.n_actions = n_actions
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.q = QNetwork(n_actions, cfg.dueling).to(self.device)
        self.target = QNetwork(n_actions, cfg.dueling).to(self.device)
        self.target.load_state_dict(self.q.state_dict())
        self.target.eval()
        self.opt = torch.optim.Adam(self.q.parameters(), lr=cfg.lr, eps=cfg.adam_eps)
        self.rng = np.random.default_rng(cfg.seed)

    @torch.no_grad()
    def act(self, obs: np.ndarray, epsilon: float) -> int:
        if self.rng.random() < epsilon:
            return int(self.rng.integers(self.n_actions))
        x = torch.as_tensor(np.asarray(obs), device=self.device).unsqueeze(0)
        return int(self.q(x).argmax(1).item())

    def learn(self, batch: dict[str, np.ndarray]) -> tuple[float, np.ndarray]:
        t = {k: torch.as_tensor(v, device=self.device) for k, v in batch.items() if k != "indices"}
        with torch.no_grad():
            if self.cfg.double:
                a_star = self.q(t["next_obs"]).argmax(1, keepdim=True)
                q_next = self.target(t["next_obs"]).gather(1, a_star).squeeze(1)
            else:
                q_next = self.target(t["next_obs"]).max(1).values
            y = t["returns"] + t["discounts"] * q_next
        q_sa = self.q(t["obs"]).gather(1, t["actions"].unsqueeze(1)).squeeze(1)
        td = y - q_sa
        loss = (t["weights"] * nn.functional.smooth_l1_loss(q_sa, y, reduction="none")).mean()
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.q.parameters(), self.cfg.grad_clip)
        self.opt.step()
        return float(loss.item()), td.detach().cpu().numpy()

    def sync_target(self) -> None:
        self.target.load_state_dict(self.q.state_dict())

    def save(self, path) -> None:
        torch.save({"q": self.q.state_dict(), "config": self.cfg.to_dict(), "n_actions": self.n_actions}, path)

    @classmethod
    def load(cls, path, device: str | None = None) -> DQNAgent:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        agent = cls(ckpt["n_actions"], Config(**ckpt["config"]), device)
        agent.q.load_state_dict(ckpt["q"])
        agent.sync_target()
        return agent
