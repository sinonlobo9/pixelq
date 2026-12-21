import numpy as np
import pytest
import torch

from pixelq.agent import DQNAgent
from pixelq.config import Config
from pixelq.networks import QNetwork


@pytest.mark.parametrize("dueling", [True, False])
def test_network_shapes(dueling):
    net = QNetwork(10, dueling=dueling)
    out = net(torch.zeros(2, 4, 84, 84, dtype=torch.uint8))
    assert out.shape == (2, 10)


def test_dueling_advantages_are_mean_centred():
    net = QNetwork(5, dueling=True)
    x = torch.randint(0, 255, (3, 4, 84, 84), dtype=torch.uint8)
    h = net.torso(x.float() / 255)
    q = net(x)
    assert torch.allclose(q.mean(1, keepdim=True), net.value(h), atol=1e-5)


def test_learning_reduces_td_error_on_fixed_batch():
    torch.manual_seed(0)
    agent = DQNAgent(4, Config(lr=1e-3), device="cpu")
    rng = np.random.default_rng(0)
    batch = {
        "obs": rng.integers(0, 255, (16, 4, 84, 84), dtype=np.uint8),
        "actions": rng.integers(0, 4, 16),
        "returns": rng.normal(size=16).astype(np.float32),
        "discounts": np.zeros(16, np.float32),  # terminal: target is just the return
        "next_obs": rng.integers(0, 255, (16, 4, 84, 84), dtype=np.uint8),
        "weights": np.ones(16, np.float32),
        "indices": np.arange(16),
    }
    first, _ = agent.learn(batch)
    for _ in range(100):
        last, td = agent.learn(batch)
    assert last < 0.1 * first and np.abs(td).mean() < 0.2


def test_epsilon_schedule():
    cfg = Config(eps_start=1.0, eps_end=0.1, eps_decay_steps=100)
    assert cfg.epsilon(0) == 1.0 and cfg.epsilon(50) == pytest.approx(0.55)
    assert cfg.epsilon(10_000) == pytest.approx(0.1)


def test_save_load_roundtrip(tmp_path):
    agent = DQNAgent(6, Config(), device="cpu")
    agent.save(tmp_path / "a.pt")
    loaded = DQNAgent.load(tmp_path / "a.pt", device="cpu")
    x = np.zeros((4, 84, 84), np.uint8)
    assert loaded.act(x, 0.0) == agent.act(x, 0.0)
