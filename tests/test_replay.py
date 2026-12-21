"""The frame-efficient buffer must return exactly what a naive buffer storing full stacks would."""

import numpy as np
import pytest

from pixelq.replay import ReplayBuffer, SumTree


def rollout(n_steps, ep_len, seed=0):
    """Generate (obs_stack, action, reward, done, start, next_stack) with reset padding like Gymnasium."""
    rng = np.random.default_rng(seed)
    out, t = [], 0
    frames = None
    for step in range(n_steps):
        if frames is None:
            f0 = rng.integers(0, 255, (84, 84), dtype=np.uint8)
            frames, start, t = [f0] * 4, True, 0
        obs = np.stack(frames)
        new = rng.integers(0, 255, (84, 84), dtype=np.uint8)
        t += 1
        done = t == ep_len
        nxt = np.stack(frames[1:] + [new])
        out.append((obs, step % 5, float(rng.normal()), done, start, nxt))
        start = False
        frames = None if done else frames[1:] + [new]
    return out


@pytest.mark.parametrize("capacity,n_steps", [(64, 50), (64, 200)])  # not full / wrapped many times
def test_stacks_match_naive_storage(capacity, n_steps):
    data = rollout(n_steps, ep_len=7)
    buf = ReplayBuffer(capacity, n_step=1, gamma=0.9)
    for obs, a, r, d, s, _ in data:
        buf.add(obs, a, r, d, s)
    for i in range(capacity):
        t = buf.n_step_target(i)
        if t is None:
            continue
        step = n_steps - buf.size + buf._age(i)  # which rollout step lives in slot i
        obs, a, r, d, _, nxt = data[step]
        assert np.array_equal(buf.stack_at(i), obs)
        assert buf.actions[i] == a and t[0] == pytest.approx(r)
        if not d:
            assert np.array_equal(buf.stack_at(t[2]), nxt) and t[1] == pytest.approx(0.9)
        else:
            assert t[1] == 0.0


def test_n_step_return_stops_at_episode_end():
    buf = ReplayBuffer(32, n_step=3, gamma=0.5)
    obs = np.zeros((4, 84, 84), np.uint8)
    for k, (r, d) in enumerate([(1, False), (2, False), (4, True), (8, False), (16, False), (32, False), (0, False)]):
        buf.add(obs, 0, r, d, k in (0, 3))
    assert buf.n_step_target(0) == (1 + 0.5 * 2 + 0.25 * 4, 0.0, 2)  # terminal inside the window
    ret, disc, nxt = buf.n_step_target(3)
    assert ret == pytest.approx(8 + 0.5 * 16 + 0.25 * 32) and disc == pytest.approx(0.125) and nxt == 6
    assert buf.n_step_target(5) is None  # next state not written yet


def test_sum_tree_sampling_is_proportional():
    tree = SumTree(8)
    for i, p in enumerate([1, 0, 3, 0, 0, 0, 0, 4]):
        tree.update(i, p)
    assert tree.total == 8
    rng = np.random.default_rng(0)
    counts = np.bincount([tree.find(rng.random() * tree.total) for _ in range(8000)], minlength=8)
    assert counts[1] == counts[3] == 0
    assert np.allclose(counts[[0, 2, 7]] / 8000, [1 / 8, 3 / 8, 4 / 8], atol=0.02)


def test_prioritized_sampling_and_weights():
    data = rollout(300, ep_len=20)
    buf = ReplayBuffer(256, n_step=3, prioritized=True, seed=0)
    for obs, a, r, d, s, _ in data:
        buf.add(obs, a, r, d, s)
    batch = buf.sample(32, beta=0.4)
    assert batch["obs"].shape == (32, 4, 84, 84) and batch["obs"].dtype == np.uint8
    assert batch["weights"].max() == pytest.approx(1.0)
    buf.update_priorities(batch["indices"], np.full(32, 1000.0))
    again = buf.sample(256, beta=1.0)
    assert np.isin(again["indices"], batch["indices"]).mean() > 0.5  # high-error transitions dominate


def test_memory_is_one_frame_per_step():
    buf = ReplayBuffer(1000)
    assert buf.frames.nbytes == 1000 * 84 * 84
