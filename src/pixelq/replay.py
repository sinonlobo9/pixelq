"""Memory-efficient replay with optional prioritization and n-step returns.

v1 stored every transition as two full 4x84x84 stacks (~56 KB), so only 10k transitions
fit comfortably. Here each step stores ONE 84x84 frame (~7 KB) and stacks are rebuilt
from indices at sample time, an 8x saving that makes a 500k buffer practical.

Layout: slot ``i`` holds the newest frame of observation ``s_i`` plus ``a_i, r_i`` and
``done_i``. The next state ``s_{i+1}`` is the stack ending at slot ``i + 1``. At an
episode start the missing history is filled by repeating the first frame, matching
Gymnasium's ``FrameStackObservation`` reset padding.
"""

from __future__ import annotations

import numpy as np


class SumTree:
    """Binary tree whose internal nodes store the sum of their children; O(log n) sampling."""

    def __init__(self, capacity: int) -> None:
        self.capacity = capacity
        self.tree = np.zeros(2 * capacity, dtype=np.float64)

    @property
    def total(self) -> float:
        return float(self.tree[1])

    def update(self, idx: int, priority: float) -> None:
        i = idx + self.capacity
        self.tree[i] = priority
        i //= 2
        while i >= 1:
            self.tree[i] = self.tree[2 * i] + self.tree[2 * i + 1]
            i //= 2

    def get(self, idx: int) -> float:
        return float(self.tree[idx + self.capacity])

    def find(self, prefix: float) -> int:
        """Smallest leaf index whose cumulative priority exceeds ``prefix``."""
        i = 1
        while i < self.capacity:
            left = 2 * i
            if prefix < self.tree[left] or self.tree[left + 1] == 0:
                i = left
            else:
                prefix -= self.tree[left]
                i = left + 1
        return i - self.capacity


class ReplayBuffer:
    def __init__(
        self,
        capacity: int,
        n_step: int = 1,
        gamma: float = 0.99,
        stack: int = 4,
        frame_shape: tuple[int, int] = (84, 84),
        prioritized: bool = False,
        alpha: float = 0.5,
        seed: int = 0,
    ) -> None:
        if capacity & (capacity - 1) and prioritized:
            # SumTree indexing is simplest with a power of two; round up.
            capacity = 1 << (capacity - 1).bit_length()
        self.capacity = capacity
        self.n_step, self.gamma, self.stack = n_step, gamma, stack
        self.frames = np.zeros((capacity, *frame_shape), dtype=np.uint8)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.dones = np.zeros(capacity, dtype=bool)
        self.starts = np.zeros(capacity, dtype=bool)
        self.ptr = 0
        self.size = 0
        self.rng = np.random.default_rng(seed)
        self.prioritized = prioritized
        self.alpha = alpha
        self.tree = SumTree(capacity) if prioritized else None
        self.max_priority = 1.0

    # ------------------------------------------------------------------ writing
    def add(self, obs: np.ndarray, action: int, reward: float, done: bool, episode_start: bool) -> None:
        i = self.ptr
        self.frames[i] = obs[-1]
        self.actions[i], self.rewards[i], self.dones[i], self.starts[i] = action, reward, done, episode_start
        if self.tree is not None:
            self.tree.update(i, self.max_priority**self.alpha)
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def __len__(self) -> int:
        return self.size

    # ------------------------------------------------------------------ reading
    def _age(self, i: int) -> int:
        oldest = self.ptr if self.size == self.capacity else 0
        return (i - oldest) % self.capacity

    def stack_at(self, k: int) -> np.ndarray:
        idx = [k]
        cur = k
        for _ in range(self.stack - 1):
            if not self.starts[cur]:
                cur = (cur - 1) % self.capacity
            idx.insert(0, cur)
        return self.frames[idx]

    def n_step_target(self, i: int) -> tuple[float, float, int] | None:
        """(discounted n-step return, bootstrap discount, index of next state) or None if invalid."""
        if self.size == 0:
            return None
        newest_age = self.size - 1
        age = self._age(i)
        if age > newest_age:
            return None
        if self.size == self.capacity and age < self.stack - 1:
            return None  # predecessor frames were overwritten
        ret, disc = 0.0, 1.0
        for m in range(self.n_step):
            j = (i + m) % self.capacity
            if age + m > newest_age:
                return None  # chain runs past the newest stored step
            ret += disc * float(self.rewards[j])
            disc *= self.gamma
            if self.dones[j]:
                return ret, 0.0, j
        nxt = (i + self.n_step) % self.capacity
        if age + self.n_step > newest_age:
            return None  # next state not written yet
        return ret, disc, nxt

    def _draw(self) -> int:
        if self.tree is None:
            return (
                int(self.rng.integers(self.size))
                if self.size < self.capacity
                else int(self.rng.integers(self.capacity))
            )
        return self.tree.find(self.rng.random() * self.tree.total)

    def sample(self, batch_size: int, beta: float = 0.4) -> dict[str, np.ndarray]:
        idxs, targets = [], []
        attempts = 0
        while len(idxs) < batch_size:
            attempts += 1
            if attempts > 100 * batch_size:
                raise RuntimeError("not enough valid transitions to sample from")
            i = self._draw()
            t = self.n_step_target(i)
            if t is not None:
                idxs.append(i)
                targets.append(t)
        idxs_a = np.array(idxs)
        ret, disc, nxt = (np.array(x) for x in zip(*targets))
        obs = np.stack([self.stack_at(i) for i in idxs])
        next_obs = np.stack([self.stack_at(j) for j in nxt])
        if self.tree is not None:
            probs = np.array([self.tree.get(i) for i in idxs]) / self.tree.total
            weights = (self.size * probs) ** (-beta)
            weights /= weights.max()
        else:
            weights = np.ones(batch_size)
        return {
            "obs": obs,
            "actions": self.actions[idxs_a],
            "returns": ret.astype(np.float32),
            "discounts": disc.astype(np.float32),
            "next_obs": next_obs,
            "weights": weights.astype(np.float32),
            "indices": idxs_a,
        }

    def update_priorities(self, indices: np.ndarray, td_errors: np.ndarray, eps: float = 1e-6) -> None:
        if self.tree is None:
            return
        for i, e in zip(indices, np.abs(td_errors) + eps):
            self.tree.update(int(i), float(e) ** self.alpha)
            self.max_priority = max(self.max_priority, float(e))
