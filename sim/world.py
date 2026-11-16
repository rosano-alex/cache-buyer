"""The synthetic world: keys, popularity and the change process.

3,000 Zipf-popular keys in three change classes (volatile, normal, static).
Each key has its own rate, and changes arrive with Weibull gaps. One seeded
generator makes every draw in a fixed order, so a seed gives the same world
and the same requests whatever the policy does.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import gamma

import numpy as np

CLASS_NAMES = ("volatile", "normal", "static")


@dataclass
class WorldConfig:
    n_keys: int = 3000
    zipf_a: float = 1.0
    class_share: tuple[float, float, float] = (0.2, 0.5, 0.3)
    class_mean: tuple[float, float, float] = (120.0, 1200.0, 21600.0)
    rate_sigma: float = 1.0
    weibull_k: float = 1.6
    request_rate: float = 100.0


class World:
    def __init__(self, cfg: WorldConfig, seed: int, start: float) -> None:
        self.cfg = cfg
        self.rng = np.random.default_rng(seed)
        self.n = cfg.n_keys
        self.cls = self.rng.choice(3, size=self.n, p=cfg.class_share)
        mult = np.exp(self.rng.normal(-cfg.rate_sigma**2 / 2, cfg.rate_sigma, self.n))
        self.mean_interval = np.asarray(cfg.class_mean)[self.cls] * mult
        self.k = cfg.weibull_k
        self.scale = self.mean_interval / gamma(1 + 1 / self.k)
        ranks = self.rng.permutation(self.n) + 1
        w = 1.0 / ranks**cfg.zipf_a
        self.pop = w / w.sum()
        self.cum = np.cumsum(self.pop)
        self.version = np.zeros(self.n, dtype=np.int64)
        all_keys = np.arange(self.n)
        self.last_modified = start - self._draw(all_keys)
        self.next_change = self.last_modified + self._draw(all_keys)
        self.now = start
        self.advance(start)

    def _draw(self, keys: np.ndarray) -> np.ndarray:
        return self.rng.weibull(self.k, len(keys)) * self.scale[keys]

    def advance(self, now: float) -> None:
        due = np.flatnonzero(self.next_change <= now)
        while len(due):
            self.version[due] += 1
            self.last_modified[due] = self.next_change[due]
            self.next_change[due] += self._draw(due)
            due = due[self.next_change[due] <= now]
        self.now = now

    def requests(self) -> np.ndarray:
        n = self.rng.poisson(self.cfg.request_rate)
        keys = np.searchsorted(self.cum, self.rng.random(n))
        return np.minimum(keys, self.n - 1)

    def survival(self, keys: np.ndarray, x: np.ndarray) -> np.ndarray:
        """P(no change within x seconds of the last change), per key."""
        return np.exp(-(np.maximum(x, 0.0) / self.scale[keys]) ** self.k)
