"""A simulated origin with a capacity and a collapse rule.

Past its capacity, throughput falls as capacity^2 / load, and the excess goes
into a backlog that drains over about ten seconds. Callers time out while it
drains, which is the metastable failure from the outage postmortems. During
the outage window every call fails at once.
"""

from __future__ import annotations

import math

import numpy as np

from shopper import FetchResult

from .world import World


class SimOrigin:
    def __init__(
        self,
        world: World,
        *,
        capacity: float = 25.0,
        down: tuple[float, float] | None = None,
        backlog_tau: float = 10.0,
        seed: int = 1,
    ) -> None:
        self.world = world
        self.capacity = capacity
        self.down = down
        self.tau = backlog_tau
        self.rng = np.random.default_rng(seed)
        self.backlog = 0.0
        self.calls = 0
        self.failures = 0

    def is_down(self, now: float) -> bool:
        return self.down is not None and self.down[0] <= now < self.down[1]

    def fetch(self, keys: list, now: float) -> list[FetchResult]:
        n = len(keys)
        self.calls += n
        if self.is_down(now):
            self.backlog = 0.0
            self.failures += n
            return [FetchResult(False) for _ in keys]

        load = self.backlog + n
        if load <= self.capacity:
            ok = np.ones(n, dtype=bool)
            unserved = 0.0
        else:
            served = self.capacity * self.capacity / load
            ok = self.rng.random(n) < served / load
            unserved = load - served
        self.backlog = unserved * math.exp(-1.0 / self.tau)
        self.failures += int((~ok).sum())

        results = []
        for k, good in zip(keys, ok):
            if good:
                v = int(self.world.version[k])
                results.append(FetchResult(True, v, v, float(self.world.last_modified[k])))
            else:
                results.append(FetchResult(False))
        return results
