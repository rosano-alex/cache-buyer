"""The origin's congestion price: one number, in units of wrong answers avoided.

It rises fast when calls fail, steers utilisation toward a target, and decays
slowly when the origin is quiet. One number is easy to publish in a header or
gossip to the fleet.
"""

from __future__ import annotations

import math


class PriceController:
    def __init__(
        self,
        capacity: float,
        *,
        target: float = 0.3,
        failure_gain: float = 0.6,
        util_gain: float = 0.5,
        decay: float = 0.05,
        lo: float = 1e-3,
        hi: float = 1e4,
        initial: float = 1.0,
        health_alpha: float = 0.5,
        up_threshold: float = 0.5,
    ) -> None:
        self.capacity = capacity
        self.target = target
        self.failure_gain = failure_gain
        self.util_gain = util_gain
        self.decay = decay
        self.lo, self.hi = lo, hi
        self.price = initial
        self.success_ewma = 1.0
        self.health_alpha = health_alpha
        self.up_threshold = up_threshold

    def tick(self, calls: int, successes: int) -> float:
        if calls > 0:
            rate = successes / calls
            self.price *= math.exp(self.failure_gain * (1.0 - rate))
            self.price *= math.exp(self.util_gain * (calls / self.capacity - self.target))
            self.success_ewma = (1 - self.health_alpha) * self.success_ewma + self.health_alpha * rate
        else:
            self.price *= math.exp(-self.decay)
        self.price = min(max(self.price, self.lo), self.hi)
        return self.price

    @property
    def origin_up(self) -> bool:
        return self.success_ewma > self.up_threshold
