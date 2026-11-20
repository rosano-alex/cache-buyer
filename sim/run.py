"""Run one policy through one scenario and score every response."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from shopper import CacheConfig, PriceController, ShopperCache, SurvivalModel

from .oracle import OraclePredictor
from .origin import SimOrigin
from .ttl_stack import TTLStack
from .world import World, WorldConfig

CEILINGS = (0.80, 0.95, 0.995)


@dataclass
class Scenario:
    duration: float = 6 * 3600
    warmup: float = 1800.0
    outage: tuple[float, float] | None = (2 * 3600, 2 * 3600 + 40 * 60)
    capacity: float = 25.0
    seed: int = 0
    world: WorldConfig = field(default_factory=WorldConfig)

    def phases(self) -> list[tuple[str, float, float]]:
        if self.outage is None:
            return [("steady", 0.0, self.duration)]
        a, b = self.outage
        out = [("steady", 0.0, a), ("outage", a, b)]
        recovery_end = min(b + 3600.0, self.duration)
        out.append(("recovery", b, recovery_end))
        if recovery_end < self.duration:
            out.append(("late", recovery_end, self.duration))
        return out


@dataclass
class Result:
    policy: str
    t: np.ndarray
    correct: np.ndarray
    wrong: np.ndarray
    error: np.ndarray
    origin: np.ndarray
    price: np.ndarray | None
    seconds: float

    def phase_rows(self, phases):
        rows = []
        for name, a, b in phases:
            m = (self.t >= a) & (self.t < b)
            total = max(self.correct[m].sum() + self.wrong[m].sum() + self.error[m].sum(), 1)
            rows.append({
                "phase": name,
                "policy": self.policy,
                "correct": 100 * self.correct[m].sum() / total,
                "wrong": 100 * self.wrong[m].sum() / total,
                "error": 100 * self.error[m].sum() / total,
                "origin_rps": self.origin[m].mean() if m.any() else 0.0,
                "peak_rps": self.origin[m].max() if m.any() else 0.0,
            })
        return rows


def build_policy(name: str, world: World, origin: SimOrigin, sc: Scenario, *, soft_scale: float = 1.0, target: float = 0.3):
    if name.startswith("ttl"):
        grace = 180 * 60.0 if name == "ttl_180m" else 1800.0
        soft = tuple(s * soft_scale for s in (30.0, 300.0, 3600.0))
        return TTLStack(world, origin, soft=soft, grace=grace, seed=sc.seed + 2)
    if name == "shopper":
        model = SurvivalModel(3, prior_mean_interval=sc.world.class_mean, train_every=30.0, seed=sc.seed)
    elif name == "oracle":
        model = OraclePredictor(world)
    else:
        raise ValueError(name)
    price = PriceController(capacity=sc.capacity, target=target)
    cfg = CacheConfig(ceilings=CEILINGS, lane_width=15)
    return ShopperCache(origin, model, price, n_classes=3,
                        class_of=lambda k: int(world.cls[k]), config=cfg, seed=sc.seed + 3)


def run_policy(name: str, sc: Scenario, *, soft_scale: float = 1.0, target: float = 0.3, log=None) -> Result:
    start = -sc.warmup
    world = World(sc.world, sc.seed, start)
    origin = SimOrigin(world, capacity=sc.capacity, down=sc.outage, seed=sc.seed + 1)
    policy = build_policy(name, world, origin, sc, soft_scale=soft_scale, target=target)
    is_ttl = isinstance(policy, TTLStack)

    for k in range(world.n):
        if is_ttl:
            policy.put(k, int(world.version[k]), start)
        else:
            policy.put(k, int(world.version[k]), int(world.version[k]), float(world.last_modified[k]), start)

    n_ticks = int(sc.duration)
    t = np.arange(n_ticks, dtype=float)
    correct = np.zeros(n_ticks, dtype=np.int64)
    wrong = np.zeros(n_ticks, dtype=np.int64)
    error = np.zeros(n_ticks, dtype=np.int64)
    origin_calls = np.zeros(n_ticks, dtype=np.int64)
    price = None if is_ttl else np.zeros(n_ticks)

    started = time.perf_counter()
    for tick in range(int(start), n_ticks):
        now = float(tick)
        world.advance(now)
        keys = world.requests()
        calls_before = origin.calls
        served = policy.serve(keys, now)
        policy.end_tick(now)
        if tick < 0:
            continue
        truth = world.version[keys]
        c = w = e = 0
        for s, v in zip(served, truth):
            if s.status == "error":
                e += 1
            elif s.version == v:
                c += 1
            else:
                w += 1
        correct[tick], wrong[tick], error[tick] = c, w, e
        origin_calls[tick] = origin.calls - calls_before
        if price is not None:
            price[tick] = policy.price.price
        if log and tick % 3600 == 0 and tick > 0:
            log(f"  {name}: {tick // 3600}h elapsed ({time.perf_counter() - started:.0f}s)")
    return Result(name, t, correct, wrong, error, origin_calls, price, time.perf_counter() - started)
