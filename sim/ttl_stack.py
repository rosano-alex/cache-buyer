"""The baseline: a TTL fallback stack, tuned better than most deployments.

Per-class soft TTL, a hard TTL (soft plus grace), stale-while-revalidate,
stale-if-error, single-flight, XFetch early refresh, TTL jitter and a circuit
breaker (20-call window, 50 percent threshold, 30 s open, 5 probes).
"""

from __future__ import annotations

import math
from collections import deque

import numpy as np

from shopper import Served

from .origin import SimOrigin
from .world import World


class TTLStack:
    def __init__(
        self,
        world: World,
        origin: SimOrigin,
        *,
        soft: tuple[float, float, float] = (30.0, 300.0, 3600.0),
        grace: float = 1800.0,
        jitter: float = 0.1,
        xfetch_beta: float = 1.0,
        xfetch_delta: float = 1.0,
        breaker_window: int = 20,
        breaker_threshold: float = 0.5,
        breaker_open: float = 30.0,
        breaker_probes: int = 5,
        seed: int = 2,
    ) -> None:
        self.world = world
        self.origin = origin
        self.soft = np.asarray(soft, dtype=float)
        self.grace = grace
        self.jitter = jitter
        self.beta = xfetch_beta
        self.delta = xfetch_delta
        self.rng = np.random.default_rng(seed)
        n = world.n
        self.present = np.zeros(n, dtype=bool)
        self.version = np.zeros(n, dtype=np.int64)
        self.soft_exp = np.zeros(n)
        self.hard_exp = np.zeros(n)
        self.window: deque[bool] = deque(maxlen=breaker_window)
        self.threshold = breaker_threshold
        self.open_secs = breaker_open
        self.max_probes = breaker_probes
        self.state = "closed"
        self.opened_at = -math.inf
        self.probes = 0

    def put(self, key: int, version: int, now: float) -> None:
        j = self.jitter
        self.present[key] = True
        self.version[key] = version
        self.soft_exp[key] = now + self.soft[self.world.cls[key]] * (1 + self.rng.uniform(-j, j))
        self.hard_exp[key] = self.soft_exp[key] + self.grace * (1 + self.rng.uniform(-j, j))

    def _allow(self, now: float, want: int) -> int:
        if self.state == "closed":
            return want
        if self.state == "open":
            if now - self.opened_at < self.open_secs:
                return 0
            self.state, self.probes = "half", 0
        return max(0, min(want, self.max_probes - self.probes))

    def _record(self, oks: list[bool], now: float) -> None:
        if not oks:
            return
        if self.state == "half":
            self.probes += len(oks)
            if not all(oks):
                self.state, self.opened_at = "open", now
                self.window.clear()
            elif self.probes >= self.max_probes:
                self.state = "closed"
                self.window.clear()
            return
        self.window.extend(oks)
        if len(self.window) == self.window.maxlen:
            fail = sum(1 for ok in self.window if not ok) / len(self.window)
            if fail >= self.threshold:
                self.state, self.opened_at = "open", now
                self.window.clear()

    def serve(self, keys, now: float) -> list[Served]:
        keys = [int(k) for k in keys]
        out: list[Served] = [Served("error")] * len(keys)
        sync: dict[int, list[int]] = {}
        bg: dict[int, None] = {}
        for i, k in enumerate(keys):
            if not self.present[k]:
                sync.setdefault(k, []).append(i)
                continue
            if now < self.soft_exp[k]:
                out[i] = Served("hit", self.version[k], self.version[k])
                u = self.rng.random()
                if now - self.beta * self.delta * math.log(u) >= self.soft_exp[k]:
                    bg[k] = None
            elif now < self.hard_exp[k]:
                out[i] = Served("hit", self.version[k], self.version[k])
                bg[k] = None
            else:
                sync.setdefault(k, []).append(i)
        sync_keys = list(sync)
        bg_keys = [k for k in bg if k not in sync]
        allowed = self._allow(now, len(sync_keys) + len(bg_keys))
        fetch_keys = (sync_keys + bg_keys)[:allowed]
        results = self.origin.fetch(fetch_keys, now) if fetch_keys else []
        self._record([r.ok for r in results], now)
        fetched = dict(zip(fetch_keys, results))
        for k, r in fetched.items():
            if r.ok:
                self.put(k, r.version, now)
        for k, idxs in sync.items():
            r = fetched.get(k)
            if r is not None and r.ok:
                for i in idxs:
                    out[i] = Served("fresh", r.version, r.version)
        return out

    def end_tick(self, now: float) -> None:
        pass
