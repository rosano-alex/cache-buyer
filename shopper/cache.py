"""The per-request decision: serve, buy a refresh, or refuse.

    p     = P(changed) from the model
    value = p * (1 + request rate * refresh interval)
    miss            fetch now; a miss is never price-gated
    value > price   buy a refresh (with some noise on the price); wait for it
                    if p >= 0.9 and the origin is up
    p < ceiling     serve the entry, otherwise refuse

Purchases go through a fixed-width lane, highest value first. About 1% of
served entries are also checked at random. Those checks train the model and
probe the origin during an outage.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Hashable, Protocol, Sequence

import numpy as np

from . import features
from .model import Predictor
from .price import PriceController
from .table import EntryTable


@dataclass
class FetchResult:
    ok: bool
    value: Any = None
    version: Any = None
    last_modified: float = 0.0


class Origin(Protocol):
    def fetch(self, keys: list, now: float) -> list[FetchResult]: ...


@dataclass
class Served:
    status: str  # "hit", "fresh" or "error"
    value: Any = None
    version: Any = None
    p: float = 0.0


@dataclass
class CacheConfig:
    ceilings: Sequence[float]
    lane_width: int = 15
    wait_threshold: float = 0.9
    explore: float = 0.01
    jitter_sigma: float = 0.3
    rate_alpha: float = 1.0 / 60.0
    initial_refresh_interval: float = 60.0


@dataclass
class TickStats:
    requests: int = 0
    hits: int = 0
    fresh: int = 0
    errors: int = 0
    origin_calls: int = 0
    origin_ok: int = 0
    bought: int = 0
    admitted: int = 0
    explored: int = 0
    p_sum: float = 0.0


class ShopperCache:
    def __init__(
        self,
        origin: Origin,
        model: Predictor,
        price: PriceController,
        *,
        n_classes: int,
        class_of: Callable[[Hashable], int],
        config: CacheConfig,
        seed: int = 0,
    ) -> None:
        if len(config.ceilings) != n_classes:
            raise ValueError("one ceiling per class")
        self.origin = origin
        self.model = model
        self.price = price
        self.class_of = class_of
        self.cfg = config
        self.ceilings = np.asarray(config.ceilings, dtype=float)
        self.table = EntryTable(n_classes)
        self.rng = np.random.default_rng(seed)
        self.stats = TickStats()
        self.last_stats = TickStats()

    def put(self, key: Hashable, value: Any, version: Any, last_modified: float, now: float) -> None:
        self.table.put(
            key, value, version, self.class_of(key), now, last_modified,
            refresh_interval=self.cfg.initial_refresh_interval,
        )

    def invalidate(self, key: Hashable) -> None:
        """A write happened: the hazard jumps to 1."""
        slot = self.table.index(key)
        if slot >= 0:
            self.table.jump[slot] = True

    def serve(self, keys: Sequence[Hashable], now: float) -> list[Served]:
        keys = list(keys)
        n = len(keys)
        t, cfg, st = self.table, self.cfg, self.stats
        st.requests += n
        out = [Served("error")] * n
        if n == 0:
            return out

        slots = t.indices(keys)
        has = slots >= 0
        safe = np.maximum(slots, 0)

        # request-rate EWMA over present entries; one tick is one second
        counts = np.zeros(t.cap)
        np.add.at(counts, slots[has], 1.0)
        rate = t.f["rate"]
        present = t.present
        rate[present] = (1 - cfg.rate_alpha) * rate[present] + cfg.rate_alpha * counts[present]

        p = np.zeros(n)
        if has.any():
            uniq, inv = np.unique(slots[has], return_inverse=True)
            p[has] = self.model.predict(t, uniq, now)[inv]
        value = p * (1.0 + t.f["rate"][safe] * t.f["refresh_interval"][safe])
        noise = self.rng.lognormal(0.0, cfg.jitter_sigma, n)
        buy = has & (value > self.price.price * noise)
        wait = buy & (p >= cfg.wait_threshold) & self.price.origin_up
        explore = has & ~buy & (self.rng.random(n) < cfg.explore)
        st.bought += int(buy.sum())
        st.explored += int(explore.sum())

        admitted = self._admit(slots[buy], value[buy])
        st.admitted += len(admitted)
        refresh_list = sorted(admitted | {int(s) for s in slots[explore]})
        miss_keys = list(dict.fromkeys(k for k, h in zip(keys, has) if not h))
        fetch_keys = miss_keys + [t.keys[s] for s in refresh_list]

        fetched: dict = {}
        if fetch_keys:
            before = features.build(t, np.array(refresh_list, dtype=np.int64), now) if refresh_list else None
            results = self.origin.fetch(fetch_keys, now)
            st.origin_calls += len(fetch_keys)
            st.origin_ok += sum(1 for r in results if r.ok)
            fetched = dict(zip(fetch_keys, results))
            for k in miss_keys:
                r = fetched[k]
                if r.ok:
                    self.put(k, r.value, r.version, r.last_modified, now)
            self._apply_refreshes(refresh_list, fetched, before, now)

        ceiling = self.ceilings[t.cls[safe]]
        for i, k in enumerate(keys):
            if not has[i]:
                r = fetched.get(k)
                if r is not None and r.ok:
                    out[i] = Served("fresh", r.value, r.version, 0.0)
                    st.fresh += 1
                else:
                    st.errors += 1
                continue
            s = int(slots[i])
            if wait[i] and s in admitted:
                r = fetched[t.keys[s]]
                if r.ok:
                    out[i] = Served("fresh", r.value, r.version, 0.0)
                    st.fresh += 1
                    continue
            if p[i] < ceiling[i]:
                out[i] = Served("hit", t.values[s], t.versions[s], float(p[i]))
                st.hits += 1
                st.p_sum += float(p[i])
            else:
                st.errors += 1
        return out

    def _admit(self, bslots: np.ndarray, bval: np.ndarray) -> set[int]:
        admitted: set[int] = set()
        if len(bslots) == 0:
            return admitted
        order = np.argsort(-bval, kind="stable")
        for s in bslots[order]:
            s = int(s)
            if s in admitted:
                continue
            if len(admitted) >= self.cfg.lane_width:
                break
            admitted.add(s)
        return admitted

    def _apply_refreshes(self, refresh_list: list[int], fetched: dict, before, now: float) -> None:
        t = self.table
        labels, rows = [], []
        for i, s in enumerate(refresh_list):
            r = fetched[t.keys[s]]
            if not r.ok:
                continue
            labels.append(t.validate(s, now, r.value, r.version, r.last_modified))
            rows.append(i)
        if rows:
            self.model.observe(before[rows], np.array(labels))

    def end_tick(self, now: float) -> None:
        self.price.tick(self.stats.origin_calls, self.stats.origin_ok)
        self.model.maybe_train(now)
        self.last_stats, self.stats = self.stats, TickStats()

    def staleness_estimate(self) -> float:
        """The cache's own estimate of the wrong-answer share in its last tick."""
        s = self.last_stats
        served = s.hits + s.fresh
        return s.p_sum / served if served else 0.0

    def confidence_runway(self, now: float, horizon: float) -> float:
        """Requests per second the cache expects it cannot cover if the outage lasts `horizon` more seconds."""
        slots = self.table.present_slots()
        if len(slots) == 0:
            return 0.0
        p = self.model.predict(self.table, slots, now + horizon)
        return float(np.sum(self.table.f["rate"][slots] * p))
