"""Entry storage: one numpy column per field, indexed by slot."""

from __future__ import annotations

from typing import Any, Hashable

import numpy as np

FIELDS = (
    "validated_at",
    "last_modified",
    "gap0",
    "gap1",
    "gap2",
    "n_gaps",
    "streak",
    "rate",
    "refresh_interval",
    "last_refresh",
)


class EntryTable:
    def __init__(self, n_classes: int, capacity: int = 1024) -> None:
        self.n_classes = n_classes
        self.cap = 0
        self._index: dict[Hashable, int] = {}
        self._free: list[int] = []
        self._next = 0
        self.keys: list[Any] = []
        self.values: list[Any] = []
        self.versions: list[Any] = []
        self.present = np.zeros(0, dtype=bool)
        self.jump = np.zeros(0, dtype=bool)  # a write happened: hazard forced to 1
        self.cls = np.zeros(0, dtype=np.int64)
        self.f: dict[str, np.ndarray] = {name: np.zeros(0) for name in FIELDS}
        self._grow(capacity)

    def _grow(self, new_cap: int) -> None:
        extra = new_cap - self.cap
        self.present = np.concatenate([self.present, np.zeros(extra, dtype=bool)])
        self.jump = np.concatenate([self.jump, np.zeros(extra, dtype=bool)])
        self.cls = np.concatenate([self.cls, np.zeros(extra, dtype=np.int64)])
        for name in FIELDS:
            self.f[name] = np.concatenate([self.f[name], np.zeros(extra)])
        self.keys.extend([None] * extra)
        self.values.extend([None] * extra)
        self.versions.extend([None] * extra)
        self.cap = new_cap

    def _alloc(self) -> int:
        if self._free:
            return self._free.pop()
        if self._next >= self.cap:
            self._grow(self.cap * 2)
        slot = self._next
        self._next += 1
        return slot

    def __len__(self) -> int:
        return len(self._index)

    def __contains__(self, key: Hashable) -> bool:
        return key in self._index

    def index(self, key: Hashable) -> int:
        return self._index.get(key, -1)

    def indices(self, keys: list) -> np.ndarray:
        get = self._index.get
        return np.fromiter((get(k, -1) for k in keys), dtype=np.int64, count=len(keys))

    def present_slots(self) -> np.ndarray:
        return np.flatnonzero(self.present)

    def put(
        self,
        key: Hashable,
        value: Any,
        version: Any,
        cls: int,
        now: float,
        last_modified: float,
        *,
        refresh_interval: float = 60.0,
    ) -> int:
        if key in self._index:
            raise KeyError(f"{key!r} already present; use validate()")
        slot = self._alloc()
        self._index[key] = slot
        self.keys[slot] = key
        self.values[slot] = value
        self.versions[slot] = version
        self.present[slot] = True
        self.jump[slot] = False
        self.cls[slot] = cls
        f = self.f
        f["validated_at"][slot] = now
        f["last_modified"][slot] = last_modified
        f["gap0"][slot] = f["gap1"][slot] = f["gap2"][slot] = 0.0
        f["n_gaps"][slot] = 0.0
        f["streak"][slot] = 0.0
        f["rate"][slot] = 0.0
        f["refresh_interval"][slot] = refresh_interval
        f["last_refresh"][slot] = now
        return slot

    def validate(
        self,
        slot: int,
        now: float,
        value: Any,
        version: Any,
        last_modified: float,
        *,
        interval_alpha: float = 0.3,
    ) -> bool:
        """Record a refresh outcome. Returns True if the value changed."""
        f = self.f
        interval = max(now - f["last_refresh"][slot], 0.0)
        f["refresh_interval"][slot] = (1 - interval_alpha) * f["refresh_interval"][slot] + interval_alpha * interval
        f["last_refresh"][slot] = now
        f["validated_at"][slot] = now
        self.jump[slot] = False
        changed = version != self.versions[slot]
        if changed:
            gap = last_modified - f["last_modified"][slot]
            if gap > 0:
                f["gap2"][slot] = f["gap1"][slot]
                f["gap1"][slot] = f["gap0"][slot]
                f["gap0"][slot] = gap
                f["n_gaps"][slot] += 1
            f["streak"][slot] = 0.0
            f["last_modified"][slot] = last_modified
            self.values[slot] = value
            self.versions[slot] = version
        else:
            f["streak"][slot] += 1
        return changed

    def remove(self, key: Hashable) -> None:
        slot = self._index.pop(key)
        self.present[slot] = False
        self.keys[slot] = self.values[slot] = self.versions[slot] = None
        self._free.append(slot)

    def mean_gap(self, slots: np.ndarray) -> np.ndarray:
        f = self.f
        n = np.minimum(f["n_gaps"][slots], 3)
        total = f["gap0"][slots] + f["gap1"][slots] + f["gap2"][slots]
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(n > 0, total / np.maximum(n, 1), 0.0)
