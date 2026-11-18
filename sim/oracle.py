"""The best a model could do: P(changed) from each key's true Weibull hazard."""

from __future__ import annotations

import numpy as np

from shopper import EntryTable

from .world import World


class OraclePredictor:
    def __init__(self, world: World) -> None:
        self.world = world

    def predict(self, table: EntryTable, slots: np.ndarray, now: float) -> np.ndarray:
        if len(slots) == 0:
            return np.zeros(0)
        keys = np.fromiter((table.keys[s] for s in slots), dtype=np.int64, count=len(slots))
        last_mod = table.f["last_modified"][slots]
        validated = table.f["validated_at"][slots]
        s_now = self.world.survival(keys, now - last_mod)
        s_val = self.world.survival(keys, validated - last_mod)
        with np.errstate(divide="ignore", invalid="ignore"):
            p = 1.0 - np.where(s_val > 0, s_now / s_val, 0.0)
        p = np.clip(p, 0.0, 1.0)
        return np.where(table.jump[slots], 1.0, p)

    def observe(self, X, changed) -> None:
        pass

    def maybe_train(self, now: float) -> bool:
        return False
