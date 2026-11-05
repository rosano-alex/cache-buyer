"""Feature vector for the survival model."""

from __future__ import annotations

import numpy as np

from .table import EntryTable

N_BASE = 8
DAY = 86400.0


def n_features(n_classes: int) -> int:
    return n_classes + N_BASE


def build(table: EntryTable, slots: np.ndarray, now: float) -> np.ndarray:
    f = table.f
    k = len(slots)
    X = np.zeros((k, n_features(table.n_classes)))
    X[np.arange(k), table.cls[slots]] = 1.0
    age_validated = np.maximum(now - f["validated_at"][slots], 0.0)
    age_modified = np.maximum(now - f["last_modified"][slots], 0.0)
    base = table.n_classes
    X[:, base + 0] = np.log1p(age_validated) / 10.0
    X[:, base + 1] = np.log1p(age_modified) / 10.0
    X[:, base + 2] = np.log1p(table.mean_gap(slots)) / 10.0
    X[:, base + 3] = np.log1p(f["n_gaps"][slots]) / 3.0
    X[:, base + 4] = np.log1p(f["streak"][slots]) / 3.0
    X[:, base + 5] = np.log1p(f["rate"][slots] * 3600.0) / 10.0
    time_of_day = 2 * np.pi * ((now % DAY) / DAY)
    X[:, base + 6] = np.sin(time_of_day)
    X[:, base + 7] = np.cos(time_of_day)
    return X
