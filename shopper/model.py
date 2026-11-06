"""A discrete-time hazard model: P(value changed since it was last validated).

It learns from the cache's own refreshes. Each refresh is one example: the
features at that moment and whether the value changed. An unchanged refresh is
a censored observation, so no separate labelling step is needed.
"""

from __future__ import annotations

from typing import Protocol, Sequence

import numpy as np
from sklearn.neural_network import MLPClassifier

from . import features
from .table import EntryTable


class Predictor(Protocol):
    def predict(self, table: EntryTable, slots: np.ndarray, now: float) -> np.ndarray: ...
    def observe(self, X: np.ndarray, changed: np.ndarray) -> None: ...
    def maybe_train(self, now: float) -> bool: ...


class SurvivalModel:
    def __init__(
        self,
        n_classes: int,
        prior_mean_interval: Sequence[float],
        *,
        train_every: float = 30.0,
        hidden: tuple[int, ...] = (32, 32),
        epochs: int = 2,
        reservoir: int = 4000,
        min_examples: int = 50,
        seed: int = 0,
    ) -> None:
        if len(prior_mean_interval) != n_classes:
            raise ValueError("one prior mean interval per class")
        self.n_classes = n_classes
        self.prior_mean = np.asarray(prior_mean_interval, dtype=float)
        self.train_every = train_every
        self.epochs = epochs
        self.min_examples = min_examples
        self.mlp = MLPClassifier(hidden_layer_sizes=hidden, random_state=seed)
        self.fitted = False
        self._rng = np.random.default_rng(seed)
        self._buf_X: list[np.ndarray] = []
        self._buf_y: list[np.ndarray] = []
        self._buffered = 0
        self._res_size = reservoir
        self._res_X = np.zeros((0, features.n_features(n_classes)))
        self._res_y = np.zeros(0, dtype=np.int64)
        self._seen = 0
        self._last_train: float | None = None
        self.n_trainings = 0

    def prior(self, table: EntryTable, slots: np.ndarray, now: float) -> np.ndarray:
        """Exponential hazard at the class mean. Used until the first fit."""
        age = np.maximum(now - table.f["validated_at"][slots], 0.0)
        return 1.0 - np.exp(-age / self.prior_mean[table.cls[slots]])

    def predict(self, table: EntryTable, slots: np.ndarray, now: float) -> np.ndarray:
        if len(slots) == 0:
            return np.zeros(0)
        if self.fitted:
            X = features.build(table, slots, now)
            p = self.mlp.predict_proba(X)[:, 1]
        else:
            p = self.prior(table, slots, now)
        return np.where(table.jump[slots], 1.0, p)

    def observe(self, X: np.ndarray, changed: np.ndarray) -> None:
        if len(X) == 0:
            return
        self._buf_X.append(np.asarray(X, dtype=float))
        self._buf_y.append(np.asarray(changed, dtype=np.int64))
        self._buffered += len(X)

    def maybe_train(self, now: float) -> bool:
        if self._last_train is None:
            self._last_train = now
        if now - self._last_train < self.train_every:
            return False
        self._last_train = now
        if self._buffered == 0:
            return False
        if self._buffered < self.min_examples and not self.fitted:
            return False
        self._train()
        return True

    def _train(self) -> None:
        X = np.concatenate(self._buf_X)
        y = np.concatenate(self._buf_y)
        self._buf_X, self._buf_y, self._buffered = [], [], 0
        if len(self._res_X):
            take = min(len(self._res_X), len(X))
            pick = self._rng.choice(len(self._res_X), take, replace=False)
            Xt = np.concatenate([X, self._res_X[pick]])
            yt = np.concatenate([y, self._res_y[pick]])
        else:
            Xt, yt = X, y
        for _ in range(self.epochs):
            order = self._rng.permutation(len(Xt))
            self.mlp.partial_fit(Xt[order], yt[order], classes=np.array([0, 1]))
        self.fitted = True
        self.n_trainings += 1
        self._reservoir_add(X, y)

    def _reservoir_add(self, X: np.ndarray, y: np.ndarray) -> None:
        room = self._res_size - len(self._res_X)
        if room > 0:
            self._res_X = np.concatenate([self._res_X, X[:room]])
            self._res_y = np.concatenate([self._res_y, y[:room]])
            X, y = X[room:], y[room:]
        for i in range(len(X)):
            self._seen += 1
            j = self._rng.integers(0, self._seen + self._res_size)
            if j < self._res_size:
                self._res_X[j] = X[i]
                self._res_y[j] = y[i]
