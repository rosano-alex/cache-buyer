import numpy as np

from shopper import FetchResult


class FixedPredictor:
    def __init__(self, p):
        self.p = p
        self.observed = []

    def predict(self, table, slots, now):
        return np.where(table.jump[slots], 1.0, np.full(len(slots), self.p))

    def observe(self, X, changed):
        self.observed.append((X, changed))

    def maybe_train(self, now):
        return False


class DictOrigin:
    def __init__(self, data, *, up=True):
        self.data = data
        self.up = up
        self.calls = []

    def fetch(self, keys, now):
        self.calls.append(list(keys))
        out = []
        for k in keys:
            if self.up and k in self.data:
                v, ver, lm = self.data[k]
                out.append(FetchResult(True, v, ver, lm))
            else:
                out.append(FetchResult(False))
        return out
