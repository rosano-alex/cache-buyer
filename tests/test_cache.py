import numpy as np
import pytest

from shopper import CacheConfig, PriceController, ShopperCache

from conftest import DictOrigin, FixedPredictor


def make(p=0.1, price=1.0, origin=None, **cfg):
    origin = origin or DictOrigin({k: (f"v{k}", 1, 0.0) for k in range(100)})
    config = CacheConfig(ceilings=[0.95], **cfg)
    cache = ShopperCache(origin, FixedPredictor(p), PriceController(capacity=25, initial=price),
                         n_classes=1, class_of=lambda k: 0, config=config, seed=0)
    return cache, origin


def test_cheap_refresh_is_bought_and_waited_for():
    cache, origin = make(p=0.99, price=1e-3, explore=0.0, jitter_sigma=0.0)
    cache.put(1, "old", 1, 0.0, 0.0)
    origin.data[1] = ("new", 2, 10.0)
    out = cache.serve([1], now=20.0)
    assert out[0].status == "fresh" and out[0].value == "new"
    assert cache.table.values[cache.table.index(1)] == "new"


def test_lane_admits_highest_value_first():
    cache, origin = make(p=0.5, price=1e-3, explore=0.0, jitter_sigma=0.0, lane_width=2)
    for k in range(5):
        cache.put(k, "old", 1, 0.0, 0.0)
    t = cache.table
    for k, rate in zip(range(5), [0.1, 5.0, 0.2, 3.0, 0.3]):
        t.f["rate"][t.index(k)] = rate
    cache.serve(list(range(5)), now=1.0)
    assert sorted(origin.calls[0]) == [1, 3]


def test_invalidate_forces_a_buy():
    cache, origin = make(p=0.0, price=0.5, explore=0.0, jitter_sigma=0.0)
    cache.put(1, "old", 1, 0.0, 0.0)
    cache.serve([1], now=1.0)
    assert origin.calls == []
    cache.invalidate(1)
    origin.data[1] = ("new", 2, 1.5)
    assert cache.serve([1], now=2.0)[0].value == "new"


