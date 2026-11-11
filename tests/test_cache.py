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


def test_miss_is_fetched_even_when_price_is_huge():
    cache, origin = make(price=1e4)
    out = cache.serve([1, 1, 2], now=0.0)
    assert [o.status for o in out] == ["fresh", "fresh", "fresh"]
    assert origin.calls == [[1, 2]]


def test_miss_on_dead_origin_is_an_error():
    cache, _ = make(origin=DictOrigin({}, up=False))
    assert cache.serve([7], now=0.0)[0].status == "error"


def test_cheap_entry_is_served_without_origin():
    cache, origin = make(p=0.1, price=1e4, explore=0.0)
    cache.put(1, "old", 1, last_modified=0.0, now=0.0)
    out = cache.serve([1, 1], now=5.0)
    assert all(o.status == "hit" and o.value == "old" for o in out)
    assert origin.calls == []


def test_risky_expensive_entry_is_refused():
    cache, origin = make(p=0.99, price=1e4, explore=0.0)
    cache.put(1, "old", 1, 0.0, 0.0)
    assert cache.serve([1], now=5.0)[0].status == "error"
    assert origin.calls == []


