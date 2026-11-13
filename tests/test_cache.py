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


def test_exploration_rate_is_about_one_percent():
    cache, origin = make(p=0.0, price=1e4, explore=0.01)
    for k in range(100):
        cache.put(k, "v", 1, 0.0, 0.0)
    keys = list(np.random.default_rng(0).integers(0, 100, size=10_000))
    for i in range(100):
        cache.serve(keys[i * 100:(i + 1) * 100], now=float(i + 1))
        cache.end_tick(float(i + 1))
    assert 60 < sum(len(c) for c in origin.calls) < 150


def test_training_examples_come_from_refreshes_only():
    cache, _ = make(p=0.99, price=1e-3, explore=0.0, jitter_sigma=0.0)
    cache.put(1, "old", 1, 0.0, 0.0)
    cache.serve([1, 2], now=5.0)
    (X, y), = cache.model.observed
    assert X.shape[0] == 1 and list(y) == [False]


def test_staleness_and_runway_are_estimates():
    cache, _ = make(p=0.25, price=1e4, explore=0.0)
    for k in range(4):
        cache.put(k, "v", 1, 0.0, 0.0)
    cache.serve([0, 1, 2, 3], now=1.0)
    cache.end_tick(1.0)
    assert abs(cache.staleness_estimate() - 0.25) < 1e-9
    assert cache.confidence_runway(now=1.0, horizon=600.0) > 0


def test_ceilings_must_match_classes():
    with pytest.raises(ValueError):
        ShopperCache(DictOrigin({}), FixedPredictor(0.1), PriceController(25), n_classes=2,
                     class_of=lambda k: 0, config=CacheConfig(ceilings=[0.9]))
