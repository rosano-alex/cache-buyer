import numpy as np

from sim.world import World, WorldConfig


def test_same_seed_same_world():
    a = World(WorldConfig(n_keys=300), seed=4, start=0.0)
    b = World(WorldConfig(n_keys=300), seed=4, start=0.0)
    np.testing.assert_array_equal(a.cls, b.cls)
    np.testing.assert_array_equal(a.next_change, b.next_change)


def test_popularity_is_a_distribution():
    w = World(WorldConfig(n_keys=300), seed=0, start=0.0)
    assert abs(w.pop.sum() - 1.0) < 1e-9


def test_advance_moves_versions_forward():
    w = World(WorldConfig(n_keys=300), seed=0, start=0.0)
    w.advance(10_000.0)
    assert w.version.sum() > 0
    assert np.all(w.next_change > 10_000.0)


def test_requests_hit_valid_keys():
    w = World(WorldConfig(n_keys=300), seed=0, start=0.0)
    keys = w.requests()
    assert np.all((keys >= 0) & (keys < 300))


def test_survival_starts_at_one_and_falls():
    w = World(WorldConfig(n_keys=300), seed=0, start=0.0)
    keys = np.arange(10)
    np.testing.assert_allclose(w.survival(keys, np.zeros(10)), 1.0)
    assert np.all(w.survival(keys, np.full(10, 1e6)) < 1e-6)
