import numpy as np

from shopper.table import EntryTable
from sim.oracle import OraclePredictor
from sim.world import World, WorldConfig


def test_fresh_entry_has_zero_change_probability():
    world = World(WorldConfig(n_keys=20), seed=0, start=0.0)
    table = EntryTable(n_classes=3)
    s = table.put(5, 0, 0, 0, now=100.0, last_modified=float(world.last_modified[5]))
    p = OraclePredictor(world).predict(table, np.array([s]), now=100.0)
    np.testing.assert_allclose(p, 0.0, atol=1e-12)


def test_probability_rises_with_time_since_validation():
    world = World(WorldConfig(n_keys=20), seed=0, start=0.0)
    table = EntryTable(n_classes=3)
    s = table.put(5, 0, 0, 0, now=0.0, last_modified=float(world.last_modified[5]))
    oracle = OraclePredictor(world)
    assert oracle.predict(table, np.array([s]), 1e4)[0] > oracle.predict(table, np.array([s]), 10.0)[0]


def test_training_hooks_are_noops():
    oracle = OraclePredictor(World(WorldConfig(n_keys=5), seed=0, start=0.0))
    assert oracle.maybe_train(1.0) is False
