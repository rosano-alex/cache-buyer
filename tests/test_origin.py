from sim.origin import SimOrigin
from sim.world import World, WorldConfig


def make_world():
    return World(WorldConfig(n_keys=50), seed=0, start=0.0)


def test_under_capacity_everything_succeeds():
    origin = SimOrigin(make_world(), capacity=25.0)
    out = origin.fetch(list(range(10)), now=0.0)
    assert all(r.ok for r in out) and origin.failures == 0


def test_outage_fails_everything_and_clears_backlog():
    origin = SimOrigin(make_world(), down=(10.0, 20.0))
    origin.backlog = 5.0
    out = origin.fetch([1, 2, 3], now=15.0)
    assert not any(r.ok for r in out)
    assert origin.backlog == 0.0 and origin.failures == 3


def test_outage_window_is_half_open():
    origin = SimOrigin(make_world(), down=(10.0, 20.0))
    assert origin.is_down(10.0) and not origin.is_down(20.0)


def test_overload_drops_some_calls_and_builds_backlog():
    origin = SimOrigin(make_world(), capacity=5.0)
    out = origin.fetch(list(range(50)) * 2, now=0.0)
    assert any(not r.ok for r in out)
    assert origin.backlog > 0


def test_successful_result_carries_version_and_time():
    world = make_world()
    origin = SimOrigin(world, capacity=25.0)
    r = origin.fetch([3], now=0.0)[0]
    assert r.ok and r.version == int(world.version[3])
