from sim.origin import SimOrigin
from sim.ttl_stack import TTLStack
from sim.world import World, WorldConfig


def make(down=None):
    world = World(WorldConfig(n_keys=100), seed=0, start=0.0)
    origin = SimOrigin(world, capacity=1000.0, down=down)
    return TTLStack(world, origin, seed=1), origin


def test_miss_is_fetched_and_stored():
    stack, origin = make()
    out = stack.serve([3], now=0.0)
    assert out[0].status == "fresh" and stack.present[3]


def test_fresh_entry_is_a_hit_with_no_origin_call():
    stack, origin = make()
    stack.put(4, 0, now=0.0)
    calls = origin.calls
    assert stack.serve([4], now=1.0)[0].status == "hit"
    assert origin.calls == calls


def test_expired_entry_past_grace_fails_when_origin_is_down():
    stack, _ = make(down=(0.0, 1e9))
    stack.put(4, 0, now=0.0)
    assert stack.serve([4], now=20000.0)[0].status == "error"


def test_breaker_opens_after_a_full_window_of_failures():
    stack, _ = make(down=(0.0, 1e9))
    stack.serve(list(range(20)), now=0.0)
    assert stack.state == "open"


def test_open_breaker_makes_no_origin_calls():
    stack, origin = make(down=(0.0, 1e9))
    stack.serve(list(range(20)), now=0.0)
    calls = origin.calls
    stack.serve([50], now=10.0)
    assert origin.calls == calls
