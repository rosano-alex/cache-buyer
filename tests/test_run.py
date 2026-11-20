import numpy as np
import pytest

from sim.run import Result, Scenario, build_policy, run_policy
from sim.origin import SimOrigin
from sim.world import World, WorldConfig

SMALL = WorldConfig(n_keys=200)


def small(**kw):
    base = dict(duration=300, warmup=60.0, outage=None, world=SMALL, seed=3)
    base.update(kw)
    return Scenario(**base)


def test_phases_are_contiguous():
    phases = Scenario().phases()
    assert [p[0] for p in phases] == ["steady", "outage", "recovery", "late"]
    for (_, _, end), (_, start, _) in zip(phases, phases[1:]):
        assert end == start


def test_no_outage_means_one_phase():
    assert [p[0] for p in small().phases()] == ["steady"]


def test_unknown_policy_is_rejected():
    sc = small()
    world = World(sc.world, sc.seed, -sc.warmup)
    with pytest.raises(ValueError):
        build_policy("nope", world, SimOrigin(world), sc)


def test_ttl_run_has_no_price():
    r = run_policy("ttl_30m", small())
    assert r.price is None and len(r.t) == 300


def test_shopper_run_reports_price_inside_bounds():
    r = run_policy("shopper", small())
    assert r.price is not None
    assert np.all((r.price >= 1e-3) & (r.price <= 1e4))


def test_same_seed_gives_same_run():
    a = run_policy("ttl_30m", small())
    b = run_policy("ttl_30m", small())
    np.testing.assert_array_equal(a.correct, b.correct)


def test_phase_percentages_sum_to_hundred():
    sc = small(outage=(100, 200))
    for row in run_policy("oracle", sc).phase_rows(sc.phases()):
        assert row["correct"] + row["wrong"] + row["error"] == pytest.approx(100.0)
