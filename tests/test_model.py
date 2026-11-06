import numpy as np
import pytest

from shopper import features
from shopper.model import SurvivalModel
from shopper.table import EntryTable


def test_prior_before_fit_grows_with_age():
    t = EntryTable(n_classes=2)
    s0 = t.put("a", 1, 1, cls=0, now=0.0, last_modified=0.0)
    s1 = t.put("b", 1, 1, cls=1, now=0.0, last_modified=0.0)
    m = SurvivalModel(2, prior_mean_interval=[120.0, 3600.0])
    p = m.predict(t, np.array([s0, s1]), now=120.0)
    np.testing.assert_allclose(p, [1 - np.exp(-1.0), 1 - np.exp(-120 / 3600)])


def test_jump_forces_probability_one():
    t = EntryTable(n_classes=1)
    s = t.put("a", 1, 1, 0, 0.0, 0.0)
    t.jump[s] = True
    assert SurvivalModel(1, [60.0]).predict(t, np.array([s]), 1.0)[0] == 1.0


def test_constructor_checks_prior_count():
    with pytest.raises(ValueError):
        SurvivalModel(2, prior_mean_interval=[60.0])


def test_empty_predict_and_idle_training():
    t = EntryTable(n_classes=1)
    m = SurvivalModel(1, [60.0])
    assert m.predict(t, np.array([], dtype=np.int64), 0.0).shape == (0,)
    m.maybe_train(100.0)
    assert m.maybe_train(200.0) is False and m.n_trainings == 0


def test_learns_older_entries_are_likelier_changed():
    rng = np.random.default_rng(1)
    t = EntryTable(n_classes=1)
    m = SurvivalModel(1, [600.0], train_every=1.0, min_examples=10, epochs=5, seed=1)
    slots = [t.put(i, 0, 0, 0, now=0.0, last_modified=0.0) for i in range(200)]
    now = 0.0
    for _ in range(40):
        now += 1.0
        ages = rng.uniform(1, 1500, size=len(slots))
        for s, age in zip(slots, ages):
            t.f["validated_at"][s] = now - age
        X = features.build(t, np.array(slots), now)
        m.observe(X, rng.random(len(slots)) < 1 - np.exp(-ages / 300.0))
        m.maybe_train(now)
    assert m.fitted
    young = t.put("y", 0, 0, 0, now, now)
    old = t.put("o", 0, 0, 0, now - 1400, now - 1400)
    p = m.predict(t, np.array([young, old]), now + 1.0)
    assert p[1] > p[0]
