import numpy as np

from shopper.features import DAY, build, n_features
from shopper.table import EntryTable


def make_table():
    t = EntryTable(n_classes=3)
    t.put("a", 1, 1, cls=0, now=100.0, last_modified=50.0)
    t.put("b", 2, 2, cls=2, now=200.0, last_modified=150.0)
    return t, np.array([t.index("a"), t.index("b")])


def test_shape_and_one_hot_class():
    t, slots = make_table()
    X = build(t, slots, now=300.0)
    assert X.shape == (2, n_features(3)) == (2, 11)
    np.testing.assert_array_equal(X[:, :3], [[1, 0, 0], [0, 0, 1]])


def test_age_grows_with_time():
    t, slots = make_table()
    assert np.all(build(t, slots, 3000.0)[:, 3] > build(t, slots, 300.0)[:, 3])


def test_time_of_day_is_on_unit_circle():
    t, slots = make_table()
    for now in (0.0, 12345.6, DAY * 3.7):
        X = build(t, slots, now)
        np.testing.assert_allclose(X[:, 9] ** 2 + X[:, 10] ** 2, 1.0)
