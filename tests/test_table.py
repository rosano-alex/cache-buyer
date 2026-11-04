import numpy as np
import pytest

from shopper.table import EntryTable


def test_put_and_lookup():
    t = EntryTable(n_classes=2, capacity=2)
    s = t.put("a", "v1", 1, cls=1, now=10.0, last_modified=5.0)
    assert t.index("a") == s and "a" in t and len(t) == 1
    with pytest.raises(KeyError):
        t.put("a", "v1", 1, cls=1, now=10.0, last_modified=5.0)


def test_grows_past_capacity():
    t = EntryTable(n_classes=1, capacity=2)
    for i in range(10):
        t.put(i, i, i, cls=0, now=0.0, last_modified=0.0)
    assert len(t) == 10


def test_validate_records_gaps_when_changed():
    t = EntryTable(n_classes=1)
    s = t.put("k", "v1", 1, 0, now=0.0, last_modified=0.0)
    assert t.validate(s, 30.0, "v1", 1, 0.0) is False
    assert t.validate(s, 120.0, "v2", 2, last_modified=100.0) is True
    assert t.values[s] == "v2" and t.f["gap0"][s] == 100.0
    assert t.f["streak"][s] == 0


def test_remove_reuses_slot():
    t = EntryTable(n_classes=1, capacity=1)
    s1 = t.put("a", 1, 1, 0, 0.0, 0.0)
    t.remove("a")
    assert "a" not in t
    assert t.put("b", 2, 2, 0, 0.0, 0.0) == s1


def test_mean_gap_is_zero_without_history():
    t = EntryTable(n_classes=1)
    s = t.put("k", "v", 1, 0, now=0.0, last_modified=0.0)
    assert t.mean_gap(np.array([s]))[0] == 0.0
