import numpy as np

from sim.report import format_table, phase_table, write_timeseries
from sim.run import Result


def fake(policy, price=None):
    n = 20
    return Result(policy, np.arange(n, dtype=float), np.full(n, 40), np.full(n, 3), np.full(n, 2),
                  np.full(n, 7.0), price, 0.1)


def test_format_table_blanks_repeated_first_column():
    rows = [{"phase": "steady", "x": 1.5}, {"phase": "steady", "x": 3.0}]
    lines = format_table(rows, [("phase", "Phase", ""), ("x", "Value", ".1f")]).splitlines()
    assert lines[2].split() == ["steady", "1.5"]
    assert lines[3].split() == ["3.0"]


def test_timeseries_has_header_and_one_row_per_bucket(tmp_path):
    path = tmp_path / "ts.csv"
    write_timeseries(path, [fake("ttl_30m"), fake("shopper", price=np.full(20, 2.0))])
    lines = path.read_text().splitlines()
    assert lines[0].startswith("t,ttl_30m_correct") and lines[0].endswith("shopper_price")
    assert len(lines) == 3


def test_phase_table_lists_each_policy():
    text = phase_table([fake("ttl_30m"), fake("oracle")], [("steady", 0.0, 10.0), ("outage", 10.0, 20.0)])
    body = text.splitlines()[2:]
    assert len(body) == 4 and "outage" in body[2]
