import numpy as np

from sim.charts import bucket_mean, bucket_share, line_chart


def test_bucket_mean_drops_partial_tail():
    np.testing.assert_allclose(bucket_mean(np.arange(12.0), bucket=5), [2.0, 7.0])


def test_bucket_share_is_percent():
    out = bucket_share(np.array([1, 1, 0, 0]), np.ones(4), np.ones(4), bucket=2)
    np.testing.assert_allclose(out, [50.0, 0.0])


def test_line_chart_writes_svg(tmp_path):
    path = tmp_path / "c.svg"
    line_chart(path, "Chart", {"ttl_30m": np.linspace(0, 5, 30), "shopper": np.linspace(5, 0, 30)},
               seconds_per_point=10, shade=(50.0, 100.0))
    svg = path.read_text()
    assert svg.startswith("<svg") and svg.count("<polyline") == 2 and "origin down" in svg


def test_log_chart_survives_nan(tmp_path):
    path = tmp_path / "log.svg"
    line_chart(path, "Log", {"shopper": np.array([1.0, np.nan, 100.0])}, seconds_per_point=10, log_y=True)
    assert "<polyline" in path.read_text()
