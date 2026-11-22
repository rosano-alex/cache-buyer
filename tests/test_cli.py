from sim.cli import POLICIES, SWEEP_POINTS, main


def test_sweep_labels_are_unique():
    labels = [label for label, _, _ in SWEEP_POINTS]
    assert len(labels) == len(set(labels))


def test_default_policies_are_named():
    assert "shopper" in POLICIES and "oracle" in POLICIES


def test_one_policy_writes_reports(tmp_path):
    main(["--out", str(tmp_path), "--policies", "ttl_30m"])
    assert (tmp_path / "full_results.txt").exists()
    assert (tmp_path / "origin_rps.svg").exists()
    assert not (tmp_path / "price.svg").exists()
