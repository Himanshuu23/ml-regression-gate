from mlgate import gate, store


def test_higher_is_better_drop_fails():
    checks = gate.compare({"a.tokens_per_sec": 80.0}, {"a.tokens_per_sec": 100.0}, 15)
    assert checks[0]["ok"] is False
    assert round(checks[0]["delta_pct"]) == -20


def test_small_drop_passes():
    checks = gate.compare({"a.tokens_per_sec": 95.0}, {"a.tokens_per_sec": 100.0}, 15)
    assert checks[0]["ok"] is True


def test_lower_is_better_increase_fails():
    checks = gate.compare({"a.latency_ms": 130.0}, {"a.latency_ms": 100.0}, 15)
    assert checks[0]["ok"] is False


def test_improvement_passes():
    checks = gate.compare({"a.latency_ms": 50.0}, {"a.latency_ms": 100.0}, 15)
    assert checks[0]["ok"] is True


def test_metric_missing_from_baseline_is_skipped():
    assert gate.compare({"a.x": 1.0}, {}, 15) == []


def test_store_records_status(tmp_path):
    conn = store.connect(str(tmp_path / "r.db"))
    info = {
        "commit": "abc",
        "device": "cpu",
        "backend": "cpu",
        "jax": "0",
        "driver": "none",
        "cuda": "none",
        "inject": "",
    }
    run_id = store.insert_run(conn, info, {"a.latency_ms": 130.0})
    checks = gate.compare({"a.latency_ms": 130.0}, {"a.latency_ms": 100.0}, 15)
    assert store.save_checks(conn, run_id, checks) == "fail"
    assert store.get_run(conn, run_id)["status"] == "fail"


def test_baseline_merges_partial_runs(tmp_path):
    path = str(tmp_path / "b.json")
    gate.write_baseline(path, "cpu", {"a.x": 1.0})
    gate.write_baseline(path, "cpu", {"b.y": 2.0})
    assert gate.load_baseline(path) == {"a.x": 1.0, "b.y": 2.0}
