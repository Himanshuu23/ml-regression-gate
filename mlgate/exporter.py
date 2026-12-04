import time

from prometheus_client import Gauge, start_http_server

from mlgate import store

value_gauge = Gauge(
    "mlgate_metric", "Benchmark value", ["bench", "metric", "device", "commit"]
)
delta_gauge = Gauge("mlgate_delta_pct", "Change versus baseline in percent", ["key"])
pass_gauge = Gauge("mlgate_gate_pass", "1 if the last gated run passed, 0 if it failed")
time_gauge = Gauge("mlgate_run_timestamp_seconds", "Timestamp of the latest run")


def refresh(db_path):
    conn = store.connect(db_path)
    run_id = store.latest_run_id(conn)
    if run_id is None:
        return
    run = store.get_run(conn, run_id)
    value_gauge.clear()
    delta_gauge.clear()
    for key, value in store.load_results(conn, run_id).items():
        bench, metric = key.split(".", 1)
        value_gauge.labels(bench, metric, run["device"], run["commit_sha"]).set(value)
    for check in store.load_checks(conn, run_id):
        delta_gauge.labels(check["key"]).set(check["delta_pct"])
    if run["status"] in ("pass", "fail"):
        pass_gauge.set(1 if run["status"] == "pass" else 0)
    time_gauge.set(run["ts"])
    conn.close()


def serve(db_path, port, interval):
    start_http_server(port)
    while True:
        refresh(db_path)
        time.sleep(interval)
