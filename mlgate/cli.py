import argparse
import json
import os

from mlgate import gate, selector, store


def print_results(results):
    for key in sorted(results):
        print(f"{key:<32}{results[key]:>14.3f}")


def cmd_run(args):
    from mlgate import env
    from mlgate.bench import REGISTRY, serving

    results = {}
    for name in args.tests:
        if name == "serving" and not serving.available():
            print("skipping serving, vllm is not installed")
            continue
        print(f"running {name}")
        for metric, value in REGISTRY[name]().items():
            results[f"{name}.{metric}"] = value
    conn = store.connect(args.db)
    run_id = store.insert_run(conn, env.collect(), results)
    print_results(results)
    print(f"run id {run_id}")
    return 0


def cmd_gate(args):
    conn = store.connect(args.db)
    run_id = args.run or store.latest_run_id(conn)
    current = store.load_results(conn, run_id)
    baseline = gate.load_baseline(args.baseline)
    if baseline is None:
        print(f"no baseline at {args.baseline}, nothing to compare against")
        return 1 if args.require_baseline else 0
    checks = gate.compare(current, baseline, args.threshold)
    if not checks:
        print("run has no metrics in common with the baseline")
        return 1 if args.require_baseline else 0
    status = store.save_checks(conn, run_id, checks)
    print(f"{'metric':<28}{'baseline':>12}{'current':>12}{'change':>10}")
    for c in checks:
        mark = "ok" if c["ok"] else "REGRESSION"
        print(
            f"{c['key']:<28}{c['baseline']:>12.3f}{c['value']:>12.3f}"
            f"{c['delta_pct']:>+9.1f}%  {mark}"
        )
    print(f"gate {status} (threshold {args.threshold}%)")
    return 0 if status == "pass" else 1


def cmd_baseline(args):
    conn = store.connect(args.db)
    run_id = args.run or store.latest_run_id(conn)
    run = store.get_run(conn, run_id)
    gate.write_baseline(args.baseline, run["device"], store.load_results(conn, run_id))
    print(f"baseline updated from run {run_id}")
    return 0


def cmd_select(args):
    rules = selector.load_map(args.map)
    try:
        if args.files is not None:
            files = args.files
            old_env = json.load(open(args.old_env)) if args.old_env else {}
        else:
            files = selector.changed_files(args.base)
            old_env = selector.env_at(args.base)
    except Exception:
        print(" ".join(rules["all_tests"]))
        return 0
    with open(args.env) as f:
        new_env = json.load(f)
    components = selector.changed_components(old_env, new_env) if old_env else []
    print(" ".join(selector.select_tests(files, components, rules)))
    return 0


def cmd_export(args):
    from mlgate import exporter

    exporter.serve(args.db, args.port, args.interval)
    return 0


def build_parser():
    parser = argparse.ArgumentParser(prog="mlgate")
    parser.add_argument("--db", default=os.environ.get("MLGATE_DB", "results.db"))
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run")
    run.add_argument("--tests", nargs="+", default=["matmul", "transformer"])
    run.set_defaults(func=cmd_run)

    check = sub.add_parser("gate")
    check.add_argument("--baseline", default="baseline.json")
    check.add_argument("--threshold", type=float, default=15.0)
    check.add_argument("--run", type=int)
    check.add_argument("--require-baseline", action="store_true")
    check.set_defaults(func=cmd_gate)

    base = sub.add_parser("baseline")
    base.add_argument("--baseline", default="baseline.json")
    base.add_argument("--run", type=int)
    base.set_defaults(func=cmd_baseline)

    pick = sub.add_parser("select")
    pick.add_argument("--base", default="origin/main")
    pick.add_argument("--files", nargs="*")
    pick.add_argument("--old-env")
    pick.add_argument("--env", default="environment.json")
    pick.add_argument("--map", default="config/test_map.json")
    pick.set_defaults(func=cmd_select)

    export = sub.add_parser("export")
    export.add_argument("--port", type=int, default=9108)
    export.add_argument("--interval", type=float, default=5.0)
    export.set_defaults(func=cmd_export)

    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    return args.func(args)
