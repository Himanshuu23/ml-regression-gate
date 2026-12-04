import json
import os


def lower_is_better(key):
    return key.endswith("_ms")


def compare(current, baseline, threshold):
    checks = []
    for key in sorted(current):
        if key not in baseline:
            continue
        base = baseline[key]
        value = current[key]
        delta = (value - base) / base * 100
        worse_by = delta if lower_is_better(key) else -delta
        checks.append(
            {
                "key": key,
                "baseline": base,
                "value": value,
                "delta_pct": delta,
                "ok": worse_by <= threshold,
            }
        )
    return checks


def load_baseline(path):
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)["metrics"]


def write_baseline(path, device, metrics):
    existing = load_baseline(path) or {}
    existing.update(metrics)
    with open(path, "w") as f:
        json.dump({"device": device, "metrics": existing}, f, indent=2, sort_keys=True)
