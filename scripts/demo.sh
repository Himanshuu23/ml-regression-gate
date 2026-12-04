#!/usr/bin/env bash
set -u

export MLGATE_DB=demo.db
rm -f demo.db demo_baseline.json

python -m mlgate run --tests matmul transformer
python -m mlgate baseline --baseline demo_baseline.json

echo
echo "clean run"
python -m mlgate run --tests matmul transformer
python -m mlgate gate --baseline demo_baseline.json || { echo "clean run was rejected"; exit 1; }

for fault in extra_matmul no_jit extra_layers; do
    echo
    echo "planted regression: $fault"
    MLGATE_INJECT=$fault python -m mlgate run --tests matmul transformer
    if python -m mlgate gate --baseline demo_baseline.json; then
        echo "regression $fault was not caught"
        exit 1
    fi
    echo "caught $fault"
done

echo
echo "all planted regressions were caught"
