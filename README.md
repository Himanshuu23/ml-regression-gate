# mlgate

Performance regression gate for JAX/XLA workloads. Runs a benchmark suite, stores results in SQLite, and fails the build when a metric drops past a threshold versus the baseline.

## Components

- JAX benchmarks: matmul and a small transformer training step
- Optional vLLM serving benchmark
- SQLite result store
- Gate with a configurable threshold
- GitHub Actions workflow
- Prometheus exporter and Grafana dashboard
- Selective re-testing based on changed files and environment versions

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-gpu.txt
```

CPU only: `pip install -r requirements.txt`

Serving benchmark: `pip install -r requirements-serving.txt`

## Usage

```bash
export XLA_PYTHON_CLIENT_PREALLOCATE=false

python -m mlgate run --tests matmul transformer
python -m mlgate baseline
python -m mlgate run --tests matmul transformer
python -m mlgate gate
```

| Command | Purpose |
| --- | --- |
| `run --tests ...` | Run benchmarks and store them in `results.db` |
| `baseline` | Save a run as `baseline.json` |
| `gate --threshold 15` | Compare a run to the baseline, exit 1 on regression |
| `select --base origin/main` | Print the tests affected by a change |
| `export` | Serve Prometheus metrics on port 9108 |

## Metrics

| Benchmark | Metrics |
| --- | --- |
| matmul | `tflops`, `latency_ms` |
| transformer | `tokens_per_sec`, `step_latency_ms` |
| serving | `tokens_per_sec`, `request_latency_ms` |

Metrics ending in `_ms` fail when they increase. All others fail when they decrease.

## Planted regressions

Set `MLGATE_INJECT` to introduce a known regression.

| Value | Effect | Result on RTX 2050 |
| --- | --- | --- |
| `extra_matmul` | Runs the matmul twice | matmul latency +56.8% |
| `no_jit` | Disables `jax.jit` for the transformer | step latency +2050.8% |
| `extra_layers` | Doubles transformer depth | step latency +62.9% |

```bash
MLGATE_INJECT=no_jit python -m mlgate run --tests matmul transformer
python -m mlgate gate
```

`./scripts/demo.sh` runs a clean pass followed by all three regressions.

## vLLM serving

- Model: `facebook/opt-125m`, fp16, eager mode
- Throughput: 32 prompts of 64 new tokens in one batch
- Latency: median of 5 single-request runs
- Skipped automatically if vLLM is not installed
- Run it as a separate command so JAX and vLLM do not compete for GPU memory

```bash
python -m mlgate run --tests serving
```

## Selective re-testing

`environment.json` lists the driver, CUDA, JAX, firmware and vLLM versions. `config/test_map.json` maps each component and file to the tests it affects.

- Driver or CUDA change: matmul, transformer, serving
- JAX change: matmul, transformer
- Firmware change: matmul, serving
- vLLM change: serving
- Edit to a single benchmark file: that benchmark only
- Edit to shared code: all tests
- No relevant change: no tests
- Falls back to all tests when git history is unavailable

```bash
python -m mlgate select --base origin/main
```

## Dashboard

```bash
python -m mlgate export &
cd monitoring && docker compose up -d
```

Grafana runs on http://localhost:3000 and Prometheus on http://localhost:9090. The "ML Regression Gate" dashboard is provisioned automatically.

![Grafana dashboard](docs/grafana-dashboard.png)

## CI

`.github/workflows/gate.yml` runs on pull requests, pushes to `main`, and manual dispatch.

- Runs the unit tests
- Selects the tests affected by the change
- Restores the baseline from the cache of previous `main` runs
- Runs the selected benchmarks and gates at 25%
- Updates the baseline only on `main` after a passing, non-injected run
- Uploads `results.db` as an artifact

Manual dispatch accepts an `inject` value to plant a regression in CI.

Clean run:

![CI pass](docs/ci-pass.png)

Planted `no_jit` regression:

![CI fail](docs/ci-fail.png)

## Layout

```
mlgate/
  bench/        matmul, transformer, serving
  cli.py        command line entry
  gate.py       threshold comparison and baseline file
  store.py      SQLite schema and queries
  selector.py   change to test mapping
  exporter.py   Prometheus metrics
config/         test map
monitoring/     Prometheus and Grafana setup
scripts/        regression demo
tests/          unit tests
```
