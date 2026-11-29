# Research-readiness verification

Run from the repository root with Python 3.12. The audit ran on Linux x86-64 with Python 3.12.3 and uv 0.13.5. Artifacts and machine-specific JSON reports are written under ignored `data/processed/` and `results/` paths.

## Dependency, lint, and test commands

```bash
uv lock --check
uv sync --python 3.12 --locked --extra all --extra dev
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
source .venv/bin/activate
ruff check .
python -m compileall -q src scripts tests
python -m pytest -q
python -m pytest -q tests/test_dashboard_csv.py tests/test_provenance_and_features.py
python -m pytest -q tests/test_experiments.py tests/test_torch_artifact.py tests/test_enhancements.py -k 'artifact or roundtrip'
git diff --check
```

| Check | Audit outcome |
|---|---|
| `uv lock --check` and the locked full sync | Passed. The audit used `--cache-dir /tmp/rf-audit-uv-cache` and used `--offline` for the lock check. |
| Ruff, compileall, and `git diff --check` | Passed. |
| Full pytest | 42 passed. Starlette emitted one deprecation warning for its TestClient with HTTPX. |
| CSV and provenance tests | 16 passed. |
| Focused artifact tests | 4 passed, 8 deselected. Covers XGBoost, Isolation Forest, MultiROCKET, native InceptionTime, and the autoencoder. |

CSV tests use generated fixtures to exercise allowlisting, duplicate and label checks, per-partition feature screening, validation-only thresholds, deterministic scores and manifests, missing features, and calendar boundaries. Tests also cover artifact integrity and ordered feature schema, local API validation and alerts, Dask parity, Digital RF reader mocks, and download/archive handling. CI uses locked extras on Linux/CPU. Its test inputs are fixtures.

The API test and performance script completed in an unrestricted local process. Their in-process event loop stalled under the audit sandbox.

## Pilot reproduction

The checksum and all three commands in the [CSV pilot guide](CSV_PILOT_README.md) passed. Each run produced 20 grouped splits and a chronological result. To reproduce the same-environment baseline for the methodology comparison:

```bash
git show 708d6e6:scripts/benchmark_dashboard_csv.py > /tmp/rf-audit-original-benchmark.py
python /tmp/rf-audit-original-benchmark.py --csv data/processed/training_dataset.csv \
  --out results/research-audit/pilot-before --seeds 20
```

All 20 original site split memberships matched the audited run. See the [pilot study](CSV_PILOT_STUDY.md) for metric changes and interpretation.

## Window and performance smoke commands

```bash
rf-quality ingest --station S000028 --start 2022-12-09 --end 2022-12-10 --frequency 10 --dry-run
rf-quality synthetic --stations 7 --per-station 12 --length 64 --seed 42 \
  --out data/processed/research-audit-synthetic.npz
rf-quality train --data data/processed/research-audit-synthetic.npz --models all --strict \
  --seed 42 --epochs 1 --rocket-kernels 100 --out results/research-audit/synthetic-models
rf-quality predict-file --model results/research-audit/synthetic-models/seed-42/multirocket/artifact \
  --data data/processed/research-audit-synthetic.npz --out results/research-audit/synthetic-models/scored.csv
python scripts/benchmark_dask.py --data data/processed/research-audit-synthetic.npz \
  --workers 1 2 4 --repeats 5 --out results/research-audit/performance/dask.json
python scripts/benchmark_fastapi.py --data data/processed/research-audit-synthetic.npz \
  --model results/research-audit/synthetic-models/seed-42/xgboost/artifact \
  --batch-size 16 --calls 100 --warmup 5 --out results/research-audit/performance/fastapi.json
```

- The ingestion dry run printed the configured query. The synthetic command generated 84 windows. All five models trained with `--strict` on CPU, and the reloaded MultiROCKET bundle scored all 84 windows.
- Dask measures the window assembly and feature extraction path with one serial case and a fresh process per worker count. Its CPU process memory high-water mark includes NPZ loading. Timing excludes loading and DRF decoding. The script checks output parity across worker counts.
- FastAPI measures warmed serial requests for `/predict` and `/predict/batch` with pre-encoded JSON and local SQLite writes. Direct model throughput uses precomputed features. The report includes startup time, p50/p95 latency, windows per second, and peak process RSS. Local in-process timing excludes network transport, concurrent load, and GPU memory.
- Both performance commands passed on the synthetic fixture. The Dask cases produced identical feature hashes. The JSON reports are in `results/research-audit/performance/`.

## Final cleanup

- Ruff, `compileall`, and `git diff --check` passed. `uv lock --check`, a locked full-environment `uv sync --check`, and `uv pip check` passed. The environment uses NumPy 2.3.5, Numba 0.63.1, and aeon 1.6.0.
- The full suite passed with 44 tests in 6.56 s. The Dask and FastAPI CLI smoke tests ran in 1.42 s and 0.71 s, respectively. The unrestricted local run completed the in-process ASGI tests. Starlette emitted its existing HTTPX deprecation warning.
- Rerunning the full CSV pilot and both sensitivity subsets reproduced the prior audit's predictions, split manifests, thresholds, feature gains, and all non-timing metrics at full output precision. The versioned figures came from the full-pilot rerun. The per-phase timing columns are documented in the [pilot guide](CSV_PILOT_README.md#outputs).
- The performance commands above were rerun with outputs under `results/research-readiness/performance/`. Both reports matched the synthetic NPZ hash, the Dask cases matched its feature hash, and the FastAPI report matched the saved model manifest and payload hashes. Throughput was checked against measured elapsed time and the number of window evaluations. See the [measured results](RESEARCH_PROGRESS.md#synthetic-performance-measurements).

| Local JSON report | SHA-256 |
|---|---|
| `dask.json` | `2b17d2c5f924cf1ecd23c899cb6e79e62f94c715b4735f5dd2e60a5ed5a515c5` |
| `fastapi.json` | `d6220c392d34569ebfde8853fced625049248041421db005f189e0103e36a87a` |

## Outstanding validation

The real PSWS archive-to-window workflow, external Vector contract, GPU execution, concurrent serving, distributed preprocessing, and incident-level alert validity remain open.
