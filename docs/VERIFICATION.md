# Verification and audit history

Run from the repository root with Python 3.12. Use the [full locked installation](../README.md#install-and-run-a-private-data-free-smoke-test) for the complete suite. Store machine-specific artifacts and reports under ignored `data/processed/` and `results/` paths.

## Final verification commands

```bash
uv lock --check
uv sync --python 3.12 --locked --check --extra all --extra dev
uv pip check
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
uv run --locked --no-sync ruff check .
uv run --locked --no-sync python -m compileall -q src scripts tests
env -u CUDA_VISIBLE_DEVICES uv run --locked --no-sync python -m pytest -q -rs
CUDA_VISIBLE_DEVICES="" uv run --locked --no-sync python -m pytest -q -rs
git diff --check
git diff --cached --check
```

The default suite requires no private data or network access. The real-archive integration check uses the pinned W7LUX ZIP if present and otherwise skips. The API tests exercise in-process TestClient requests. The optional Uvicorn demo uses local HTTP. Run those checks in an environment that permits local sockets. [W7LUX input](PSWS_INGESTION.md#reproduce-the-w7lux-build) · [Loopback demo](LOCAL_API.md#run-the-simulated-station-demo)

## CS523 submission run

The final reproduction used the locked full Python 3.12.3 environment on Linux x86-64, seed 42 and CPU scoring. The checked input was the published 260-row dataset with SHA-256 `54d1e83ffac7933510c98dcedfd448dd280cc411abfcadf015382b91b425ef46`. The local run is under `results/cs523-submission-verified/`. Its manifest records Git HEAD, the dirty checkout's runner hashes, dependency and lockfile versions, the inputs to the locked replay, the commands and the output checksums. [Exact reproduction commands](REPRODUCIBILITY.md#cs523-submission-reproduction)

| Check | Submission outcome |
|---|---|
| Complete suite, normal CUDA visibility | 108 passed, zero skips, one warning. |
| Complete suite, CUDA explicitly hidden | 108 passed, zero skips, one warning. |
| Environment and static checks | Lockfile, locked full environment, installed dependencies, Ruff, Python compilation and both Git diff checks passed. |
| Historical reproducibility | Byte-identical comparison against the local archives for all 15 historical v2 outputs, all seven augmented reference outputs, and all 13 supervised replay outputs. |
| Cross-station reproducibility | All 14 existing scientific and figure artifacts matched byte for byte. In the existing manifest only the runner hash changed. The opt-in warm first-stage inference timing is a new, machine-dependent CSV. |
| Publication | The renderer verified artifact hashes, recomputed metrics from confusion counts, checked the site totals, and reproduced the executive Markdown and seven figures byte for byte from the same run. |
| Links and privacy | Relative Markdown links and figure references resolved. The staged set contained no raw dataset, per-observation predictions, binary model artifact, or match to the checked credential and personal-path patterns. The run and private data paths are Git-ignored. |

Both suites emitted the existing Starlette TestClient/HTTPX deprecation warning. Normal visibility leaves the default device-selection path available. The reproduced observation comparisons and warm timings used the CPU. The historical tuning search is archived. This run refits its selected supervised configurations and thresholds. [Final executive summary](EXECUTIVE_SUMMARY_AUGMENTED_10MHZ.md)

## Final project audit

Checks ran locally on Linux x86-64 with Python 3.12.3 and uv 0.13.5. The locked full environment and installed dependency checks passed. The public W7LUX ZIP was available locally and exercised its integration test.

| Check | Outcome |
|---|---|
| Complete suite, normal CUDA visibility | 101 passed, zero skips. |
| Complete suite, `CUDA_VISIBLE_DEVICES=""` | 101 passed, zero skips. |
| Static checks | Ruff, Python compilation, shell syntax, and both Git diff checks passed. |
| Window workflow | Generated 84 windows, trained the quick-start XGBoost model and all five window models, and reloaded XGBoost and MultiROCKET for offline scoring. |
| Ingestion and scalability | PSWS dry-run query passed. The serial and two- and four-worker Dask cases reproduced the same feature hash. |
| Local serving | API and performance CLI tests passed. The Uvicorn feature demo verified loopback scoring, deduplication, cooldown, and two local alerts. |
| Observation reports | The v2 CLI generated a report for the 92-record reviewed export and reconciled it with v1. The augmented executive renderer generated all eight figures. The scatter and three-panel confusion matrix received presentation updates using the original verified values. The other six figures matched byte for byte. |
| Reference reproducibility | In both CUDA modes, all seven augmented reference output files matched the saved local reproduction byte for byte, including the exploratory source outputs. The saved tuning artifacts verified the published operating points. |
| Documentation and privacy | Repository-relative Markdown links and figure references resolved. The index and working tree were scanned for common credential patterns and machine-specific paths. Raw inputs, individual predictions, model binaries, reviewer data, and private run outputs belong in ignored paths. |

Each full suite emitted one Starlette TestClient deprecation warning about HTTPX. The locked versions are retained. The augmented reader's DataFrame fragmentation warning and the executive figures' font fallback warning were addressed without a dependency change. The CPU-only XGBoost metric fix remains in effect. [Optimization verification](OBSERVATION_MODEL_OPTIMIZATION.md#augmented-reproduction-and-artifacts)

## Earlier audit results

The sections below record successive historical verification runs and their original suite sizes. The earlier audit used Linux x86-64, Python 3.12.3, and uv 0.13.5.

### Dependency, lint, and test commands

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
| `uv lock --check` and the locked full sync | Passed. The historical lock check ran offline against an existing uv cache. |
| Ruff, compileall, and `git diff --check` | Passed. |
| Full pytest | 42 passed. Starlette emitted one deprecation warning for its TestClient with HTTPX. |
| CSV and provenance tests | 16 passed. |
| Focused artifact tests | 4 passed, 8 deselected. Covers XGBoost, Isolation Forest, MultiROCKET, native InceptionTime, and the autoencoder. |

CSV tests use generated fixtures to exercise allowlisting, duplicate and label checks, per-partition feature screening, validation-only thresholds, deterministic scores and manifests, missing features, and calendar boundaries. Tests also cover artifact integrity and ordered feature schema, local API validation and alerts, Dask parity, Digital RF reader mocks, and download/archive handling. CI uses locked extras on Linux/CPU. Its test inputs are fixtures.

The API test and performance script completed in an unrestricted local process. Their in-process event loop stalled under the audit sandbox.

### Pilot reproduction

The checksum and all three commands in the [CSV pilot guide](CSV_PILOT_README.md) passed. Each run produced 20 grouped splits and a chronological result. To reproduce the same-environment baseline for the methodology comparison:

```bash
git show 708d6e6:scripts/benchmark_dashboard_csv.py > /tmp/rf-audit-original-benchmark.py
python /tmp/rf-audit-original-benchmark.py --csv data/processed/training_dataset.csv \
  --out results/research-audit/pilot-before --seeds 20
```

All 20 original site split memberships matched the audited run. See the [pilot study](CSV_PILOT_STUDY.md) for metric changes and interpretation.

### Window and performance smoke commands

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

### Final cleanup

- Ruff, `compileall`, and `git diff --check` passed. `uv lock --check`, a locked full-environment `uv sync --check`, and `uv pip check` passed. The environment uses NumPy 2.3.5, Numba 0.63.1, and aeon 1.6.0.
- The full suite passed with 44 tests in 6.56 s. The Dask and FastAPI CLI smoke tests ran in 1.42 s and 0.71 s, respectively. The unrestricted local run completed the in-process ASGI tests. Starlette emitted its existing HTTPX deprecation warning.
- Rerunning the full CSV pilot and both sensitivity subsets reproduced the prior audit's predictions, split manifests, thresholds, feature gains, and all non-timing metrics at full output precision. The versioned figures came from the full-pilot rerun. The per-phase timing columns are documented in the [pilot guide](CSV_PILOT_README.md#outputs).
- The performance commands above were rerun with outputs under `results/research-readiness/performance/`. Both reports matched the synthetic NPZ hash, the Dask cases matched its feature hash, and the FastAPI report matched the saved model manifest and payload hashes. Throughput was checked against measured elapsed time and the number of window evaluations. See the [measured results](RESEARCH_PROGRESS.md#synthetic-performance-measurements).

| Local JSON report | SHA-256 |
|---|---|
| `dask.json` | `2b17d2c5f924cf1ecd23c899cb6e79e62f94c715b4735f5dd2e60a5ed5a515c5` |
| `fastapi.json` | `d6220c392d34569ebfde8853fced625049248041421db005f189e0103e36a87a` |

### Outstanding validation

The verified W7LUX archive exercised the real archive-to-window workflow. Independent multi-site window labels, external Vector delivery, dedicated GPU modeling benchmarks, concurrent serving, distributed preprocessing, and incident-level alert validity remain open. [Ingestion audit](PSWS_INGESTION.md)

### Feature serving and station demo

#### Dependency and regression checks

```bash
uv sync --python 3.12 --locked --extra all --extra dev
source .venv/bin/activate
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
ruff check .
python -m compileall -q src scripts tests
python -m pytest -q
python -m pytest -q tests/test_alerts_and_api.py tests/test_dashboard_csv.py \
  tests/test_performance_benchmarks.py tests/test_enhancements.py
git diff --check
```

The sync used the existing uv cache. Ruff, compileall, and diff checks passed. The
full suite passed with **51 tests** and the focused suite with **29 tests**. Both
reported Starlette's existing HTTPX TestClient deprecation warning. TestClient
and the Uvicorn loopback demo needed local socket access beyond the sandbox.

#### Export and pilot parity

Use the [pilot commands](CSV_PILOT_README.md) to regenerate the grouped manifest
and verify the original CSV SHA-256. The validation run used the existing
`results/research-audit/pilot/splits.json` and chose seed 42 before validating scores.

```bash
pilot_sha=bab5e32406813fa6154e6b0aa050409f6ce243e3881cfd2154e591e8dc208a67
python scripts/benchmark_dashboard_csv.py --csv data/processed/training_dataset.csv \
  --split-manifest results/research-audit/pilot/splits.json --split-seed 42 \
  --dataset-sha256 "$pilot_sha" --export-model xgboost --out results/feature-api/pilot-xgb
python scripts/benchmark_dashboard_csv.py --csv data/processed/training_dataset.csv \
  --split-manifest results/research-audit/pilot/splits.json --split-seed 42 \
  --dataset-sha256 "$pilot_sha" --export-model isolation_forest --out results/feature-api/pilot-if
```

Both exports reproduced the 25 held-out scores and the validation threshold in the
saved seed-42 result. Rerunning the 20 grouped splits and the calendar evaluation for
the full CSV, no-assistant-review subset, and 10 MHz subset gave identical prediction
CSVs, split manifests, and XGBoost feature-gain files. Thresholds and non-timing metrics
matched exactly in all three runs. The compared rerun files were written to separate
local output directories.

#### Local API and performance commands

```bash
python scripts/demo_feature_api.py --out results/feature-api/demo-final
python scripts/benchmark_fastapi.py \
  --model results/research-audit/synthetic-models/seed-42/xgboost/artifact \
  --data data/processed/research-audit-synthetic.npz \
  --feature-model results/feature-api/pilot-xgb --feature-csv data/processed/training_dataset.csv \
  --batch-size 16 --calls 100 --warmup 5 --out results/feature-api/fastapi-xgb.json
python scripts/benchmark_fastapi.py \
  --feature-model results/feature-api/pilot-if --feature-csv data/processed/training_dataset.csv \
  --batch-size 16 --calls 100 --warmup 5 --out results/feature-api/fastapi-if.json
python scripts/benchmark_dask.py --data data/processed/research-audit-synthetic.npz \
  --workers 1 2 4 --repeats 5 --out results/feature-api/dask.json
```

The Uvicorn demo verified actual loopback requests. The final station history contained
five distinct observations and two local events. Dask preprocessing reproduced the
same feature hash in all three worker cases. The FastAPI benchmark used in-process
TestClient with a separate temporary database for I/Q and disabled feature monitoring.
See [measured results and scope](RESEARCH_PROGRESS.md#experimental-performance).

| Local JSON report | SHA-256 |
|---|---|
| `demo-final/demo.json` | `550d66f513b649566b5e2fe0f774b5db756a6fff5a2209267735c203448c58ea` |
| `fastapi-xgb.json` | `106c7cf3b760a117f378edf4ab845679f996b27765d896af4b428faee811f464` |
| `fastapi-if.json` | `dbafa2f7f1746a8fc63f946d5b18417b3f50b7fa745284104fe44bb04d71dfc4` |
| `dask.json` | `973a96fec5e304b5a47bd87b69d1b1106fc14bdf9fe46edc605ef78f4b44f652` |
