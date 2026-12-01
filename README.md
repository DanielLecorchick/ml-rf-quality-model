# Scalable Machine Learning for RF Observation Quality Assessment

CS523 Team 4 studies whether RF data from the PSWS Grape Digital RF network is scientifically usable for its intended analysis. The repository includes an observation-level dashboard CSV pilot and a separate Digital RF window pipeline for training, inference, and local station alerts.

This project addresses a longstanding challenge within the PSWS Lab: ensuring the scientific quality of data collected from independently operated stations. Historically, some stations have consistently submitted poor-quality data, requiring manual identification and communication with station owners to resolve underlying issues. This project aims to automate the process of assessing and labeling RF observation quality while establishing thresholds for notifying station owners when persistent data quality issues are detected. By automating quality assessment and station alerts, the project seeks to reduce manual oversight, improve data reliability, and support the continued growth of the PSWS network.

## Research questions

| Question | Current evidence |
|---|---|
| RQ1. Can models learn RF observation quality reliably? | An exploratory 63-observation tabular pilot compares four models across held-out sites and later dates. |
| RQ2. Can the system serve fast, interpretable, reproducible, scalable predictions? | Trusted I/Q and observation-feature artifacts, strict FastAPI request schemas, and local latency, throughput, and preprocessing benchmarks. |
| RQ3. Which RF features predict quality? | Training-fit XGBoost gain ranks features in the CSV pilot. |
| RQ4. Can station alerts identify persistent problems? | A loopback demo verifies synthetic station aggregation, deduplication, and alert cooldown in SQLite. Real incident detection remains unmeasured. |
| RQ5. How can we obtain and validate labels? | Dashboard label provenance, a window annotation workflow, and an expert-review protocol. |

See [research progress](docs/RESEARCH_PROGRESS.md) for evidence and open work. The [CSV pilot study](docs/CSV_PILOT_STUDY.md) has figures from reviewed PSWS observations, and the [synthetic performance results](docs/RESEARCH_PROGRESS.md#synthetic-performance-measurements) describe local preprocessing and serving.

The [model diagnostics and scalability report](docs/MODEL_EVALUATION_AND_SCALABILITY.md) covers held-out-site errors, paired RF feature ablations, and threaded Dask timings on the verified W7LUX recording.

## Architecture and model selection

| Workflow | Model | Input and fit |
|---|---|---|
| Dashboard CSV | Majority, balanced logistic regression, XGBoost, Isolation Forest | Observation-level RF summaries. Isolation Forest fits usable training observations. |
| Window NPZ | XGBoost, Isolation Forest | 22 features extracted from each I/Q window. Isolation Forest fits acceptable training windows. |
| Window NPZ | Native InceptionTime-style CNN, aeon MultiROCKET, convolutional autoencoder | Fixed-length `(N, 2, T)` I/Q. The autoencoder fits acceptable training windows. |

The native InceptionTime-style CNN is one local six-block residual network. The CSV pilot uses fixed model settings and validation-selected thresholds for learned models. The window runner can select hyperparameters and thresholds on validation, then saves each selected model as an inference bundle. See [evaluation](docs/EVALUATION.md) and [model artifacts](docs/MODEL_ARTIFACTS.md).

## Installation with the committed lockfile

Use Python 3.12 and [uv](https://docs.astral.sh/uv/). Use the first command for the full stack or the second for the CSV pilot alone.

```bash
uv sync --python 3.12 --locked --extra all --extra dev
uv sync --python 3.12 --locked --extra xgboost --extra dev
uv run --locked --no-sync rf-quality doctor
```

Digital RF, aeon, PyTorch, Dask, and FastAPI are optional extras. See [reproducibility](docs/REPRODUCIBILITY.md) for CPU/CUDA behavior and artifact compatibility.

## Dataset acquisition and preparation

For the CSV pilot, obtain the reviewed `training_dataset.csv` export from the project team and check its SHA-256. The [PSWS ingestion audit](docs/PSWS_INGESTION.md) reproduces the verified W7LUX recording build, dashboard reconciliation, window review and quality-control reports.

```bash
source .venv/bin/activate
rf-quality ingest --station S000028 --start 2022-12-09 --end 2022-12-10 --frequency 10 --dry-run
rf-quality ingest --station S000028 --start 2022-12-09 --end 2022-12-10 --frequency 10 --out data/raw --extract
rf-quality build --root data/extracted --out data/processed/psws.npz --seconds 60 --stride-seconds 60
rf-quality review-gallery --data data/processed/psws.npz --out data/review
```

The dry run prints the request. `build` discovers extracted Digital RF channel directories, creates unlabeled windows, and writes `psws_gaps.csv` for missing or unreadable windows. `psws-build` starts from ZIPs and records source identity, dataset checksums and review provenance. Use `--feature-workers 4` for threaded Dask feature extraction with the `dask` extra. Open `data/review/index.html` locally to review and export labels. See [annotation guidelines](docs/ANNOTATION_GUIDELINES.md).

## CSV feature-based evaluation

```bash
uv run --locked --no-sync python scripts/benchmark_dashboard_csv.py \
  --csv data/processed/training_dataset.csv --out results/research-audit/pilot --seeds 20
```

The benchmark holds physical sites out of training and validation, then runs a separate calendar holdout in which sites may recur. The dashboard export describes whole observations. Its features and labels have a different granularity from the window pipeline. See [input, splits, and reproduction](docs/CSV_PILOT_README.md) and the [pilot study](docs/CSV_PILOT_STUDY.md).

## Raw I/Q model evaluation

```bash
rf-quality apply-labels --data data/processed/psws.npz \
  --labels data/labels/review.csv --out data/processed/psws_labeled.npz
rf-quality train --data data/processed/psws_labeled.npz --models all --strict \
  --split-mode station --seeds 42 43 --out results/psws-windows
```

Station holdout groups by the NPZ station ID. Assign a consistent ID to co-located channels before training. Chronological evaluation uses `--split-mode time` with an embargo appropriate for window duration and correlation. See [evaluation](docs/EVALUATION.md).

## Reproducing experiments

Use the locked dependencies, verified input hash, original seeds and split manifests, and matching feature schema. The [CSV pilot guide](docs/CSV_PILOT_README.md) gives the three experiment commands. [Reproducibility](docs/REPRODUCIBILITY.md) documents dataset, source, dependency, and model metadata.

## FastAPI predictions and local alerts

```bash
rf-quality serve --model results/psws-windows/seed-42/xgboost/artifact \
  --alert-db results/local_alerts.sqlite --port 8000
```

The loopback service exposes I/Q predictions, model metadata, and recent station status. Export XGBoost or Isolation Forest from a specified dashboard split and start a feature-only server with `rf-quality serve --feature-model <bundle>`, or supply both model options. `GET /model/features` lists the exact input schema for `POST /predict/features` and `POST /predict/features/batch`. Feature predictions include the poor-quality score, validation threshold, and calibration status. See [export commands and API examples](docs/LOCAL_API.md#serve-dashboard-csv-feature-predictions).

```bash
python scripts/demo_feature_api.py --out results/feature-api/demo
```

The simulated demo exercises inference, station thresholds, deduplication, cooldown, and local alert history over loopback HTTP. Pilot predictions run without station alerts, and simulated histories use separate SQLite storage from I/Q windows. See [verification and benchmark commands](docs/VERIFICATION.md).

## Testing and validation

```bash
uv run --locked --no-sync ruff check .
uv run --locked --no-sync python -m pytest -q
```

[Verification](docs/VERIFICATION.md) records exact commands and outcomes, including a synthetic five-model smoke run and local performance checks. Synthetic inputs exercise the software pipeline only.

## Known limitations and remaining work

- The dashboard pilot spans six days and has imbalanced frequency, station, and reviewer coverage. Generalization to new sites needs a larger independently reviewed test set.
- The ingestion audit reconciled one PSWS recording to the dashboard and generated 1,435 windows. Direct window reviews and more matched sites are needed to compare the five window models scientifically.
- Production load, GPU execution, persistent station incident detection, and the external Vector contract remain unverified in this audit.
