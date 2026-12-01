# Scalable Machine Learning for RF Observation Quality Assessment

University of Alabama CS523 final project · Team 4

This project studies whether RF recordings from the Personal Space Weather Station (PSWS) Grape network are usable for scientific analysis. It combines provenance-aware evaluation of observation summaries, a raw Digital RF and I/Q pipeline, and local inference and scalability demonstrations. The research asks which features support quality decisions at new sites, how much review provenance matters, and what a repeatable scoring and alert workflow requires.

## Workflows

| Workflow | Input and prediction unit | What is available |
|---|---|---|
| Observation research | One PSWS dashboard CSV row per recording | Binary v1 pilot, three-class v2 evaluation, augmented 10 MHz benchmark, and cross-site tuning and diagnostics |
| Window research | Fixed-length `(N, 2, T)` I/Q with 22 waveform features per window | Digital RF acquisition and gap audit, annotation, site or time splits, five model adapters, and reloadable model bundles |
| Local serving | I/Q windows or ordered observation summaries | Separate binary FastAPI model contracts, batch scoring, SQLite station history, and a simulated feature-alert demo |
| Local scalability | Prepared windows or trusted model bundles | Serial versus Dask threaded preprocessing, direct versus FastAPI scoring, and single versus batch requests |

The five window models are XGBoost, Isolation Forest, aeon MultiROCKET, a native InceptionTime-style CNN, and a convolutional autoencoder. XGBoost and Isolation Forest use extracted features. The other three use the I/Q waveform. The CLI selects window models and thresholds on validation and saves the fitted preprocessing, threshold, and provenance with the model. [Evaluation protocols](docs/EVALUATION.md) · [Model bundles](docs/MODEL_ARTIFACTS.md)

## Install and run a private-data-free smoke test

Use Python 3.12 and uv from the repository root. Choose the first install for the smoke test and observation benchmarks. Choose the second for all five window models, Digital RF, Dask, FastAPI, and the full test suite. The separate `legacy-tsai` extra is for legacy artifacts.

```bash
# Observation benchmarks and minimal smoke test
uv sync --python 3.12 --locked --extra xgboost --extra dev

# Full project and test dependencies
uv sync --python 3.12 --locked --extra all --extra dev
```

NumPy, SciPy, pandas, scikit-learn, Requests, joblib, and Matplotlib are core dependencies. The optional runtime and development dependencies are declared in [pyproject.toml](pyproject.toml), with exact versions in [uv.lock](uv.lock). After syncing, `uv run --locked --no-sync` uses the installed extras.

```bash
uv run --locked --no-sync rf-quality doctor
uv run --locked --no-sync rf-quality synthetic --stations 7 --per-station 12 \
  --length 64 --seed 42 --out data/processed/smoke.npz
uv run --locked --no-sync rf-quality train --data data/processed/smoke.npz \
  --models xgboost --strict --seed 42 --out results/smoke
uv run --locked --no-sync rf-quality predict-file --data data/processed/smoke.npz \
  --model results/smoke/seed-42/xgboost/artifact --out results/smoke/scored.csv
```

This generates 84 test-fixture windows and checks training, saving, and reload. Scoring the fixture with `predict-file` demonstrates inference. Use the separate held-out test metrics from `train` to inspect the split. Synthetic labels exercise the software.

## Observation research

Obtain the original CSVs from the project team and check the SHA-256 in each reproduction guide. Keep them under `data/processed/`. An observation label applies to the whole recording. Raw I/Q window labels require separate review. Site, frequency, and reviewer metadata define and audit the evaluation cohorts. The models use allowlisted RF summaries.

| Study | Cohort and protocol | Results and reproduction |
|---|---|---|
| Original binary pilot | 63 observations, 20 grouped site splits, one calendar holdout, and label/frequency sensitivity runs | [Pilot results](docs/CSV_PILOT_STUDY.md) · [Commands and checksum](docs/CSV_PILOT_README.md) |
| Three-class v2 | Reviewed export, fixed policies, and leave-one-physical-site-out evaluation. `partially-usable` means valid with degradation. | [v2 protocol and commands](docs/V2_THREE_LEVEL_EVALUATION.md) |
| Augmented reference | 95 confirmed 10 MHz recordings across 11 physical-site groups. Co-located KD1LE nodes share a group. | [Executive summary, commands, and figures](docs/EXECUTIVE_SUMMARY_AUGMENTED_10MHZ.md) |
| Optimization | Training-only feature, threshold, and model selection with the original outer site holdouts. Includes WI6P diagnostics and the historical binary tuning study. | [Optimization results and commands](docs/OBSERVATION_MODEL_OPTIMIZATION.md) |
| Cross-station follow-up | Locked supervised replay, training-calibrated anomaly representations, and imported-source sensitivity on the previously studied confirmed cohort | [Failure-recall diagnosis](docs/SUPERVISED_FAILURE_RECALL.md) · [Cross-station study](docs/CROSS_STATION_GENERALIZATION.md) |

The augmented export has **260 rows**: 96 reviewed observations, 91 folder-labeled imports, and 73 synthetic records. One reviewed record is from 15 MHz. The 95-record confirmed 10 MHz test comprises **55 usable, 27 partially usable, and 13 not usable**.

| Confirmed 10 MHz policy | Failures detected | Failure precision | Macro F1 | Partial F1 | Valid recordings rejected |
|---|---:|---:|---:|---:|---:|
| Original two-stage Isolation Forest | 12/13 (92.3%) | 0.387 | 0.638 | 0.545 | 19/82 (23.2%) |
| Valid-only calibration, 20% inner budget | 12/13 (92.3%) | 0.400 | 0.639 | 0.512 | 18/82 (22.0%) |
| Log + robust Isolation Forest | 12/13 (92.3%) | 0.444 | 0.651 | 0.533 | 15/82 (18.3%) |
| Continuous anomaly blend | 13/13 (100%) | 0.481 | 0.673 | 0.553 | 14/82 (17.1%) |

The original two-stage Isolation Forest remains the reference. The continuous native-level and signal-integrity blend had the strongest confirmed-only result on this repeatedly studied cohort. It caught one additional KD1LE failure and still rejected six of eight valid WI6P observations. Confirmed-only supervised and hybrid tuning detected zero failures. The score replay identifies poor transfer between failure patterns at KD1LE and N5BRG. Those two physical-site groups supply all 13 confirmed failures. The new anomaly results support prospective evaluation on additional sites.

Imported-training variants detected more failures in exploratory runs. Their site and frequency metadata are unverified, so possible overlap with the confirmed holdouts remains unresolved. Synthetic rows are training-only, with fingerprint and source/parent overlap checks in exploratory folds. The separate reverse source-block test evaluates folder-labeled records with unverified site and frequency. [Augmented provenance and sensitivity results](docs/EXECUTIVE_SUMMARY_AUGMENTED_10MHZ.md) · [Tuning and WI6P diagnostics](docs/OBSERVATION_MODEL_OPTIMIZATION.md)

### Reproduce the submission results and figures

With the lab CSV and archived tuning artifacts, reproduce the reference, supervised diagnostics, cross-station comparisons, and imported-training results using the [submission commands](docs/REPRODUCIBILITY.md#cs523-submission-reproduction). The run records source, dataset, dependency and output checksums. The submission renderer uses those results to generate the [executive summary and aggregate figures](docs/EXECUTIVE_SUMMARY_AUGMENTED_10MHZ.md).

Keep the CSVs, individual predictions, split manifests with record IDs, reviewer records, raw archives, trained binaries, and run outputs local. [Data conventions](data/README.md)

## Raw Digital RF and window modeling

Use the [PSWS ingestion guide](docs/PSWS_INGESTION.md) to reproduce the verified W7LUX archive build. The audited path checks archive identity and acquisition gaps and produces 1,435 unlabeled windows. Use `rf-quality review-gallery` or `label-template` to prepare direct window review. Import provenance-bound decisions with `psws-build --reviews`. For a generic NPZ and label CSV, use `apply-labels`. [Annotation guidelines](docs/ANNOTATION_GUIDELINES.md)

With a labeled NPZ and the full environment, compare all five models:

```bash
uv run --locked --no-sync rf-quality train --data data/processed/psws_labeled.npz \
  --models all --strict --split-mode station --seeds 42 43 --out results/psws-windows
```

Station holdout groups by the NPZ station ID. Canonicalize co-located channels before the split. Time holdout uses ordered windows within each station and supports an embargo. The one verified archive demonstrates acquisition and feature extraction. Comparative model accuracy on independently reviewed windows across sites remains open. [Split and model comparison guide](docs/EVALUATION.md) · [Example grid](configs/README.md)

## Local API, alerts, and scalability

With the `serve` extra and a trusted window bundle, start FastAPI on loopback. The smoke-test bundle can serve the generated I/Q windows.

```bash
uv run --locked --no-sync rf-quality serve \
  --model results/smoke/seed-42/xgboost/artifact --port 8000
```

Use `/docs` on the local server to inspect the contracts. The feature endpoint serves binary v1-derived bundles exported from a recorded split. Three-class classification is a research evaluator. Station alerts are local SQLite events, with simulated feature alerts limited to a designated synthetic bundle and separate history. The optional generic HTTPS dispatcher requires explicit sending authorization. Live Vector integration and real incident detection remain unverified. [API requests, feature export, and simulated loopback demo](docs/LOCAL_API.md)

For performance checks use `scripts/benchmark_dask.py` and `scripts/benchmark_fastapi.py`. Dask measures local threaded feature extraction. FastAPI measures serial in-process requests and direct scoring. The verified W7LUX run and synthetic benchmarks show that task overhead can outweigh threading gains. [Scalability findings](docs/MODEL_EVALUATION_AND_SCALABILITY.md) · [Runnable verification commands](docs/VERIFICATION.md)

## Verify the repository

Install the full environment above before running the complete suite. The default tests use fixtures. The pinned public W7LUX raw archive adds a local integration test when available. [Verification commands and check results](docs/VERIFICATION.md)

```bash
uv lock --check
uv run --locked --no-sync ruff check .
uv run --locked --no-sync python -m compileall -q src scripts tests
uv run --locked --no-sync python -m pytest -q
CUDA_VISIBLE_DEVICES="" uv run --locked --no-sync python -m pytest -q
```

## Repository map and project status

| Path | Contents |
|---|---|
| [src/rf_quality/](src/rf_quality/) | Window ingestion, feature extraction, modeling, artifact persistence, and local serving |
| [scripts/](scripts/) | Observation studies, report generation, performance benchmarks, and local utilities |
| [configs/](configs/) | Example model grid and verified public W7LUX observation mapping |
| [tests/](tests/) | Synthetic fixtures, model and API contracts, and an optional real-archive check |
| [docs/](docs/README.md) | Guides, scientific reports, aggregate figures, and verification history |

The most valuable next research steps are to add independently reviewed failures from more physical sites, recover the imported recording provenance, and validate receiver and coverage effects at WI6P. Multi-site window labels and incident/recovery timelines are needed to measure window model accuracy and station alert utility. Read the [documentation index](docs/README.md) or the [research progress log](docs/RESEARCH_PROGRESS.md) for the evidence behind each research question.

## AI Acknowledgment

Generative AI tools, including ChatGPT and OpenAI Codex, were used to assist with software development, debugging, code refactoring, test development, documentation, and implementation review. The project authors reviewed and validated the resulting implementations, experimental outputs, and technical documentation and take responsibility for their accuracy and correctness.
