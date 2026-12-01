# Reproduce the dashboard CSV pilot

Obtain the project team's reviewed PSWS dashboard export and save the original bytes as `data/processed/training_dataset.csv`. The source is an observation-level export with feature version `sqa-0.1` and label schema `research-usability-v1`. The export contains 63 rows. The project keeps source datasets and full benchmark outputs outside Git. The [pilot study](CSV_PILOT_STUDY.md) includes a versioned set of aggregate figures. See the [project README](../README.md) for installation and the window workflow.

This guide reproduces the historical binary pilot and supplies the baseline for the v1 diagnostics, tuning, and binary feature artifact exports. The later confirmed benchmark uses three labels and a separate CSV. [Augmented executive summary](EXECUTIVE_SUMMARY_AUGMENTED_10MHZ.md)

```bash
printf '%s\n' 'bab5e32406813fa6154e6b0aa050409f6ce243e3881cfd2154e591e8dc208a67  data/processed/training_dataset.csv' | sha256sum -c -
uv sync --python 3.12 --locked --extra xgboost
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
uv run --locked --no-sync python scripts/benchmark_dashboard_csv.py \
  --csv data/processed/training_dataset.csv --out results/research-audit/pilot --seeds 20
uv run --locked --no-sync python scripts/benchmark_dashboard_csv.py \
  --csv data/processed/training_dataset.csv --out results/research-audit/pilot-no-assistant --seeds 20 \
  --subset no-assistant-review
uv run --locked --no-sync python scripts/benchmark_dashboard_csv.py \
  --csv data/processed/training_dataset.csv --out results/research-audit/pilot-ten-mhz --seeds 20 \
  --subset ten-mhz
```

Use separate output directories for each run. The two subsets select rows from the same verified file before splitting. A smaller `--seeds` count uses the first seeds in 42–61. Publish results with the input hash and full split manifest.

## Input and leakage controls

- Required fields are `observation_id`, `station`, `start`, `label_source`, `target_usable` and supported RF summaries. IDs are strings. The benchmark validates the binary target and checks the optional `label` field for agreement. Internally, `poor=1` corresponds to `target_usable=0`.
- An exact allowlist identifies the RF features. Station, observation IDs, frequency, dates, reviewer and label information, instrument and analysis metadata, and comments stay outside model inputs. Unrecognized prefixed fields are listed in the profile.
- Duplicate headers, observation IDs, and same-channel/start records are rejected. The channel check uses a normalized station name and also checks the dashboard station key where available, with frequency where supplied. Reconcile duplicates against the source export before running.
- The compact candidate schema uses mean summaries and prescribed worst-case/channel summaries. Features with fewer than two distinct observed training values are dropped separately for each split. Logistic regression learns the median and scaling on training rows. Isolation Forest learns them on acceptable training rows. XGBoost uses native missing-value handling. Empty RF cells represent missingness. Infinite feature values are rejected.
- Test and validation sample 25% of available sites at each of two grouping steps. Every partition must contain both classes. The benchmark keeps the three KD1LE nodes together. For other shared physical sites, pass `--site-map path/to/sites.json`, a JSON object mapping station names to reviewed physical site IDs. Shared dashboard station keys that still span groups raise an error. Alias coverage depends on that mapping.
- The learned models use fixed hyperparameters and choose the F1-maximizing validation threshold, with balanced accuracy breaking ties. The majority baseline uses the training poor fraction and a fixed 0.5 cutoff. Test labels are used to check split class coverage and to evaluate the fixed model/threshold.
- The calendar check uses UTC boundaries at October 4 and 5, 2026. Supplied observation intervals are treated as half-open and intervals crossing a cutoff are excluded. When the export has only start times, assignment uses those times. Sites may recur. A partition missing a class produces a recorded skip.

## Outputs

`dataset_profile.json` records hashes, dependencies, seed sequence, data coverage, and schema information. `splits.json` and `chronological_split.json` record the exact sets of IDs, sites, and fitted feature names. The benchmark writes `metrics_by_split.csv`, `predictions_by_split.csv`, `model_summary.csv`, `chronological_results.csv`, `xgboost_feature_importance.csv`, label/station/frequency class counts, figures, and `research_report.md`.

The timing columns report wall-clock seconds per model and split.

| Column | Measured work |
|---|---|
| `fit_seconds` | Legacy total from model setup through test scoring, including validation work and XGBoost gain extraction. |
| `model_fit_seconds` | Model setup and training, including fitted preprocessing. For majority, this computes the training poor-class fraction. |
| `threshold_selection_seconds` | Validation scoring and cutoff selection. Majority uses a fixed cutoff and records zero. |
| `test_scoring_seconds` | Generation of test scores using the fitted model. |

The legacy total also includes work between the timed phases. Training-only feature screening and calculation of test metrics take place outside these timings. `model_summary.csv` gives the mean of each timing over site splits with the `_mean` suffix.

See [the pilot study](CSV_PILOT_STUDY.md) for results and confounders. The CSV checksum establishes the identity of the export. Linking feature derivation and annotations to original waveform archives remains future work.
