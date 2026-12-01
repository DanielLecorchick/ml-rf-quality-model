# Reproducibility controls

## Environment

Python 3.12 and the committed `uv.lock` define the reference environment. See the [installation choices](../README.md#install-and-run-a-private-data-free-smoke-test) and [verification commands](VERIFICATION.md). Use `uv run --locked --no-sync` after syncing to keep the selected extras installed. CI installs the locked test extras and hides CUDA devices. For an intentional dependency update, use `scripts/generate_lock.sh`, review the lock diff, and rerun the affected workflows.

The audited lock pins NumPy 2.3.5 and Numba 0.63.1. Aeon 1.6 requires Numba below 0.64. MultiROCKET training failed with the previous NumPy 2.4 lock because that Numba series still referenced `np.trapz`, which NumPy 2.4 removed. [Numba 0.64 release notes](https://numba.readthedocs.io/en/0.64.0/release/0.64.0-notes.html)

PyTorch models automatically choose CUDA when available and otherwise use CPU. Set `CUDA_VISIBLE_DEVICES=''` to force CPU. Tensor bundles load weights onto CPU first, then move to the selected device. Record the device, driver/runtime, processor, OS, and any thread controls with the run. Seeds and dependency pins support reruns. Expect numerical differences across devices, hardware, and native library versions. See [verification](VERIFICATION.md) for the tested scope.

When the home directory is read-only, point `MPLCONFIGDIR` to a writable local cache directory for Matplotlib. This keeps font cache writes out of the default home location.

## Data and splits

- **Binary pilot.** Retain the original export, any physical-site map, and the grouped and chronological split manifests. The manifests include accepted row IDs and fitted feature names. [Pilot guide](CSV_PILOT_README.md)
- **Augmented evaluation.** Keep the original CSV, its provenance audit and physical-site mapping, the seed, and the aggregate metric and confusion files. For optimization also keep the locked policies, inner and outer split manifests, the fitted columns, and individual predictions in local storage. [Reference reproduction](EXECUTIVE_SUMMARY_AUGMENTED_10MHZ.md#6-reproducibility-and-delivery) · [Tuning artifacts](OBSERVATION_MODEL_OPTIMIZATION.md#augmented-reproduction-and-artifacts)
- **Raw Digital RF.** Retain the query/download manifest, archive SHA-256, channel and sample-rate information, window length/stride, skipped-window gap report, annotation export, and derived NPZ. Record the linkage among original archive, observation ID, window ID, and reviewers. The CLI run metadata hashes the NPZ and optional grid and records arguments, installed versions, and the Git revision when available.
- Preserve `uv.lock`, the source revision and any local diff, the seed list and split manifests, model artifacts, and evaluation files for the run. Review test results after locking features, model settings, and thresholds. Keep raw data, model bundles, per-observation outputs, and private source paths in working storage or an authorized archive. Expect elapsed time and process memory to vary between benchmark runs.

## CS523 submission reproduction

Use the full locked Python 3.12 environment and run from the repository root. Obtain the published 260-row CSV and the archived augmented tuning directory from the project team. The replay needs `study_manifest.json`, `splits.json`, `selections.json` and `predictions.csv` from the same prior run. The saved choices supply the training-side supervised configurations and thresholds, so this procedure skips the historical search. The archived file descriptions are in the [optimization report](OBSERVATION_MODEL_OPTIMIZATION.md#augmented-reproduction-and-artifacts).

```bash
uv lock --check
uv sync --locked --python 3.12 --extra all --extra dev
sha256sum data/processed/training_dataset_augmented_80.csv

uv run --locked --no-sync python scripts/reproduce_cs523_submission.py \
  --csv data/processed/training_dataset_augmented_80.csv \
  --prior-study results/model-optimization/augmented-tuning-10mhz \
  --out results/cs523-submission-replay

uv run --locked --no-sync python scripts/render_dashboard_augmented_report.py \
  --csv data/processed/training_dataset_augmented_80.csv \
  --submission-run results/cs523-submission-replay \
  --out results/cs523-submission-replay/publication/EXECUTIVE_SUMMARY_AUGMENTED_10MHZ.md
```

The expected augmented CSV SHA-256 is `54d1e83ffac7933510c98dcedfd448dd280cc411abfcadf015382b91b425ef46`. Choose a fresh output directory for another run. The runner sets seed 42, hides CUDA, and limits OpenMP, MKL, and OpenBLAS to one thread. The individual commands and checksums are in the resulting `run_manifest.json`. The source commit identifies Git HEAD. The source-file checksums identify the actual scripts used, including local changes.

| Output | Authoritative runner | Contents |
|---|---|---|
| `augmented-reference/` | `scripts/benchmark_dashboard_augmented.py --seed 42 --include-exploratory` | Original confirmed 10 MHz evaluation, augmented training sensitivity, and exploratory folder-label test block |
| `supervised-replay/` | `scripts/diagnose_dashboard_failure_recall.py --include-exploratory` | Refit saved 20% logistic and XGBoost selections with their recorded folds and cutoffs, verify scores and predictions, and regenerate failure diagnostics |
| `cross-station/` | `scripts/benchmark_cross_station_rf.py --include-exploratory --timing-repeats 20` | Original reference parity, log + robust Isolation Forest, continuous blend, feature-family controls, imported training transfer and warm CPU scoring |
| `publication/` | `scripts/render_dashboard_augmented_report.py --submission-run …` | Executive Markdown and seven derived aggregate PNGs |
| `v2-reviewed/` | `scripts/benchmark_dashboard_v2.py` | Optional, separate 92-record three-class v2 results |

The submission run also included the separate v2 export by adding `--v2-csv ../training_dataset_v2.csv --v1-csv data/processed/training_dataset.csv` to the reproduction command. Use paths to your copies. Their checksums are in the [v2 report](V2_THREE_LEVEL_EVALUATION.md) and the [binary pilot guide](CSV_PILOT_README.md). The v1 input is used solely to reproduce the v2 label-change audit.

The reference renderer remains available via `--results` and the original augmented outputs. The submission renderer verifies report inputs against the run manifest and checks computed metrics against the saved aggregate files. Its report can be placed under `docs/` with its figures under `docs/figures/cs523-submission/` to resolve documentation links. Timing measurements are machine-dependent. Keep whole run directories local because they include per-observation predictions, split memberships and optional label audit files. [Submitted aggregate report](EXECUTIVE_SUMMARY_AUGMENTED_10MHZ.md)

## Inference artifacts and upstream sources

Saved [window model bundles](MODEL_ARTIFACTS.md) record constructor parameters, seed, threshold, class mapping, score semantics, input shape, ordered feature names, versions, payload checksum, and relevant source fingerprints. Neural bundles include training normalization. The loader checks payload and known source fingerprints and relevant model package versions where recorded. Offline predictions check shape and ordered features against the artifact. The API additionally requires the built-in window schema and extracts those features from incoming I/Q. Load joblib bundles only from trusted sources.

The native InceptionTime-style network and convolutional autoencoder are local. The legacy tsai-backed InceptionTime bundle path uses the `legacy-tsai` extra with compatible versions. Third-party runtimes come from the locked Python packages. `third_party/sources.json` and `scripts/fetch_upstream_sources.sh` pin reference source checkouts for inspection and attribution. Account for upstream licensing before redistributing their sources.
