# Evaluation protocols

Report the prediction unit, target definition, and split protocol with every result. The dashboard studies classify whole recordings from exported RF summaries. The `rf-quality train` workflow below evaluates fixed-length windows from a `WindowDataset` NPZ.

## Observation evaluation

- The [binary v1 pilot](CSV_PILOT_README.md) preserves grouped site splits and a separate calendar holdout. Its validation thresholds and exported bundles use binary poor-quality labels.
- The [reviewed v2 benchmark](V2_THREE_LEVEL_EVALUATION.md) evaluates three labels with fixed policies and physical-site holdouts.
- The [augmented 10 MHz reference](EXECUTIVE_SUMMARY_AUGMENTED_10MHZ.md) uses 95 confirmed recordings across 11 physical-site groups. Imported and synthetic training sensitivity has separate provenance. The [optimization study](OBSERVATION_MODEL_OPTIMIZATION.md) selects settings only inside each outer training partition and documents the two failure-site limitation.

## Window partitions

- `--split-mode station` (default) keeps each NPZ station ID in one partition. Canonicalize station IDs for co-located channels and station aliases before building the final training set.
- `--split-mode time` partitions earlier, middle, and later labeled windows independently within each station. It requires window-start timestamps. Use `--embargo-seconds` at least as large as the window duration for overlapping windows, and longer when nearby windows or labels are correlated. For strong observation-level independence, keep related windows from one source observation on the same side of each cut when preparing the dataset.
- Each partition must include both classes. The test and validation fractions default to 0.2 each. Unknown labels (`-1`) are excluded. The split manifest records seed, row IDs, station IDs, and class counts. Repeated seeds share windows and stations, so between-split variation is descriptive.

## Model search and metrics

For each model, every configuration in `--grid-file configs/example_grid.json` is fitted on training. Validation chooses the configuration and threshold. The default objective is poor-class F1. Within a trial, tied thresholds are resolved by poor-class precision. Across trials, validation average precision breaks objective ties. The winner is scored on test. Other objectives are `balanced_accuracy` and `recall_at_precision` with `--min-precision`. Failure to achieve the required precision raises an error.

Poor quality is the positive class. The outputs include precision, recall, F1, accuracy, balanced accuracy, average precision (AP), ROC AUC, and a confusion matrix. Precision, recall, and F1 use the selected cutoff. AP uses the ranking of continuous scores. Balanced accuracy averages per-class recall. Compare AP alongside the prevalence of poor observations and report class support. XGBoost and InceptionTime use training class weights, and MultiROCKET uses a balanced logistic head by default. Isolation Forest and the autoencoder fit acceptable training windows only. Anomaly scores and uncalibrated classifier outputs should be interpreted using their validation threshold and score semantics.

```bash
rf-quality train --data data/processed/psws_labeled.npz --models all --strict \
  --split-mode station --grid-file configs/example_grid.json --seeds 42 43 \
  --out results/psws-windows
```

## Outputs and diagnostics

- Run-level `summary.csv`, `summary.json`, `aggregate.json`, `comparison.md`, `model_comparison.png`, and `run_provenance.json` from the CLI.
- Each seed has `split.json`. Each trained model has `trials.json`, `metrics.json`, `test_predictions.csv`, confusion and precision-recall plots, and a model bundle unless disabled. Tree feature importance is emitted where available. `predict_ms_per_window` is model scoring time divided by the test window count.
- Per-model `station_metrics.csv` contains held-out window counts, scores, precision, recall, F1, accuracy, and confusion counts by station. Use support and confusion counts for small or single-class stations. These diagnostics evaluate window classification and leave station-level event detection for an incident-labeled study.

See [verification](VERIFICATION.md) for synthetic harness checks. Scientific evaluation requires reviewed PSWS observations, independently sampled sites and dates, and matched raw data.
