# Benchmark dashboard CSV (observation-level RF features)

This study uses the supplied 63-observation CSV and a separate runner. It is deliberately not
part of `rf-quality train`, because that command expects fixed-length I/Q windows in an NPZ
whereas the dashboard CSV contains only aggregated feature statistics.

## How to reproduce

Save the CSV as `data/processed/training_dataset.csv`, outside Git tracking, and run from the
ML project root with its committed lockfile:

```bash
uv run --locked --extra xgboost python scripts/benchmark_dashboard_csv.py \
  --csv data/processed/training_dataset.csv \
  --out results/dashboard-csv-pilot --seeds 20
```

All predictors use only `feature__` numeric columns. Labels, reviewers, provenance,
station, date, frequency, analysis status and free-text notes are excluded.
The three KD1LE nodes are grouped as one site to avoid a known cross-frequency leak.
The code generates split manifests, model comparison CSVs, per-split scores, chronological
holdout estimates, a feature-importance table, figures, and research_report.md.

The CSV contains only per-observation summaries; it **does not** supply enough
information for honest InceptionTime, MultiROCKET, or CNN autoencoder training. Those
require matching raw Digital RF/HDF5 files, and observation-level usability labels
are not necessarily valid labels for every constituent I/Q window.

Data and label provenance should be reviewed by project teammates before publication.
No trained model is recommended for operational station notification on this dataset.
See `docs/CSV_PILOT_STUDY.md` for exploratory numbers and limitations.
