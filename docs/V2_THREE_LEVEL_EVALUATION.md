# PSWS dashboard v2 — three-level evaluation

This guide reproduces the reviewed v2 export. The [binary v1 pilot](CSV_PILOT_STUDY.md)
and the [augmented confirmed 10 MHz benchmark](EXECUTIVE_SUMMARY_AUGMENTED_10MHZ.md)
have their own cohorts and reports. The v2 labels distinguish three usability states.

| Label | Scientific meaning | Downstream decision |
|---|---|---|
| `usable` | Usable RF observation | Accept |
| `partially-usable` | Interference/degradation, but still usable | Accept with warning |
| `not-usable` | RF observation fails usability requirements | Reject or request review |

**Do not use** the numeric `target_usable` for a three-class label: it is intentionally
blank on partially usable records. The code validates that blank and uses `label`.

Two policy families are compared: (1) direct three-class logistic regression/XGBoost;
(2) a two-stage rejection (not-usable vs both kinds of valid data), followed by a
usable-vs-partial classifier trained on valid observations. The third rejection policy
uses Isolation Forest fitted on **usable and partially usable** examples. Thus
interference by itself is not treated as failure. A majority-class model is included.

All three-class policies use fixed, declared configurations. Logistic regression and
XGBoost use training class weights.
The study uses leave-one-physical-site-out folds; it does not use outer test folds
for model tuning. Because v2 has only two stations with any truly failed data, the
original three-way v1 site-disjoint train/validation/test cannot be constructed.
These results are exploratory, *not* a fair numeric comparison against v1.

The companion `amplitude_flatness_summary.csv` records descriptive RMS, amplitude,
zero-run and related statistics. It does **not** assign failure from a low-amplitude
threshold. A flat-looking signal may reflect lack of signal, receiver gain, or capture
artifacts; independently review evidence before using automatic rejection.

## Run

Obtain the reviewed `training_dataset_v2.csv` from the project team. Run the included
script from the repository root. Supply the original binary export for the optional
label reconciliation.

```bash
uv sync --python 3.12 --locked --extra xgboost --extra dev
uv run --locked --no-sync python scripts/benchmark_dashboard_v2.py \
  --csv data/processed/training_dataset_v2.csv \
  --v1 data/processed/training_dataset.csv \
  --out results/model-evaluation/v2-three-level
```

Use the same `--site-map` as any existing physical-site alias review. No raw CSV,
per-observation predictions or machine-specific model outputs should be committed.
Save aggregate report figures under `docs/` after scientific review if appropriate.

Outputs: `model_metrics.csv`, `predictions.csv`, `splits.json`,
`dataset_profile.json`, `v1_to_v2_changed_labels.csv` (when `--v1` given),
`confusion_matrices.json`,
`amplitude_flatness_summary.csv`, `confusion_*.png`, and `report.md`.

Cautions: strong site/label confounding; 27 partially usable observations; 13 failed
observations from two stations; some not-usable examples lack most RF features.
A final independent evaluation requires failed examples from further physical sites
and independently reviewed labels. Existing FastAPI models are **binary**; do not
replace them with three-level models without explicitly versioning the API contract,
adding the new labels to response schemas, and validating downstream alerts.
