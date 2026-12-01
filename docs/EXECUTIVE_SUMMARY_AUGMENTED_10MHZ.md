# Executive summary — Augmented PSWS RF observation quality assessment

**Date:** November 30, 2026

**Purpose:** Results from the newly supplied `training_dataset_augmented_80.csv` using the existing PSWS three-level RF-quality policies, plus targeted modeling refinements.

**Repository:** [DanielLecorchick/ml-rf-quality-model](https://github.com/DanielLecorchick/ml-rf-quality-model)

**Source commit inspected:** `61f673cb2e977a575c2b48013e23a53b756c831f`

**Dataset SHA-256:** `54d1e83ffac7933510c98dcedfd448dd280cc411abfcadf015382b91b425ef46`

**Modeling code:** `scripts/benchmark_dashboard_augmented.py` (companion report-rendering script included)

## Executive decision

**Promising proof of concept, but the added training data is not yet certified for station-independent 10 MHz evaluation.** The best credible metadata-confirmed benchmark still uses the 95 reviewed 10 MHz observations from 11 physical-site groups. Its original two-stage Isolation Forest obtained **macro F1 0.638**, detected **12/13 unusable observations (92.3% recall)**, and falsely rejected **19/82 scientifically valid observations (23.2%)**.

Adding the 91 imported folder-labeled records to *training* yielded an exploratory two-stage logistic result of **macro F1 0.812; failure recall 100.0%; false rejection 1.2%** on the same 95 known-site test rows. Adding both imported data and deduplicated synthetic records yielded multiclass XGBoost **macro F1 0.781; failure recall 92.3%; false rejection 0.0%**. **Do not represent either as a verified generalization gain** until the imported station identities and frequencies are recovered. Unknown station overlap could invalidate the purported independent-site boundary.

The newly supplied CSV contains **260 rows** but not 260 independent, frequency-confirmed, human-reviewed examples. Synthetic records are training-only and never appear in scored real test sets.

## 1. Data audit and provenance

| Population | Records | Usable | Partially usable | Not usable | Test eligibility |
|---|---:|---:|---:|---:|---|
| Reviewed export (`human`) | 96 | 55 | 28 | 13 | Only 95 frequency-confirmed 10 MHz rows enter primary LOSO; one 15 MHz row excluded |
| Imported folder labels (`human-folder`) | 91 | 45 | 28 | 18 | Not eligible for verified site-held-out 10 MHz testing: site and frequency unknown |
| Artificially constructed (`synthetic`) | 73 | 0 | 24 | 49 | **Training-only**; construction labels are not independent human reviews |
| **Total** | **260** | **100** | **80** | **80** | **95** eligible for the primary known-site test |

![Label composition by source](figures/augmented-quality/01_labels_by_source.png)

*Figure 1 — Exact label counts by source.* The apparent class balance relies heavily on constructed examples, particularly **49/80 failed labels from synthetic rows**. Only 31 non-synthetic failed examples exist, with 18 of those coming from imported folders of unverified station and frequency.

![Metadata coverage](figures/augmented-quality/02_metadata_coverage.png)

*Figure 2 — Metadata completeness.* The verified 10 MHz test uses 95 reviewed rows (55 usable, 27 partially usable, 13 failed). One reviewed row is explicitly 15 MHz and excluded. The 91 imported and 73 synthetic rows (164 total) lack station and frequency. **Do not silently assume they are 10 MHz.**

### Provenance and data integrity

- **127 RF feature fields** and **27 predeclared compact candidate summaries**; 12 rows have missing values among compact candidates (192 missing compact cells). Feature selection, imputation, and scaling are done within each training partition.
- The file contains **73 synthetic rows but 65 unique synthetic feature fingerprints**; nine flatline examples have identical fingerprints and were deduplicated *for training* so they are not over-weighted as independent examples.
- **39 synthetic records are explicitly derived from imported parent recordings**, with parent IDs and source checksums. Parent/source exclusion and exact fingerprint checks were implemented; these do not replace actual station identity checks.
- Imported labels are **folder-assigned** (`human-folder`), rather than documented independent expert adjudications. All reviewer fields are blank. Source-specific labeling differences and recording provenance must be reviewed.
- Missing-feature patterns can correlate with failures. Several reviewed failed recordings have many missing feature columns. No target labels, station names, reviewer metadata, or frequency fields enter the predictors.

![RF RMS feature distributions by source](figures/augmented-quality/07_rms_amplitude_source_shift.png)

*Figure 3 — Native RMS amplitude on a log scale.* The synthetic failures include amplitude ranges not represented by the normal reviewed failures. This creates a real risk that models identify the synthetic construction process rather than real failure mechanisms. Absolute amplitude alone is not a valid failure criterion.

## 2. Evaluated models and safeguards

**Available inputs:** This CSV contains observation-level RF summaries, *not* raw Digital RF / I/Q windows. We ran the repository's existing summary-feature models—majority, logistic regression, XGBoost, and Isolation Forest, including the two-stage designs. The waveform-only CNN/InceptionTime, MultiROCKET, and convolutional autoencoder **cannot be scientifically run on this CSV alone**. Their original `(N,2,T)` I/Q input and independently reviewed window labels are not present.

**Primary evaluation:** hold out each of the 11 confirmed physical-site groups once; fit the model only on other known 10 MHz reviewed observations; aggregate exactly one held-out prediction per known 10 MHz row. Primary baseline hyperparameters and thresholds are unchanged from `benchmark_dashboard_v2.py`. All labels, test metrics, confusion matrices, and added source counts are saved as aggregate outputs; no individual laboratory records are distributed with this report.

**Exploratory sources:** additional cases append folder-labeled real recordings, deduplicated synthetic records, or unparented synthetic records **only to training in each outer known-site fold**. Exact observation-ID, parent-ID, source-checksum, and RF-fingerprint overlap exclusions are enforced. **These measures cannot rule out real-world station overlap** when the imported station field is blank. Thus these cases are sensitivity studies, not valid final proofs of new-station generalization.

**Refinement trials:** Isolation Forest 90th/95th percentiles of the anomaly scores of valid *training* rows, a robust-scaled anomaly variant, and supervised inner training-only stratified out-of-fold thresholds. The inner stratified folds are not independent physical-site validation because the 13 real failed examples come from only two sites. Parameters were not selected from outer test results, and no claims of validated deployment thresholds are made.

## 3. Results on confirmed 10 MHz, known-site holdouts

| Model | Macro F1 | Failure recall | Failure precision | False rejection | Partial F1 | Site macro F1 (mean ± SD) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| majority | 0.244 | 0.0% | 0.0% | 0.0% | 0.000 | 0.218 ± 0.117 |
| multiclass logistic | 0.441 | 0.0% | 0.0% | 0.0% | 0.542 | 0.339 ± 0.176 |
| multiclass xgboost | 0.365 | 0.0% | 0.0% | 0.0% | 0.478 | 0.257 ± 0.167 |
| two stage logistic | 0.441 | 0.0% | 0.0% | 0.0% | 0.542 | 0.339 ± 0.176 |
| two stage xgboost | 0.441 | 0.0% | 0.0% | 0.0% | 0.542 | 0.339 ± 0.176 |
| two stage isolation forest | 0.638 | 92.3% | 38.7% | 23.2% | 0.545 | 0.368 ± 0.170 |
| two stage iforest q90 | 0.550 | 38.5% | 27.8% | 15.9% | 0.500 | 0.385 ± 0.171 |
| two stage iforest q95 | 0.470 | 7.7% | 12.5% | 8.5% | 0.500 | 0.351 ± 0.177 |
| two stage iforest robust q90 | 0.550 | 38.5% | 27.8% | 15.9% | 0.500 | 0.385 ± 0.171 |
| two stage logistic oof | 0.441 | 0.0% | 0.0% | 0.0% | 0.542 | 0.339 ± 0.176 |
| two stage xgboost oof | 0.441 | 0.0% | 0.0% | 0.0% | 0.542 | 0.339 ± 0.176 |

*Macro F1 is computed on the pooled held-out predictions; site macro F1 (mean ± sample SD) describes variability across 11 heterogeneous held-out site groups. These are different aggregations, and site folds often contain only one class. All F1 scores are unitless. False rejection = fraction of the 82 genuinely usable or partially usable observations labeled `not-usable`.*

![Primary classification results](figures/augmented-quality/03_primary_model_comparison.png)

*Figure 4 — Comparison of the six pre-existing policies and five targeted refinement policies on the confirmed 10 MHz holdouts.* Supervised models still have 0% failed-observation recall without imported training data. The original Isolation Forest remains the strongest overall verified-reference policy by pooled macro F1.

### Main confusion matrix and station errors

**Reference two-stage Isolation Forest confusion matrix** (rows = actual, columns = predicted, in order usable / partial / not usable):

```text
[[42  5  8]
 [ 4 12 11]
 [ 1  0 12]]
```

It correctly detects **12 of 13** true failed observations and incorrectly rejects **19 of 82 valid** observations. Recall and false-rejection trade off sharply as anomaly cutoffs change.

![Per-site error distribution](figures/augmented-quality/06_reference_errors_by_station.png)

*Figure 5 — Where the reference Isolation Forest fails.* The model incorrectly rejects **all eight WI6P observations**. This points to domain or station-specific shift. The chart also exposes the distribution of errors among the other groups, including the one missed KD1LE failure.

### Refinement outcome

- Training-only quantile cutoffs reduced valid false rejection from **23.2%** to **15.9%** (q90) or **8.5%** (q95), but failure recall fell from **92.3%** to **38.5%** or **7.7%** respectively. These changes were **not a net improvement**.
- Robust scaling at q90 produced the same measured pooled performance as the ordinary q90 variant in this run.
- Supervised threshold selection from training-only, row-stratified out-of-fold predictions **did not rescue the 0% failure recall** in the verified-reference evaluation. With failures concentrated in two physical sites, a reliable separate failure-site tuning fold is not presently available.

## 4. Exploratory results using newly imported and synthetic training data

**Same 95 confirmed 10 MHz held-out test records for each scenario.** The added training sources have unknown station and/or frequency, and their possible overlap with test sites has not been excluded.

| Extra training data | Model | Macro F1 | Failure recall | False rejection | Partial F1 |
|---|---|---:|---:|---:|---:|
| 91 imported folder-labeled | multiclass xgboost | 0.720 | 69.2% | 0.0% | 0.545 |
| 91 imported folder-labeled | two stage logistic | 0.812 | 100.0% | 1.2% | 0.640 |
| 91 imported folder-labeled | two stage isolation forest | 0.515 | 30.8% | 11.0% | 0.455 |
| 91 imported + 65 unique synthetic | multiclass xgboost | 0.781 | 92.3% | 0.0% | 0.582 |
| 91 imported + 65 unique synthetic | two stage logistic | 0.758 | 76.9% | 0.0% | 0.553 |
| 91 imported + 65 unique synthetic | two stage isolation forest | 0.569 | 30.8% | 4.9% | 0.524 |
| 31 unique unparented synthetic | multiclass xgboost | 0.443 | 23.1% | 4.9% | 0.385 |
| 31 unique unparented synthetic | two stage logistic | 0.575 | 23.1% | 0.0% | 0.571 |
| 31 unique unparented synthetic | two stage isolation forest | 0.638 | 92.3% | 23.2% | 0.545 |

![Failure detection and rejection tradeoff](figures/augmented-quality/04_failure_recall_vs_false_rejection.png)

*Figure 6 — Failure recall versus false rejection across selected policies. Comparison occurs on the same 95 known-site records, but the added-record scenarios may contain unknown physical-site overlap and are not accepted independent-site validations.*

![Three confusion matrices](figures/augmented-quality/05_three_confusion_matrices.png)

*Figure 7 — Confusion matrices for the reference Isolation Forest, imported-trained logistic model, and imported-plus-synthetic-trained XGBoost. All correspond to the same 95 true 10 MHz records; the two augmented conditions are provisional.* The imported-only logistic model detected **13/13 failures and rejected 1/82 valid** observations. The combined-data XGBoost detected **12/13 failures and rejected 0/82 valid** observations. These attractive numbers make provenance recovery a high priority; they do **not** justify a claim of production readiness.

### Reverse, cross-source stress test (not an external frequency-verified test)

As an additional sensitivity check, models fitted on all 95 confirmed 10 MHz observations scored the **91 folder-labeled imported observations as a single held-out source block**. Their station IDs and frequencies remain unknown, and the labels originate from folder membership; these are **cross-source diagnostics, not a substitute for site-held-out or prospective testing**.

| Model | Macro F1 | Failure recall | Failure precision | False rejection | Partial F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| multiclass xgboost | 0.795 | 88.9% | 94.1% | 1.4% | 0.679 |
| two stage logistic | 0.697 | 33.3% | 100.0% | 0.0% | 0.787 |
| two stage logistic oof | 0.697 | 33.3% | 100.0% | 0.0% | 0.787 |
| two stage isolation forest | 0.673 | 44.4% | 53.3% | 9.6% | 0.731 |
| two stage iforest q90 | 0.613 | 22.2% | 44.4% | 6.8% | 0.764 |

![Cross-source imported block performance](figures/augmented-quality/08_imported_source_block.png)

*Figure 8 — Performance on the imported folder-labeled source block.* Strong or weak performance here cannot establish behavior at an independent 10 MHz station because station and frequency provenance is incomplete.

## 5. Interpretation and recommendations

1. **Request lab metadata first:** obtain station ID, channel frequency, capture timestamp/source archive, and physical-site grouping for all 91 imported recordings. Confirm which are genuinely 10 MHz before re-running the primary benchmark. This is the highest-value action for scientific credibility.
2. **Keep synthetic strictly training-only:** the 73 construction-labeled examples are useful stress tests but may encode unrealistically extreme signal amplitudes. Group all 39 parent-derived examples with their original recordings and deduplicate identical feature fingerprints; never score synthetic rows as an independent real-data test.
3. **Retain the reference as the defensible result:** 0.638 macro F1, 92.3% failure recall, 23.2% false rejection on 95 verified 10 MHz known-site holdouts. It is exploratory because failure cases occupy only two physical sites.
4. **Do not replace the API contract yet:** the repository's current FastAPI feature endpoint serves binary artifacts, and the three-class policies in this study are evaluators, **not serialized, tested three-class API bundles**. Version the response schema and station alert semantics only after provenance and threshold validation.
5. **Investigate WI6P and the missingness signal:** all eight WI6P rows were falsely rejected in the reference. Review receiver gain, station calibration, and spectral/continuity features before concluding that low amplitude or interference alone causes failure.
6. **Validate future refinements against new real stations:** when the lab storage migration makes more records available, collect failed cases from multiple independent sites. Reserve a genuinely untouched site/date test set for the final model selection.

## 6. Reproducibility and delivery

**Source dataset:** `training_dataset_augmented_80.csv` (SHA-256 above). Never commit the laboratory CSV, individual observation predictions, station-source paths, or derivative private I/Q data. The generated executive summary and aggregate plots are safe to review before committing.

```bash
# Existing repository with Python 3.12, uv, and its committed lockfile
uv sync --python 3.12 --locked --extra xgboost --extra dev
uv run --locked --extra xgboost python scripts/benchmark_dashboard_augmented.py \
  --csv data/processed/training_dataset_augmented_80.csv \
  --out results/augmented-10mhz --include-exploratory
uv run --locked --extra xgboost python scripts/render_dashboard_augmented_report.py \
  --csv data/processed/training_dataset_augmented_80.csv \
  --results results/augmented-10mhz \
  --out docs/EXECUTIVE_SUMMARY_AUGMENTED_10MHZ.md
uv run --locked --extra xgboost --extra dev python -m pytest -q
uv run --locked --extra xgboost --extra dev ruff check .
```

**Files:** `results/augmented-10mhz/model_metrics.csv`, `per_site_metrics.csv`, `source_block_metrics.csv`, `thresholds_and_train_counts.csv`, `aggregate_confusion_matrices.json`, `source_block_confusions.json`, and `dataset_audit.json`. `docs/EXECUTIVE_SUMMARY_AUGMENTED_10MHZ.md` links the eight aggregate figures in `docs/figures/augmented-quality/`. Outputs in `results/` should stay Git-ignored.

**Execution environment:** The benchmark was rerun using Python **3.12.15**, NumPy **2.3.5**, pandas **3.0.6**, scikit-learn **1.7.2**, and XGBoost **3.4.1**. No GPU, raw I/Q, production API, distributed cluster, or lab Vector integration was executed in this study.

**Repository delivery:** This evaluation is prepared for publication with its source code, tests, executive summary, and aggregate figures. The underlying laboratory dataset and detailed evaluation results remain local and Git-ignored.
