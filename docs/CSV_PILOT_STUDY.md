# PSWS RF observation quality — preliminary tabular pilot

**Study scope:** 63 labeled station-day observations, 14 stations / 12 grouped sites.
**Important:** This is a small, selected and partially AI-reviewed dataset. Scores are exploratory; the results are not a production-ready estimate for the PSWS network.

## Data and methodology
- Original CSV SHA-256: `bab5e32406813fa6154e6b0aa050409f6ce243e3881cfd2154e591e8dc208a67`.
- 127 preaggregated RF features, 105 nonconstant; 24 compact mean/worst features used by all tabular models.
- Internal label is `poor=1` (`target_usable=0`). No station/ID/date/label/reviewer/notes used as model inputs.
- All KD1LE frequency nodes kept in the same site group. Random seed and exact IDs of train/validation/test stored in `splits.json`.
- Twenty prespecified seeds (or supplied count); 3-way held-out-site splits require both classes in each partition. No test-based threshold tuning.
- Dummy majority (reference), balanced logistic (simple supervised), XGBoost (nonlinear supervised), and Isolation Forest (normal-only training) compared.
- Raw-I/Q time-series models cannot be honestly fitted from aggregated CSV statistics. They require matched raw recordings and the existing NPZ path.

## Research question RQ1: Can quality be learned?
Observed held-out-site metrics (mean ± between-split standard deviation; *not* independent confidence intervals):

| Model | Poor-quality F1 | Average precision | Poor-quality recall | Balanced accuracy | Mean fit seconds |
|---|---:|---:|---:|---:|---:|
| majority | 0.146 ± 0.253 | 0.527 | 0.300 | 0.500 | 0.000 |
| logistic | 0.445 ± 0.267 | 0.625 | 0.583 | 0.468 | 0.048 |
| xgboost | 0.427 ± 0.258 | 0.646 | 0.515 | 0.511 | 0.062 |
| isolation_forest | 0.548 ± 0.266 | 0.667 | 0.686 | 0.542 | 0.195 |

![Held-out-site F1](station_holdout_f1.png)
The differences above are preliminary. Multiple seeds change which sites are held out and do not prove future-station generalization.

## Additional chronological check (site overlap allowed)
Train Oct 1–3; validation Oct 4; test Oct 5–6. Different from held-out-site evaluation; tests within-station future dates.

| Model | Poor-quality F1 | Average precision | Balanced accuracy | Test observations |
|---|---:|---:|---:|---:|
| majority | 0.000 | 0.667 | 0.500 | 12 |
| logistic | 0.615 | 0.824 | 0.625 | 12 |
| xgboost | 0.714 | 0.890 | 0.688 | 12 |
| isolation_forest | 0.889 | 0.975 | 0.750 | 12 |

## RQ3: most predictive numerical features
XGBoost training-set-derived feature importance (averaged over held-out-site splits). Rankings are **not causal** and can be unstable with highly correlated features.

![Feature importance](xgboost_importance.png)

## RQ5: labeled data and provenance
- Usable: 34; not usable: 29.
- Assistant-review labels: 9/9 usable. This non-random source imbalance is a known limitation and should be human-reviewed for the final test set.
- Most KD1LE node observations are poor across repeated dates; identity was excluded from model inputs and its nodes grouped in held-out evaluation.

![Label sources](label_sources.png)

## RQ2/RQ4: API, scalability, alerts
- Current ml-rf-quality-model repository provides saved-model FastAPI and local SQLite station alerts. A live Vector contract is not yet verified.
- This pilot measures training latency, not Dask throughput or online request latency. Those require a separate benchmark and real input windows.

## Caveats and next experiments
1. Obtain raw Digital RF/HDF5 for these exact observation IDs and create I/Q windows, then train native InceptionTime, MultiROCKET and the convolutional autoencoder.
2. Human-audit the assistant-review positives and establish a separately reviewed test set from new dates/sites.
3. Compare with a reduced-feature ablation, and check labels against acquisition gaps and instrument calibration.
4. Compare test-set results by station and defect type; collect many more representative stations and dates.
5. Benchmark Dask scaling and FastAPI latency using real waveforms before any operational alerting.

**Do not use these pilot results as definitive scientific evidence or quote them without their small-data and provenance caveats.**

## Sensitivity analyses: reviewer provenance and frequency

The following mean held-out-site F1 values were computed with the same 20-seed
protocol. They are **not** statistical confidence intervals; the resulting test
folds are small and correlated across repeated random splits.

| Evaluation population | Rows | Isolation Forest F1 | XGBoost F1 | Logistic F1 |
|---|---:|---:|---:|---:|
| All reviewed records | 63 | 0.548 | 0.427 | 0.445 |
| Excluding 9 assistant-review records | 54 | 0.602 | 0.511 | 0.407 |
| 10 MHz observations only | 48 | 0.509 | 0.191 | 0.262 |

Important confounder: the original data contains **5/5 nonusable 5 MHz**
records and **10/10 nonusable 15 MHz** records; 10 MHz has 14 nonusable and
34 usable. The input feature vectors exclude the `frequency` metadata, but
features can still encode frequency/site-specific differences.
This means the held-out-site generalization is not yet robust, and class
differences might reflect this particular sample's coverage rather than general
receiver data quality. A frequency-controlled evaluation is required.

## Unanswered items from the original proposal

- **RQ1:** The dataset permits preliminary tabular modeling, but performance
  on new sites is variable and cannot establish reliable generalization.
- **RQ2:** The existing prediction API and model artifacts need actual
  end-to-end latency and reproducibility evaluation for these observation IDs.
- **RQ3:** The reported feature ranking is exploratory and can change with
  grouping, feature family selection, and reviewer labels.
- **RQ4:** Station alerting exists locally, but the actual Vector API has not
  been validated or used.
- **RQ5:** A useful pilot dataset now exists, but 9 reviews are assistant-sourced,
  16 are human-retained, and the labels are highly structured by station/frequency.
  Expert second-review and additional station-day diversity are the priorities.

## Follow-up requirements to evaluate all five models fairly

The CNN, MultiROCKET, and convolutional autoencoder consume fixed-length raw
I/Q arrays `(n_windows, 2, n_samples)`. This CSV contains per-*observation*
aggregated metrics and no raw waveforms; it cannot be transformed into a truthful
raw-window benchmark. Obtain the Digital RF/HDF5 recordings matching the
`observation_id` values, and define how the observation-level labels propagate
to windows (possibly weak labels, not automatic truth for each window).
