# Scalable Machine Learning for RF Observation Quality Assessment

**University of Alabama · CS523 final project · Executive summary**

The project evaluates whether compact RF measurements can distinguish usable, partially usable and failed observations across receiving stations. On the 95 confirmed 10 MHz recordings, the continuous anomaly blend had the strongest observed result among the confirmed-only policies evaluated here. It caught **13/13** failures and falsely rejected **14/82** valid recordings. The cohort has been studied repeatedly and all failures came from two physical sites. Keep the original two-stage Isolation Forest as the research reference and evaluate the blend prospectively on new sites.

## 1. Dataset and validity

| Source | Total | Usable | Partially usable | Not usable |
|---|---:|---:|---:|---:|
| Reviewed | 96 | 55 | 28 | 13 |
| Folder-labeled imports | 91 | 45 | 28 | 18 |
| Synthetic | 73 | 0 | 24 | 49 |

![Observation counts by provenance and class](figures/cs523-submission/dataset_composition.png)

The confirmed real-data benchmark consists of **95 reviewed, frequency-confirmed 10 MHz recordings across 11 physical sites**. It contains 55 usable, 27 partially usable and 13 not usable recordings. One reviewed 15 MHz observation is outside the benchmark. Folder labels describe the imported data's categories. The 91 imports have no verified site or frequency metadata. The 73 synthetic rows include 65 distinct feature fingerprints and 39 records with known imported parents.

The runners validate class labels and provenance, use an allowlist of compact RF summaries, and screen feature columns and fit preprocessing within training partitions. Median imputation where applicable, log scales and robust scaling are learned in the fit. Known observation IDs, declared hashes and RF fingerprints are checked across relevant holdouts. Synthetic training additions preserve parent separation, exclude unmatched parent-dependent samples where required by the protocol, and are deduplicated for the historical comparisons. Synthetic rows never enter real-data testing. [Data and label provenance](../data/README.md) · [Optimization protocol](OBSERVATION_MODEL_OPTIMIZATION.md)

## 2. Evaluation methodology

The outer evaluation holds out each physical site in turn, including the co-located KD1LE nodes as one group. Each confirmed observation contributes one held-out prediction per model. The common confirmed-only second stage is a balanced logistic classifier for usable versus partially usable, fitted on valid training rows. The original first-stage forest learns from both valid classes and uses its original decision boundary. The two new anomaly policies use a 20% false rejection budget in pooled **inner held-out valid-site scores**. This is a calibration target, and the outer site rejection rate can exceed it. Each fold's thresholds and weights are fitted without outer labels. Failure metrics use not usable as positive. False rejection divides valid recordings predicted not usable by all 82 valid recordings. Zero predicted positives receive zero precision.

The separate historical three-class v2 export had 92 rows and 12 physical-site groups. Its two-stage Isolation Forest had macro F1 0.572 and failure recall 84.6%. The historical export has its own cohort and split manifest. [Historical v2 report](V2_THREE_LEVEL_EVALUATION.md)

## 3. Confirmed 10 MHz results

| Policy | Failure recall | Failure precision | Failure F2 | False rejection | Macro F1 | Partial F1 |
|---|---:|---:|---:|---:|---:|---:|
| Original Isolation Forest | 12/13 | 0.387 | 0.723 | 19/82 (23.2%) | 0.638 | 0.545 |
| Log + robust Isolation Forest | 12/13 | 0.444 | 0.759 | 15/82 (18.3%) | 0.651 | 0.533 |
| Continuous anomaly blend | 13/13 | 0.481 | 0.823 | 14/82 (17.1%) | 0.673 | 0.553 |

![Macro F1 and the failure-detection versus false-rejection comparison](figures/cs523-submission/model_comparison.png)

The left panel compares macro F1 over all three classes. The right panel shows counts on the same 95 held-out recordings. An improvement on these observations does not estimate change on new failure sites.

| Policy | Class | Precision | Recall | F1 |
|---|---|---:|---:|---:|
| Original Isolation Forest | Usable | 0.894 | 0.764 | 0.824 |
| Original Isolation Forest | Partially usable | 0.706 | 0.444 | 0.545 |
| Original Isolation Forest | Not usable | 0.387 | 0.923 | 0.545 |
| Log + robust Isolation Forest | Usable | 0.860 | 0.782 | 0.819 |
| Log + robust Isolation Forest | Partially usable | 0.667 | 0.444 | 0.533 |
| Log + robust Isolation Forest | Not usable | 0.444 | 0.923 | 0.600 |
| Continuous anomaly blend | Usable | 0.875 | 0.764 | 0.816 |
| Continuous anomaly blend | Partially usable | 0.650 | 0.481 | 0.553 |
| Continuous anomaly blend | Not usable | 0.481 | 1.000 | 0.650 |

**Confusion counts.** Each triple follows predicted usable, partially usable, then not usable.

| Policy | True usable | True partially usable | True not usable |
|---|---|---|---|
| Original Isolation Forest | 42 · 5 · 8 | 4 · 12 · 11 | 1 · 0 · 12 |
| Log + robust Isolation Forest | 43 · 6 · 6 | 6 · 12 · 9 | 1 · 0 · 12 |
| Continuous anomaly blend | 42 · 7 · 6 | 6 · 13 · 8 | 0 · 0 · 13 |

![Confusion matrices for the original Isolation Forest, log and robust Isolation Forest, and continuous blend](figures/cs523-submission/confusion_matrices.png)

### Optimization and controls

| Policy | Failure recall | Failure precision | Failure F2 | False rejection | Macro F1 | Partial F1 |
|---|---:|---:|---:|---:|---:|---:|
| Raw score, calibrated cutoff | 12/13 | 0.400 | 0.732 | 18/82 (22.0%) | 0.639 | 0.512 |
| Log + bounded Isolation Forest | 7/13 | 0.368 | 0.493 | 12/82 (14.6%) | 0.579 | 0.500 |
| Signal integrity alone | 5/13 | 0.238 | 0.342 | 16/82 (19.5%) | 0.514 | 0.476 |
| Native level alone | 10/13 | 0.455 | 0.676 | 12/82 (14.6%) | 0.658 | 0.582 |

Earlier 20% valid-only Isolation Forest calibration saved one false rejection and decreased partial-class F1 from 0.545 to 0.512. The historical supervised and hybrid selections did not recover a confirmed failure. The final run preserves those archived results and replays the locked 20% supervised selections without repeating the search.

The log + robust forest uses training-fitted log transforms for heavy-tailed, nonnegative measures, median imputation and IQR scaling. It changes within-site score order in seven of 11 folds, retains the original 12 detections, and reduces false rejection by four. The continuous blend separately models native level and signal integrity. It aligns component scores with valid training medians and IQRs, downweights the family with larger score drift across valid inner held-out sites, and calibrates the weighted score on those inner valid holdouts. Its score order changes in nine folds. At N5BRG, the original and blend both rank failures above valid recordings, but the blend rejects more valid recordings at its fitted operating point. KD1LE has no within-site valid comparator. [Cross-station study and ranking analysis](CROSS_STATION_GENERALIZATION.md)

<details>
<summary>Original augmented confirmed-only controls</summary>

| Policy | Failure recall | Failure precision | Failure F2 | False rejection | Macro F1 | Partial F1 |
|---|---:|---:|---:|---:|---:|---:|
| Majority class | 0/13 | 0.000 | 0.000 | 0/82 (0.0%) | 0.244 | 0.000 |
| Multiclass logistic | 0/13 | 0.000 | 0.000 | 0/82 (0.0%) | 0.441 | 0.542 |
| Multiclass XGBoost | 0/13 | 0.000 | 0.000 | 0/82 (0.0%) | 0.365 | 0.478 |
| Two-stage logistic | 0/13 | 0.000 | 0.000 | 0/82 (0.0%) | 0.441 | 0.542 |
| Two-stage XGBoost | 0/13 | 0.000 | 0.000 | 0/82 (0.0%) | 0.441 | 0.542 |
| In-fit Isolation Forest q90 | 5/13 | 0.278 | 0.357 | 13/82 (15.9%) | 0.550 | 0.500 |
| In-fit Isolation Forest q95 | 1/13 | 0.125 | 0.083 | 7/82 (8.5%) | 0.470 | 0.500 |
| In-fit Isolation Forest robust q90 | 5/13 | 0.278 | 0.357 | 13/82 (15.9%) | 0.550 | 0.500 |
| OOF-calibrated logistic | 0/13 | 0.000 | 0.000 | 0/82 (0.0%) | 0.441 | 0.542 |
| OOF-calibrated XGBoost | 0/13 | 0.000 | 0.000 | 0/82 (0.0%) | 0.441 | 0.542 |

</details>

### Supervised failure recall

| Policy | Failure recall | Failure precision | Failure F2 | False rejection | Macro F1 | Partial F1 |
|---|---:|---:|---:|---:|---:|---:|
| Tuned logistic | 0/13 | 0.000 | 0.000 | 5/82 (6.1%) | 0.423 | 0.542 |
| Tuned XGBoost | 0/13 | 0.000 | 0.000 | 1/82 (1.2%) | 0.437 | 0.542 |
| Logistic, valid-only cutoff | 0/13 | 0.000 | 0.000 | 16/82 (19.5%) | 0.381 | 0.526 |
| Bounded logistic, valid-only cutoff | 0/13 | 0.000 | 0.000 | 16/82 (19.5%) | 0.381 | 0.526 |
| XGBoost, valid-only cutoff | 0/13 | 0.000 | 0.000 | 8/82 (9.8%) | 0.437 | 0.561 |

The confirmed-only logistic and XGBoost fits learned patterns at the only failure site available when the other failure site was held out. Their inner failure scores were high. At KD1LE, held-out tuned scores were at most 0.026 for logistic and about 0.040 for XGBoost. At N5BRG, logistic ranked every failure below every valid observation. XGBoost ranked them below or tied with valid observations. The logistic score extrapolated to near-flat recordings with day-long zero runs and underflowed to zero. Training-only cutoff and clipping checks still caught zero confirmed failures. The replay verified class orientation, feature screening, saved cutoffs and decisions. These results chiefly reflect a failure-pattern transfer problem across the two observed sites. [Supervised diagnosis and score distributions](SUPERVISED_FAILURE_RECALL.md)

### Physical sites

| Physical site | Actual valid / failed | Original false / caught | Log + robust false / caught | Blend false / caught |
|---|---:|---:|---:|---:|
| AA6BD | 10 / 0 | 1 / 0 | 1 / 0 | 0 / 0 |
| AB1XB Node 33 DRF | 10 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| KB1HFT Node S000043 (DRF) | 10 / 0 | 3 / 0 | 2 / 0 | 1 / 0 |
| KC4LE_G1_Node60_DRF | 10 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| KD1LE (co-located nodes) | 0 / 9 | 0 / 8 | 0 / 8 | 0 / 9 |
| KE9SA Grape DRF S48 | 7 / 0 | 1 / 0 | 1 / 0 | 0 / 0 |
| N5BRG-Grape1 | 4 / 4 | 1 / 4 | 1 / 4 | 3 / 4 |
| N6RFM/5 | 5 / 0 | 1 / 0 | 1 / 0 | 1 / 0 |
| W7LUX | 9 / 0 | 1 / 0 | 1 / 0 | 1 / 0 |
| WA9TKK | 9 / 0 | 3 / 0 | 3 / 0 | 2 / 0 |
| WI6P GRAPE1_DRF | 8 / 0 | 8 / 0 | 5 / 0 | 6 / 0 |

Each result cell gives false rejections among the site's valid recordings and detections among its failures. WI6P contained eight valid observations. False rejections were eight for the original, five for log + robust and six for the blend. The blend recovered one KD1LE failure and raised false rejection at N5BRG from one to three of four valid observations.

![Per-site false rejections, with valid denominators shown](figures/cs523-submission/site_false_rejections.png)

![False rejections among eight valid WI6P records](figures/cs523-submission/wi6p_comparison.png)

![Failure detections for KD1LE and N5BRG by anomaly approach](figures/cs523-submission/failure_site_detection.png)

### Inference timing

| Policy | Median site p50 (ms) | Median site p95 (ms) |
|---|---:|---:|
| Original Isolation Forest | 1.85 | 1.91 |
| Log + robust Isolation Forest | 2.93 | 3.02 |
| Continuous anomaly blend | 5.15 | 5.27 |

Timing used 20 warm repeats for each of 11 site batches (5–10 observations). Values are medians of per-site latency percentiles on this CPU run. They include the fitted first-stage transforms and forest scores, plus score combination for the blend. They exclude RF feature extraction, bandwidth ratio creation, fitting, calibration, the second stage, and API serving.

## 4. Exploratory imported and synthetic training

| Policy | Failure recall | Failure precision | Failure F2 | False rejection | Macro F1 | Partial F1 |
|---|---:|---:|---:|---:|---:|---:|
| Fixed logistic, confirmed only | 0/13 | 0.000 | 0.000 | 0/82 (0.0%) | 0.441 | 0.542 |
| Fixed logistic + valid imports | 0/13 | 0.000 | 0.000 | 0/82 (0.0%) | 0.441 | 0.542 |
| Fixed logistic + failure imports | 13/13 | 0.765 | 0.942 | 4/82 (4.9%) | 0.759 | 0.615 |
| Fixed logistic + all imports | 13/13 | 0.929 | 0.985 | 1/82 (1.2%) | 0.796 | 0.615 |
| Tuned logistic + imports | 12/13 | 1.000 | 0.938 | 0/82 (0.0%) | 0.795 | 0.604 |
| Tuned XGBoost + imports | 9/13 | 1.000 | 0.738 | 0/82 (0.0%) | 0.737 | 0.571 |

Fixed logistic uses the same 0.5 stage-one cutoff and confirmed-trained second stage in all four source conditions. Failure detection improves when imports contain examples labeled as failures. Valid imports alone leave failure recall at zero. The fixed and tuned import experiments have distinct fitting and calibration protocols. Imported failure examples include low native level and shorter zero runs than the day-long N5BRG failures. At N5BRG, adding imported failures changed the fixed logistic score ordering from every held-out failure below the valid examples to every failure above them.

![Failure detections and false rejections for training-source contrasts](figures/cs523-submission/imported_training.png)

All 91 imports have distinct declared source hashes, but their station and frequency cannot be verified from available metadata or hashes. Exact ID and fingerprint checks do not establish independent sites. Report these results as exploratory training-transfer evidence on the confirmed holdouts. [Source coverage and provenance audit](CROSS_STATION_GENERALIZATION.md#local-provenance-audit)

The separate reverse source-block experiment tests on all 91 folder-labeled imports. Multiclass XGBoost achieved macro F1 0.795 and failure recall 88.9% against the folder categories. The reference runner saves this comparison separately in `source_block_metrics.csv`.

<details>
<summary>Historical augmented training runs, also exploratory</summary>

These variants refit on the indicated added training source and test on the same 95 reviewed recordings. Their protocols differ from the fixed-cutoff source contrasts above.

| Policy | Failure recall | Failure precision | Failure F2 | False rejection | Macro F1 | Partial F1 |
|---|---:|---:|---:|---:|---:|---:|
| Imports / multiclass XGBoost | 9/13 | 1.000 | 0.738 | 0/82 (0.0%) | 0.720 | 0.545 |
| Imports / two-stage logistic | 13/13 | 0.929 | 0.985 | 1/82 (1.2%) | 0.812 | 0.640 |
| Imports / two-stage Isolation Forest | 4/13 | 0.308 | 0.308 | 9/82 (11.0%) | 0.515 | 0.455 |
| Imports + synthetic / multiclass XGBoost | 12/13 | 1.000 | 0.938 | 0/82 (0.0%) | 0.781 | 0.582 |
| Imports + synthetic / two-stage logistic | 10/13 | 1.000 | 0.806 | 0/82 (0.0%) | 0.758 | 0.553 |
| Imports + synthetic / two-stage Isolation Forest | 4/13 | 0.500 | 0.333 | 4/82 (4.9%) | 0.569 | 0.524 |
| Unparented synthetic / multiclass XGBoost | 3/13 | 0.429 | 0.254 | 4/82 (4.9%) | 0.443 | 0.385 |
| Unparented synthetic / two-stage logistic | 3/13 | 1.000 | 0.273 | 0/82 (0.0%) | 0.575 | 0.571 |
| Unparented synthetic / two-stage Isolation Forest | 12/13 | 0.387 | 0.723 | 19/82 (23.2%) | 0.638 | 0.545 |

</details>

## 5. Conclusion and threats to validity

The original Isolation Forest remains the archived reference. The continuous blend produced the strongest confirmed-only trade-off observed in this study, with one more failure detected and five fewer false rejections. Its 13/13 recall represents nine failures at KD1LE and four at N5BRG on a cohort that informed the research questions. Eleven overall sites cannot compensate for only two independent failure-site groups. Receiver gain, acquisition conditions and missing measurements can differ by site. Establish a prospective validation cohort with additional failure sites, record receiver and acquisition context, verify the import metadata crosswalk, and lock the candidate and acceptance criteria before scoring it.

The feature-based three-class evaluator is an offline research workflow. The raw Digital RF/I/Q window models are a separate workflow. The current FastAPI feature endpoint serves binary inference, and the station alert demonstration is local and simulated. [Local API](LOCAL_API.md) · [Raw ingestion](PSWS_INGESTION.md)

## 6. Reproducibility and delivery

The run used seed **42**, Python **3.12.3**, and **numpy 2.3.5, pandas 3.0.6, scipy 1.17.1, scikit-learn 1.7.2, xgboost 3.4.1, matplotlib 3.11.2, joblib 1.6.0, threadpoolctl 3.8.0** on Linux x86_64. The Git HEAD was `1bc5cabbfbc24738eb1a912d468ed146986aa7ee`. The run used the local checkout and its uncommitted research code. `run_manifest.json` records the actual source, lockfile, dataset, saved tuning input and output checksums, and the commands for each run. The augmented CSV SHA-256 is `54d1e83ffac7933510c98dcedfd448dd280cc411abfcadf015382b91b425ef46`.

From the repository root, with the lab dataset and archived tuned-study artifacts available:

```bash
uv lock --check
uv sync --locked --python 3.12 --extra all --extra dev
uv run --locked --no-sync python scripts/reproduce_cs523_submission.py \
  --csv data/processed/training_dataset_augmented_80.csv \
  --prior-study results/model-optimization/augmented-tuning-10mhz \
  --out results/cs523-submission-replay
uv run --locked --no-sync python scripts/render_dashboard_augmented_report.py \
  --csv data/processed/training_dataset_augmented_80.csv \
  --submission-run results/cs523-submission-replay \
  --out results/cs523-submission-replay/publication/EXECUTIVE_SUMMARY_AUGMENTED_10MHZ.md
```

To include the separately reviewed 92-row v2 result, pass `--v2-csv ../training_dataset_v2.csv --v1-csv data/processed/training_dataset.csv` to the reproduction command. The rerun produces stage-specific CSVs, confusion JSON, diagnostic figures and runtime measurements. The publication renderer checks its inputs against the run manifest and the three principal confusion matrices against their corresponding aggregate metrics. Keep the run directories and prediction-level artifacts local. [Run inputs and artifact inventory](REPRODUCIBILITY.md#cs523-submission-reproduction) · [Verification](VERIFICATION.md)
