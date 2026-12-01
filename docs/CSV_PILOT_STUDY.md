# PSWS dashboard CSV pilot results

This historical report preserves the binary v1 cohort and metrics. See the [augmented 10 MHz report](EXECUTIVE_SUMMARY_AUGMENTED_10MHZ.md) for the separate three-class cohort.

The project export contains 63 reviewed observations dated October 1–6, 2026, across 14 station names grouped into 12 sites. Labels identify 34 usable and 29 poor observations. The dashboard supplied 127 recognized RF summary columns with zero missing feature cells. The compact screen considered 27 columns and retained 21–24 per training split. Neither the underlying waveform feature derivation nor the reviewer decisions were independently validated in this audit. See [input checksum, methods, and exact rerun commands](CSV_PILOT_README.md).

The v1 figures summarize the full reviewed PSWS dashboard export, feature version `sqa-0.1`, with SHA-256 `bab5e32406813fa6154e6b0aa050409f6ce243e3881cfd2154e591e8dc208a67`. The first benchmark command in the pilot guide regenerates all three PNGs. See the [project README](../README.md) for the full workflow and the [research progress report](RESEARCH_PROGRESS.md#synthetic-performance-measurements) for measurements on generated I/Q windows.

## Held-out sites

Means and between-split standard deviations below are from 20 runs with seeds 42–61. The poor-quality class is positive. AP is average precision. Each test split held out three sites and contained 10–26 observations, including 2–21 poor observations. Repeated splits share sites and observations, so the standard deviations describe variability and cannot serve as independent confidence intervals.

| Model | Precision | Recall | F1 ± SD | AP ± SD | Balanced accuracy |
|---|---:|---:|---:|---:|---:|
| Majority | 0.103 | 0.300 | 0.146 ± 0.253 | 0.527 ± 0.231 | 0.500 |
| Balanced logistic regression | 0.412 | 0.583 | 0.445 ± 0.267 | 0.625 ± 0.234 | 0.468 |
| XGBoost | 0.510 | 0.587 | 0.487 ± 0.281 | 0.626 ± 0.234 | 0.556 |
| Isolation Forest | 0.569 | 0.724 | 0.591 ± 0.232 | 0.681 ± 0.175 | 0.557 |

![F1 scores across 20 held-out-site splits, with means and standard deviations](figures/csv-pilot-v1/station_holdout_f1.png)

**Figure 1.** Poor-class F1 (unitless) for each split, with means and one between-split standard deviation. The symmetric majority error bar extends below the score's zero bound. The 20 seeds (42–61) partitioned 63 observations from 12 physical sites with disjoint training, validation, and test sites. Each test used 3 sites and 10–26 observations. Feature screening used only training rows and learned cutoffs were selected on validation. Points are offset horizontally for readability.

Isolation Forest had the highest mean F1 and AP. Its F1 ranged from 0.182 to 0.913 across the splits, and mean balanced accuracy was 0.557. This variability and the concentrated label distribution prevent a reliable estimate for a new PSWS site.

## Chronological check

The window of dates was divided into October 1–3 for training (39 observations), October 4 for validation (12), and October 5–6 for test (12, including 8 poor). Existing sites recur across partitions, and no observation crossed either split boundary under the half-open interval convention.

| Model | Precision | Recall | F1 | AP | Balanced accuracy |
|---|---:|---:|---:|---:|---:|
| Majority | 0.000 | 0.000 | 0.000 | 0.667 | 0.500 |
| Balanced logistic regression | 0.800 | 0.500 | 0.615 | 0.824 | 0.625 |
| XGBoost | 0.833 | 0.625 | 0.714 | 0.879 | 0.688 |
| Isolation Forest | 0.800 | 1.000 | 0.889 | 0.975 | 0.750 |

The three learned models scored higher on this particular chronological test in both F1 and AP. This comparison combines a different test composition, shared sites, and a single short calendar holdout. It does not isolate the effect of allowing site overlap. The chronological majority AP of 0.667 is the poor-class prevalence for its constant ranking.

## RF feature importance

Mean normalized XGBoost gain from the 20 site-holdout training fits, with zero contribution for omitted features:

| Observation-level RF summary | Mean gain |
|---|---:|
| Noise PSD in native units per Hz, mean | 0.0959 |
| Baseband peak frequency, mean | 0.0817 |
| Peak amplitude in native units, mean | 0.0789 |
| Crest factor in dB, mean | 0.0727 |
| Mean-component power fraction, mean | 0.0701 |

![Twelve highest mean normalized gain values from held-out-site XGBoost training fits](figures/csv-pilot-v1/xgboost_importance.png)

**Figure 2.** Mean normalized XGBoost gain (unitless) for the top 12 RF summaries across the 20 training fits from Figure 1. The training sets came from the same pool of 63 observations. Features omitted from a fit contribute zero for that split. Input units are shown where applicable and retain the dashboard's native reference.

These rankings describe tree usage in the training fits. Correlated summaries can substitute for each other, and received signal characteristics may encode receiver, band, or propagation differences. Gain does not establish causality or explain individual API predictions.

## Site, frequency, and review source

KD1LE contributed 15 poor observations across three frequency nodes, all kept together. The 5 MHz and 15 MHz strata contain only poor observations (5 and 10, respectively). At 10 MHz there were 14 poor and 34 usable observations. Frequency and station metadata are excluded, but RF summaries can still encode both. The site map follows known dashboard grouping and has no independent physical-site registry.

| Review source | Usable | Poor |
|---|---:|---:|
| Human | 9 | 29 |
| Human-retained | 16 | 0 |
| Assistant-review | 9 | 0 |

![Counts of usable and poor observations by review source](figures/csv-pilot-v1/label_sources.png)

**Figure 3.** Recorded label counts across the whole export before splitting (63 observations). Human review contributed 38 observations, human-retained labels 16, and assistant review 9. All 29 poor labels came from the human review category.

Assistant-reviewed rows and human-retained rows are all usable in this export. Differences in the sampled cases prevent an estimate of reviewer agreement. The sensitivity runs regroup and resplit the resulting subsets using the same seed sequence, so their scores are descriptive comparisons.

| Population | Rows | Majority F1 | Logistic F1 | XGBoost F1 | Isolation Forest F1 |
|---|---:|---:|---:|---:|---:|
| All reviewed | 63 | 0.146 | 0.445 | 0.487 | 0.591 |
| Excluding assistant-review | 54 | 0.219 | 0.407 | 0.462 | 0.621 |
| 10 MHz only | 48 | 0.000 | 0.262 | 0.218 | 0.429 |

Removing assistant-reviewed rows changes the pool of usable examples. Restricting to 10 MHz lowers mean F1 for the learned models while also changing sample size and site composition. The remaining scientific gaps are a frequency-balanced, independently human-reviewed test set, matched I/Q with a validated window-label policy, and independent multi-day incident timelines for alerts. See [research progress](RESEARCH_PROGRESS.md).

## Audit change to the previous benchmark

The previous script screened for nonconstant features using the entire export. It and the audited script were rerun in the same locked environment. The exact site split memberships matched. Moving the screen into training changed primary mean holdout F1 from 0.548 to 0.591 for Isolation Forest and 0.485 to 0.487 for XGBoost. Mean AP changed from 0.667 to 0.681 and 0.625 to 0.626, respectively. Logistic regression, majority, and all chronological metrics matched. Feature availability changes the feature sampling used by trees. This is a methodology correction, and the score changes do not establish a scientific improvement. The earlier write-up used different dependency versions, so its original XGBoost value is distinct from this same-environment comparison.

Reference rerun used Python 3.12.3, NumPy 2.3.5, pandas 3.0.6, scikit-learn 1.7.2, and XGBoost 3.4.1. Output directories retain full precision, split IDs, and source/dependency hashes. See [verification](VERIFICATION.md).
