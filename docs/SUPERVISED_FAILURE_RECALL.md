# Why supervised models miss confirmed 10 MHz failures

The dominant limitation is transfer between failure sites. Logistic regression and XGBoost assigned high failure scores to recordings from the failure site represented during fitting and inner validation. On the other failure site, the scores collapsed or ranked the failures below valid recordings. Logistic regression also extrapolated far outside its training feature range. Three targeted checks changed the cutoff or bounded that extrapolation and still detected **0 of 13** confirmed failures. Use the **original two-stage Isolation Forest** as the failure detector and research reference for this cohort. It detected **12/13** failures and rejected **19/82** valid recordings.

The follow-up study tests physically motivated feature maps, a continuous anomaly blend, and separate additions of valid and failed imported examples. [RF cross-station generalization](CROSS_STATION_GENERALIZATION.md)

## Replay and leakage controls

The analysis reuses the 95 frequency-confirmed reviewed observations and the original 11 physical-site holdouts. The labels are 55 usable, 27 partially usable, and 13 not usable. KD1LE provides nine failures and zero valid recordings. N5BRG provides four failures and four valid recordings. All 74 recordings from the other nine sites are valid.

The replay checks the CSV checksum, exact outer and inner recording memberships, selected feature columns, all saved outer decisions, and the available stored scores. It refits only the original fixed supervised configurations, one already selected configuration per supervised model and fold at the historical 20% budget, and the original two-stage Isolation Forest. The optional imported-training runs replay their own saved configurations. No grid runs during this diagnostic. The shared usable-versus-partial model fits the confirmed valid training records for every fold.

The stage-one target is `label == "not-usable"`. Usable and partially usable map to zero. Each replay verified class order `[0, 1]` and compared `predict_proba` column 1 with the sigmoid of the corresponding raw failure margin. The weighted output is a score on the probability scale. The controls preserve the 0.5 cutoff for the original two-stage models and the saved cutoffs for tuned models. The balanced weight rule uses the inverse of binary training class frequencies and normalizes the mean weight to one. For tuned logistic regression, a failure row received 20.5 times the valid-row weight with KD1LE held out and 8.67 times with N5BRG held out. Tuned XGBoost used balanced weights with KD1LE held out and unit weights with N5BRG held out.

Only RF summary columns enter stage one. Each fit screens for training variation. Logistic regression learns median imputation and standardization on that fit's training rows. XGBoost learns native missing-value routing. The nine outer folds still containing both failure sites use physical-site inner LOSO. The other two use three-fold, row-stratified inner validation across the only represented failure site. Those inner data test discrimination within a failure site. They supply little evidence about transferring to a different failure site.

## Score and rank collapse

The table gives median failure scores at three stages. Inner ranks sort all pooled out-of-fold observations by descending failure probability, with rank 1 highest and tied scores sharing the best rank at the tie. The train-fit column is an in-sample comparison. The outer column comes from a single held-out physical site.

| Held-out site | Tuned stage one | Training fit median | Inner OOF median | Median inner failure rank | Outer failure min–max | Saved cutoff |
|---|---|---:|---:|---:|---:|---:|
| KD1LE | Logistic | 0.987 | 0.978 | 2.5 / 86 | 0.01876–0.02566 | 0.66458 |
| KD1LE | XGBoost | 0.961 | 0.526 | 3 / 86 | 0.04009 (all nine tied) | 0.10913 |
| N5BRG | Logistic | 0.955 | 0.937 | 5 / 87 | 0 (all four) | 0.87687 |
| N5BRG | XGBoost | 0.796 | 0.664 | 5 / 87 | 0.01868–0.02549 | 0.48496 |

![Training, out-of-fold and held-out failure score distributions](figures/supervised-failure-recall/supervised_score_shift.png)

Dots show medians, whiskers span the observed ranges, and right-side numbers give class counts. The saved cutoffs detected all four N5BRG failures in the inner validation for KD1LE, and all nine KD1LE failures in the inner validation for N5BRG. Both patterns broke on the held-out failure site.

- **KD1LE.** No valid recording is available within this held-out fold for an ROC comparison. Against the outer model's in-fit valid scores, median failures outranked 56.1% of valid scores for logistic and 48.2% for XGBoost when ties count half. XGBoost gave all nine failures the same score. These in-fit comparisons are descriptive. They do not establish cross-site separation.
- **N5BRG.** Logistic ranked all four failures below all four valid recordings. Three failures scored strictly below every valid record for XGBoost. Its highest-scoring failure tied three valid records and was below the fourth. A threshold that catches even one of these failures would reject all four valid N5BRG records for either original tuned score. XGBoost's median failure still outranked 93.6% of confirmed in-fit valid scores. Its held-out valid scores also moved, so that statistic differs from the rank within N5BRG.

![Median inner and outer ranks against valid scores](figures/supervised-failure-recall/failure_score_ranks.png)

The two chart columns use different references. The left compares each inner failure with pooled inner OOF valid scores. The right compares each held-out failure with confirmed valid scores on the same outer fit. The latter includes in-fit valid recordings and is meaningful on an all-failure holdout only as a score-distribution diagnostic. Exploratory imported-training traces can coincide.

## Which features moved the score

| Failure group | Records with missing compact RF columns | Median native RMS | Longest zero run, range |
|---|---:|---:|---:|
| Confirmed KD1LE | 0/9 | 0.00212 | 0.1 s |
| Confirmed N5BRG | 3/4, each missing 16 of 27 | 0 | 51,161–86,354 s |
| Imported folder-labeled failures | 0/18 | 0.00103 | 0.1–3,307 s |

KD1LE failures have complete compact features, a median noise PSD of −90.1 dB in native units per Hz, and median spectral flatness of 0.00388. N5BRG has an extreme continuity signature. Its three incomplete records retain core continuity and amplitude fields. The same fields are present on the fourth failure. These patterns describe the export. Receiver configuration, acquisition events, and annotation effects require matching RF traces to distinguish.

For logistic regression facing N5BRG, mean contributions relative to confirmed valid training scores were about **−1,000** average logit units for longest zero run, **−993** for longest repeated run, and **−663** for zero fraction. All four held-out failures were outside the fit range on those three fields. The finite failure logits ranged from about −2,857 to −1,698. Their probabilities underflowed to zero. This behavior follows from the standardized inputs and the fitted coefficient signs. It occurred on the complete record as well. For KD1LE, the largest individual shifts were much smaller (approximately +0.30 for noise PSD, −0.17 for the baseband peak, and +0.17 for crest factor). A fit dominated by the N5BRG continuity failure pattern assigned KD1LE's subtle differences little failure probability.

The KD1LE XGBoost fold had selected continuity/acquisition columns. Its largest mean logit differences on KD1LE were only about −0.0095 for repeated run and −0.0020 for zero run. For N5BRG, the tuned XGBoost model used the full feature set, and the leading positive shifts were small, including +0.118 for noise PSD and +0.085 for above-noise bin fraction. The three incomplete N5BRG failures rely on native missing-value routing for both fields. The rank within N5BRG establishes what the model could separate under a common cutoff.

![Largest signed contributions to held-out failure logits](figures/supervised-failure-recall/failure_feature_effects.png)

The figure shows the five largest shifts in each panel relative to the same-fit confirmed valid mean. Logistic uses standardized feature values times fitted coefficients. XGBoost uses additive tree contributions to the raw margin. The large N5BRG logistic panel uses a symmetric-log axis. The shifts explain these fitted scores and do not establish causal RF defects.

## Targeted checks

1. **Valid-only calibration** keeps each saved estimator configuration. It places the cutoff immediately above the boundary in the pooled inner OOF valid scores with a 20% false rejection budget. Ties remain intact. The same cutoff is carried forward to the held-out scores.
2. **Bounded logistic plus the same budget** clips observed values to the min and max of each fitted column in that fit's training rows. Clipping happens before the existing median imputation and scaling. Missing values remain missing at the clipping step. It applies separately in each inner split and the outer refit. Fitted weights and the within-training data remain the same.

At KD1LE, the valid-only cutoffs dropped to 0.03542 for logistic and 0.05492 for XGBoost, both above the largest held-out failure scores. At N5BRG, the valid-only XGBoost cutoff was 0.02903, above its highest failure score of 0.02549. Bounding logistic raised the N5BRG failure median to 0.06937 and the median fraction of same-site valid scores outranked to 75%. Its calibrated cutoff was 0.10832, leaving all four failures below threshold. This is evidence that bounding limits extrapolation. More reliable detection still requires validation that represents the transferred failure modes.

### Confirmed-site performance

The rows pool one test prediction per confirmed recording. Precision is set to zero when there are no correctly predicted failures. A valid recording is usable or partially usable.

| Policy | Failure recall | Precision | Failure F2 | False rejection | Macro F1 | Partial F1 |
|---|---:|---:|---:|---:|---:|---:|
| Original logistic or XGBoost | 0/13 | 0.000 | 0.000 | 0/82 (0.0%) | 0.441 | 0.542 |
| Tuned logistic | 0/13 | 0.000 | 0.000 | 5/82 (6.1%) | 0.423 | 0.542 |
| Tuned XGBoost | 0/13 | 0.000 | 0.000 | 1/82 (1.2%) | 0.437 | 0.542 |
| Logistic valid-only cutoff | 0/13 | 0.000 | 0.000 | 16/82 (19.5%) | 0.381 | 0.526 |
| XGBoost valid-only cutoff | 0/13 | 0.000 | 0.000 | 8/82 (9.8%) | 0.437 | 0.561 |
| Bounded logistic and valid-only cutoff | 0/13 | 0.000 | 0.000 | 16/82 (19.5%) | 0.381 | 0.526 |
| Original two-stage Isolation Forest | 12/13 (92.3%) | 0.387 | 0.723 | 19/82 (23.2%) | 0.638 | 0.545 |

Each supervised row detected 0/9 at KD1LE and 0/4 at N5BRG. The Isolation Forest detected 8/9 and 4/4, respectively. The table below shows valid recordings rejected per station. Bounded and unbounded logistic valid-only cutoffs produced the same decisions in this replay.

| Held-out physical site | Valid | Failures | Tuned logistic | Tuned XGBoost | Valid-only logistic, either representation | Valid-only XGBoost | Isolation Forest |
|---|---:|---:|---:|---:|---:|---:|---:|
| AA6BD | 10 | 0 | 0 | 0 | 0 | 0 | 1 |
| AB1XB | 10 | 0 | 0 | 0 | 7 | 0 | 0 |
| KB1HFT | 10 | 0 | 0 | 0 | 0 | 0 | 3 |
| KC4LE | 10 | 0 | 0 | 0 | 0 | 0 | 0 |
| KD1LE | 0 | 9 | 0 | 0 | 0 | 0 | 0 |
| KE9SA | 7 | 0 | 0 | 0 | 0 | 0 | 1 |
| N5BRG | 4 | 4 | 0 | 0 | 0 | 0 | 1 |
| N6RFM/5 | 5 | 0 | 0 | 0 | 0 | 5 | 1 |
| W7LUX | 9 | 0 | 5 | 1 | 9 | 1 | 1 |
| WA9TKK | 9 | 0 | 0 | 0 | 0 | 0 | 3 |
| WI6P | 8 | 0 | 0 | 0 | 0 | 2 | 8 |

Confusion matrices use true classes as rows and predicted classes as columns. The order on each axis is usable, partially usable, not usable.

| Policy | True usable row | True partial row | True failure row |
|---|---|---|---|
| Original logistic or XGBoost | 46, 9, 0 | 11, 16, 0 | 6, 7, 0 |
| Tuned logistic | 41, 9, 5 | 11, 16, 0 | 6, 7, 0 |
| Tuned XGBoost | 45, 9, 1 | 11, 16, 0 | 6, 7, 0 |
| Logistic valid-only cutoff, either representation | 32, 8, 15 | 11, 15, 1 | 6, 7, 0 |
| XGBoost valid-only cutoff | 42, 7, 6 | 9, 16, 2 | 6, 7, 0 |
| Original two-stage Isolation Forest | 42, 5, 8 | 4, 12, 11 | 1, 0, 12 |

### Exploratory imported training

The existing imported scenario appends up to 91 folder-labeled recordings to stage-one fitting. Known validation and test rows remain confirmed. The same source, parent, and feature-fingerprint protections run during replay. This diagnostic fits no synthetic records. Site, frequency and labeling provenance of the imports remain unverified. Their possible overlap with held-out sites means these results describe sensitivity to the training source.

| Replayed policy | Failure recall | Precision | Failure F2 | False rejection | Macro F1 | Partial F1 |
|---|---:|---:|---:|---:|---:|---:|
| Logistic with imports | 12/13 (92.3%) | 1.000 | 0.938 | 0/82 | 0.795 | 0.604 |
| XGBoost with imports | 9/13 (69.2%) | 1.000 | 0.738 | 0/82 | 0.737 | 0.571 |

Imported-training logistic detected 8/9 KD1LE and 4/4 N5BRG failures. Its N5BRG failure scores were near one versus valid scores of 0.373–0.517. Imported-training XGBoost detected 9/9 KD1LE and 0/4 N5BRG failures. Its N5BRG failure median rose to 0.509, above the highest valid score of 0.146, but below its saved cutoff of 0.973. Three of four N5BRG failures strictly outranked all valid records in that exploratory XGBoost fold, so the separate imported XGBoost miss includes a threshold-transfer problem. The exploratory confusion matrices are `[[46,9,0],[11,16,0],[0,1,12]]` for logistic and `[[46,9,0],[11,16,0],[0,4,9]]` for XGBoost.

## Decision and follow-up

Insufficient transfer between failure sites is the primary diagnosis. Feature extrapolation is an additional mechanism for logistic regression, and threshold calibration compounds the shift. The observed class mapping, probability extraction, weighting, preprocessing, and saved decisions were consistent with the implementation. Fitting and tuning extra parameters on the same two held-out failure sites would add little evidence about new failures.

Retain Isolation Forest as the confirmed-site failure-detection reference. Its 19 false rejections include all eight valid WI6P recordings, which limits automatic use. If a workflow uses its failure flags alongside supervised results, report the combination as a hybrid or a review policy. The prior supervised/anomaly hybrids caught zero confirmed failures in this cohort and remain part of the historical comparison. [Earlier hybrid evaluation and WI6P diagnostics](OBSERVATION_MODEL_OPTIMIZATION.md)

The next useful study is to recover station, frequency, and independent review provenance for the imports and acquire failures spanning more physical sites and failure modes. Reserve independent sites and dates for future model and threshold validation. The current probes reuse a previously studied cohort.

## Reproduce

Use the locked Python 3.12 environment with XGBoost and the historical augmented study directory. The replay refuses a mismatched checksum, different saved fold memberships, or a destination that already exists. Use `--include-exploratory` only with prior artifacts containing the imported-training sensitivity run. [Historical study commands](OBSERVATION_MODEL_OPTIMIZATION.md#augmented-reproduction-and-artifacts)

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
CUDA_VISIBLE_DEVICES="" uv run --locked --no-sync python scripts/diagnose_dashboard_failure_recall.py \
  --csv data/processed/training_dataset_augmented_80.csv \
  --prior-study results/model-optimization/augmented-tuning-10mhz \
  --out results/model-optimization/failure-recall-final \
  --include-exploratory
```

- `scores.csv` records each historical or targeted policy's in-fit, inner OOF and held-out scores. The held-out rows include true and predicted three-class labels. The original Isolation Forest rows use signed anomaly scores.
- `failure_ranks.csv` gives per-failure ranks, comparator counts, fractions outranked with ties at half weight, and counts of valid scores at or above each failure score. Missing comparator values mark folds without valid test recordings.
- `score_distributions.csv`, `source_feature_distributions.csv` and `logit_feature_effects.csv` give numerical summaries. `model_metrics.csv`, `per_site_metrics.csv` and `confusion_matrices.json` contain the comparison results with full precision.
- `settings.json` and `manifest.json` record cutoffs, the training populations and class weights, runtime versions, and checksums of replay inputs.

Keep the run directory local. Its record-level outputs contain observation identifiers. This report includes aggregate values and figures.

The normal-visibility and CUDA-hidden replays matched across every output file. The replay reproduced all original and tuned test decisions and the saved reference confusion matrix. A separate direct check matched the original two-stage supervised probabilities on every outer fold, verified each valid-only inner budget, and confirmed exact agreement of the bounded and unbounded logistic test labels. The full locked suite passed 104 tests in each CUDA mode. Ruff, compilation, and both Git diff checks passed. Each full suite emitted one existing Starlette TestClient/HTTPX deprecation warning.
