# Observation model optimization on held-out physical sites

## Augmented three-class evaluation

This section records the historical optimization study. The subsequent cross-station follow-up found 12/13 detections with 15/82 false rejections for the log + robust forest and 13/13 with 14/82 for the continuous anomaly blend. Those comparisons reused the already studied confirmed cohort. The original reference and this study's thresholds, models and results are preserved. [Cross-station follow-up](CROSS_STATION_GENERALIZATION.md) · [Final comparison](EXECUTIVE_SUMMARY_AUGMENTED_10MHZ.md)

The original two-stage Isolation Forest remains the reference for confirmed 10 MHz site holdouts. It detected **12 of 13 failures** and rejected **19 of 82 valid recordings**. The 20% valid-only, out-of-site anomaly calibration detected the same failures and rejected **18 of 82**. False rejections fell from eight to six for usable recordings and rose from 11 to 12 for partially usable recordings, whose F1 fell from 0.545 to 0.512. Both policies rejected all eight valid WI6P recordings. Supervised and hybrid tuning on confirmed data detected zero failures.

The follow-up replay traces the failure scores through training, inner validation, and outer testing. It documents the different KD1LE and N5BRG failure patterns and evaluates three training-only corrections. [Supervised failure-recall diagnosis](SUPERVISED_FAILURE_RECALL.md)

### Cohort and selection

The 260-row export contains 96 reviewed recordings, 91 folder-labeled imports and 73 synthetic records. The confirmed 10 MHz cohort has 95 reviewed recordings across 11 physical sites, with 55 usable, 27 partially usable and 13 not usable. One reviewed 15 MHz recording falls outside this cohort. The outer procedure follows the [augmented reference evaluation](EXECUTIVE_SUMMARY_AUGMENTED_10MHZ.md), holding out each physical site once and grouping the co-located KD1LE nodes. Each confirmed recording contributes one held-out prediction per policy. All new two-stage variants use the reference balanced logistic second stage to distinguish usable from partially usable, fitted on confirmed valid training rows.

- **Logistic regression and XGBoost.** The stage-one grid uses balanced, square-root balanced and unit sample weights. Logistic regression compares L2 at \(C=0.01, 0.1, 1\) and L1 at \(C=1\). XGBoost compares depths 1, 2 and 3 and a depth-2 setting with stronger L2 regularization and a larger minimum child weight. Both test full, spectral/noise, spectral/noise plus amplitude/power, frequency/bandwidth-excluded, and continuity/acquisition features. The grid changes one factor at a time from the reference. The weighted outputs are scores on the probability scale.
- **Isolation Forest.** Each candidate fits and screens RF features on valid training rows. The grid compares the same feature subsets, additional amplitude and frequency ablations, and a full-feature variant that subsamples rows and columns. Raw anomaly scores are aligned across inner fits by subtracting the median of in-fit valid scores and dividing by their interquartile range with a floor of 0.02. The valid-only policies set the cutoff using the aligned scores of valid recordings held out by inner site. The tuned policies also use failure labels in inner validation to choose the feature set, Isolation Forest parameters and cutoff.
- **Thresholds.** The two predeclared budgets allow at most 10% or 20% false rejection among valid inner validation recordings, pooled across inner folds. Candidates maximize failure F2 under the budget. Ties favor fewer false rejections, then higher validation average precision across models, then grid order. For a fixed fit, equal F2 and false rejections favor the higher cutoff. The threshold-only controls use the full reference supervised configuration. When every permitted cutoff misses all inner failures, the supervised policy disables rejection. Outer false rejection can exceed the inner budget after refitting or when the held-out site differs from the training sites.
- **Hybrid gates.** A tuned supervised score and a full-feature Isolation Forest score were combined by an AND or OR gate. Both detectors scored the same inner validation observations. The gate searched component cutoffs corresponding to 5%, 10%, 20% and 30% rejection among valid inner rows, choosing the rule and cutoffs by F2 under a joint 20% budget. The hypothesis was that agreement could screen out unfamiliar valid recordings or that either detector could recover failures missed by the other.

All preprocessing, RF column screening and policy selection use the outer training partition. Supervised and hybrid selection use inner site LOSO in the nine outer folds with both failure sites still in training. Holding out KD1LE or N5BRG leaves four or nine training failures, respectively, from a single site. Those two folds use deterministic three-fold, row-stratified validation for supervised and hybrid selection, which measures within-site discrimination of failures. Isolation Forest uses inner site LOSO in all 11 outer folds because the anomaly model fits valid examples. KD1LE contributes nine failures and N5BRG contributes four. Three N5BRG failures each lack 16 compact features, while the nine KD1LE failures have complete compact features. The two-site support and different feature coverage limit what the measured recall says about a new failure site. Reusing the published cohort for the WI6P hypothesis and comparing several policies make the results exploratory. The test has only two distinct failure-site groups, with insufficient support for reliable site-level uncertainty intervals.

### Results on confirmed sites

Metrics pool the 95 held-out predictions. False rejection uses the 82 usable or partially usable recordings as its denominator. Precision is zero when a policy flags no failures or flags only valid recordings. The full output includes all 27 confirmed-only policies, per-site counts and a confusion matrix for each policy.

| Policy | Failure recall | Failure precision | Failure F2 | Macro F1 | Partial F1 | False rejection |
|---|---:|---:|---:|---:|---:|---:|
| Reference two-stage logistic and XGBoost | 0/13 | 0.000 | 0.000 | 0.441 | 0.542 | 0.0% (0/82) |
| Reference two-stage Isolation Forest | 12/13 (92.3%) | 0.387 | 0.723 | 0.638 | 0.545 | 23.2% (19/82) |
| Reference in-fit Isolation Forest q90 | 5/13 (38.5%) | 0.278 | 0.357 | 0.550 | 0.500 | 15.9% (13/82) |
| Reference in-fit Isolation Forest q95 | 1/13 (7.7%) | 0.125 | 0.083 | 0.470 | 0.500 | 8.5% (7/82) |
| Isolation Forest valid-only, 10% budget | 1/13 (7.7%) | 0.091 | 0.079 | 0.450 | 0.444 | 12.2% (10/82) |
| Isolation Forest valid-only, 20% budget | 12/13 (92.3%) | 0.400 | 0.732 | 0.639 | 0.512 | 22.0% (18/82) |
| Isolation Forest tuned, 10% budget | 0/13 | 0.000 | 0.000 | 0.410 | 0.464 | 17.1% (14/82) |
| Isolation Forest tuned, 20% budget | 4/13 (30.8%) | 0.200 | 0.278 | 0.518 | 0.511 | 19.5% (16/82) |
| Logistic threshold only, 20% budget | 0/13 | 0.000 | 0.000 | 0.441 | 0.542 | 0.0% (0/82) |
| XGBoost threshold only, 20% budget | 0/13 | 0.000 | 0.000 | 0.437 | 0.561 | 9.8% (8/82) |
| Logistic tuned, 10% and 20% budgets | 0/13 | 0.000 | 0.000 | 0.423 | 0.542 | 6.1% (5/82) |
| XGBoost tuned, 10% and 20% budgets | 0/13 | 0.000 | 0.000 | 0.437 | 0.542 | 1.2% (1/82) |
| Logistic + Isolation Forest gate, 20% budget | 0/13 | 0.000 | 0.000 | 0.419 | 0.436 | 12.2% (10/82) |
| XGBoost + Isolation Forest gate, 20% budget | 0/13 | 0.000 | 0.000 | 0.432 | 0.517 | 1.2% (1/82) |

![Failures detected versus valid recordings rejected](figures/observation-model-optimization/failure_tradeoff.png)

The reference and the 20% valid-only calibration both detected 8/9 failures at KD1LE and 4/4 at N5BRG. Tuning Isolation Forest to inner failure labels under the same budget detected 0/9 and 4/4. With KD1LE held out, the training-only grid selected continuity features and correctly flagged all four inner N5BRG failures, yet missed all nine KD1LE failures. The tuned logistic and XGBoost policies also selected cutoffs that found all available inner failures in each of the two failure-site outer folds and then missed every failure at the held-out site. Fixed-parameter logistic found no eligible cutoff with any validation true positives in the nine grouped inner evaluations. At the 20% budget, tuning selected spectral/noise features for logistic in 9/11 folds and unit weights for XGBoost in 7/11 folds. The selected settings show that the grid varied the fits, while the held-out predictions show how little those choices transferred across failure sites.

![Pooled three-class confusion matrices for six policies](figures/observation-model-optimization/confusion_matrices.png)

### WI6P false rejections

WI6P contributed eight valid recordings, one usable and seven partially usable. All eight had complete compact features. In the WI6P outer fold, the median native RMS was 0.263 versus 0.0257 among the 74 valid training recordings. Six of eight exceeded the largest valid training RMS. All seven partially usable WI6P recordings exceeded the maxima of the 20 partially usable training recordings for RMS, peak amplitude, native power and noise PSD. One WI6P recording had an 8.4-second longest zero run versus a 3.1-second maximum in valid training. The reference anomaly score had a median of 0.064 among the seven partials, above the raw cutoff of zero. These observations are consistent with a site-associated feature shift. Receiver gain, local RF conditions, acquisition settings and review differences cannot be distinguished from these summaries alone.

| Isolation Forest policy | WI6P rejected | Other valid rejected | Failures detected |
|---|---:|---:|---:|
| Reference | 8/8 | 11/74 | 12/13 |
| Valid-only calibration, 20% | 8/8 | 10/74 | 12/13 |
| Drop amplitude and power | 4/8 | 16/74 | 4/13 |
| Drop frequency and bandwidth | 6/8 | 10/74 | 4/13 |
| Drop both families | 3/8 | 9/74 | 4/13 |
| Continuity and acquisition only | 4/8 | 7/74 | 4/13 |

The fixed-rule ablations retain the reference anomaly cutoff and shared second stage. Each ablation lost all nine KD1LE failures while retaining the four N5BRG detections. Removing amplitude and power alone moved some rejections away from WI6P but increased false rejections at other sites by five. The ablations measure sensitivity to feature content and do not identify a causal WI6P mechanism.

![False rejections at WI6P versus other confirmed sites](figures/observation-model-optimization/wi6p_false_rejections.png)

### Exploratory imported-training sensitivity

The separate imported scenario appends 91 `human-folder` rows to stage-one fitting. It screens the pool against both inner and outer holdouts by observation ID, exact RF fingerprint and available source hashes. All validation and test predictions still cover confirmed recordings only. The stage-two fit stays on the confirmed fold. Unknown station and frequency leave possible overlap between the imports and the confirmed holdouts unresolved. The measured gains are exploratory. Synthetic rows are excluded from the new tuning policies. The established augmented reference uses deduplication and parent checks in its synthetic-training sensitivity experiments.

| Imported-training policy | Failure recall | Failure precision | Failure F2 | Macro F1 | Partial F1 | False rejection |
|---|---:|---:|---:|---:|---:|---:|
| Tuned logistic, both budgets | 12/13 (92.3%) | 1.000 | 0.938 | 0.795 | 0.604 | 0/82 |
| Tuned XGBoost, both budgets | 9/13 (69.2%) | 1.000 | 0.738 | 0.737 | 0.571 | 0/82 |

Imported-trained logistic detected 8/9 failures at KD1LE and 4/4 at N5BRG. Imported-trained XGBoost detected all nine KD1LE failures and missed all four N5BRG failures. The published fixed two-stage logistic experiment with imports detected 13/13 and rejected 1/82, with macro F1 of 0.812. That experiment fit both stages with the imports. These experiments all share the same two held-out failure sites.

### Augmented reproduction and artifacts

The run used Python 3.12.3, scikit-learn 1.7.2, XGBoost 3.4.1 and seed 42. Use a fresh output directory for each run.

```bash
printf '%s\n' '54d1e83ffac7933510c98dcedfd448dd280cc411abfcadf015382b91b425ef46  data/processed/training_dataset_augmented_80.csv' | sha256sum -c -
uv sync --python 3.12 --locked --extra xgboost --extra dev
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
uv run --locked --no-sync python scripts/benchmark_dashboard_optimization.py \
  --protocol augmented \
  --csv data/processed/training_dataset_augmented_80.csv \
  --out results/model-optimization/augmented-tuning-10mhz \
  --include-exploratory
```

| Artifact | Contents |
|---|---|
| `model_metrics.csv`, `per_site_metrics.csv` | Pooled and per-site metrics, including false rejections broken out by usable and partially usable |
| `confusion_matrices.json` | Pooled counts in class order usable, partially usable, not usable, with observed labels on rows |
| `feature_diagnostics_by_site.csv` | Held-out valid and partial feature ranges compared with the corresponding training rows |
| `predictions.csv` | One held-out prediction per confirmed recording and policy, with stage-one scores where available |
| `validation_trials.csv`, `selections.json` | Training-only grid trials, chosen features, estimator settings, thresholds and hybrid rules per outer site |
| `splits.json`, `study_manifest.json` | Outer and inner memberships, provenance counts, selection protocol, package versions, input and code checksums |
| `*.png` | Aggregate operating points, confusion matrices and WI6P false rejection counts |

The results directory is Git-ignored and contains observation IDs. The report links only aggregate figures.

Two same-environment tuning runs produced byte-identical results across all 12 artifacts. All 11 primary reference policies matched the established augmented benchmark, including their confusion matrices. The separate binary v1 study reproduced all saved tables and splits, with a new source checksum for the shared runner. The final repository audit checked these saved tuning results without selecting new settings. [Final verification](VERIFICATION.md)

With CUDA hidden, the CUDA-enabled XGBoost 3.4.1 wheel raised `cudaErrorNoDevice` when it constructed `mlogloss`, even with `device="cpu"`. The multiclass metric constructs a CUDA pinned-memory helper. The benchmark now disables that unused metric because its fits run a fixed number of rounds without an evaluation set or early stopping. The `multi:softprob` objective and its parameters are preserved. All 11 confirmed folds produced identical XGBoost trees and predicted probabilities before and after the fix. [XGBoost multiclass metric implementation](https://github.com/dmlc/xgboost/blob/v3.4.1/src/metric/multiclass_metric.cu#L128-L131)


## Audited binary v1 study

On the reviewed PSWS export, the validation-selected feature and parameter policy reduced mean poor-class F1 for all three models relative to their v1 counterparts. Changing only the cutoff from F1 to F2 raised mean F1 for all three, with higher recall and lower specificity. The best result for the existing Isolation Forest was a mean F1 of 0.631 under the F2 cutoff, compared with 0.591 in v1. That change improved two of the 20 paired splits and tied on 18. The study supports retaining the v1 configuration as the reference and treating the F2 cutoff as a candidate for independent evaluation when missed poor observations matter more.

### Study design

The study uses the full 63-observation reviewed export and the exact ordered training, validation, and test memberships from the [audited v1 site holdouts](CSV_PILOT_STUDY.md). Seeds 42–61 partition 12 physical sites. All observations from a physical site stay together within each split, including the three KD1LE nodes. The saved split design required both classes in each partition. Poor quality is the positive class.

Each model compares the full compact allowlist, spectral and noise features, spectral and noise plus amplitude and power, and the full set with frequency and bandwidth summaries excluded. Their candidate schema sizes are 27, 8, 14, and 24. The train-only screen retains columns with at least two distinct observed training values. The preprocessing rules are the v1 rules fixed by estimator. Logistic regression fits median imputation and scaling on training rows, Isolation Forest fits its imputer, scaler, and estimator on usable training rows, and XGBoost handles missing values natively. Station identifiers, nominal frequency, timestamps, and review metadata stay outside the feature matrix. The [existing feature-family definitions](MODEL_EVALUATION_AND_SCALABILITY.md#which-feature-families-matter) specify all column memberships.

Each grid contains v1 and four predefined alternatives. Logistic regression compares L2 at `C=0.01, 0.1, 1` and L1 at `C=0.1, 1`. The L1 variants use liblinear. XGBoost compares depths 1 and 3 against v1 depth 2, one stronger regularization setting, and one setting with half the trees. Isolation Forest compares half the trees, feature subsampling, sample subsampling, and both kinds of subsampling. See the [study runner](../scripts/benchmark_dashboard_optimization.py) for exact overrides.

Within each feature set, validation average precision (AP) ranks parameter settings, with ties going to the first grid entry, starting with v1. The joint policy also chooses the feature set by validation AP, preferring fewer eligible columns on ties and then the declared order. Each of the four cutoffs maximizes its own validation objective over all distinct decisions. Balanced accuracy breaks ties for F1, F0.5, and F2. F1 breaks balanced-accuracy ties. Remaining ties use the lowest cutoff. Every fit and selection uses only the training and validation partitions for that split. The outer test comparison includes fixed v1 parameters and tuned parameters at each fixed feature set, plus the joint selection policy, all with four cutoff objectives. Individual grid entries also have complete validation metrics. The study reproduced full-feature F1 thresholds, raw scores, and metrics for all v1 learned models.

### Cutoff comparison

These results keep v1 features and model settings fixed. Entries are means across the 20 test splits. AP stays fixed within each model because cutoff changes preserve its ranking scores.

| Model | Validation objective | Precision | Recall | Specificity | F1 | Balanced accuracy |
|---|---|---:|---:|---:|---:|---:|
| Isolation Forest | F1 (v1) | 0.569 | 0.724 | 0.390 | 0.591 | 0.557 |
| Isolation Forest | Balanced accuracy | 0.598 | 0.629 | 0.509 | 0.565 | 0.569 |
| Isolation Forest | F0.5 | 0.535 | 0.530 | 0.545 | 0.472 | 0.538 |
| Isolation Forest | F2 | 0.579 | 0.773 | 0.360 | 0.631 | 0.567 |
| XGBoost | F1 (v1) | 0.510 | 0.587 | 0.525 | 0.487 | 0.556 |
| XGBoost | Balanced accuracy | 0.506 | 0.463 | 0.578 | 0.423 | 0.520 |
| XGBoost | F0.5 | 0.489 | 0.484 | 0.593 | 0.419 | 0.538 |
| XGBoost | F2 | 0.547 | 0.722 | 0.316 | 0.562 | 0.519 |
| Logistic regression | F1 (v1) | 0.412 | 0.583 | 0.353 | 0.445 | 0.468 |
| Logistic regression | Balanced accuracy | 0.369 | 0.494 | 0.459 | 0.380 | 0.476 |
| Logistic regression | F0.5 | 0.374 | 0.515 | 0.473 | 0.393 | 0.494 |
| Logistic regression | F2 | 0.434 | 0.651 | 0.225 | 0.489 | 0.438 |

The mean F2-cutoff F1 changes were +0.040 for Isolation Forest, +0.075 for XGBoost, and +0.044 for logistic regression, with paired standard deviations of 0.136, 0.213, and 0.157. XGBoost improved on seven splits, tied on ten, and fell on three. Logistic regression improved on three, tied on sixteen, and fell on one. F0.5 lowered mean test precision and F1 for all three models. Selecting for balanced accuracy increased mean test balanced accuracy for Isolation Forest and logistic regression and decreased it for XGBoost.

### Regularization and compact features

With full features and an F1 cutoff, validation-selected parameters changed mean F1 by −0.189 for Isolation Forest, −0.016 for XGBoost, and −0.069 for logistic regression. XGBoost AP rose by 0.032 while Isolation Forest AP fell by 0.031 and logistic AP fell by 0.049. Full-feature logistic regression chose an L1 variant in seven splits, another L2 strength in ten, and the v1 L2 strength in three. These comparisons evaluate the rule for choosing a parameter variant on validation.

The following mean paired F1 changes hold model parameters at v1 settings and retune each cutoff for validation F1.

| Feature set | Isolation Forest Δ F1 | XGBoost Δ F1 | Logistic regression Δ F1 |
|---|---:|---:|---:|
| Spectral and noise | −0.022 | −0.027 | +0.069 |
| Spectral and noise plus amplitude and power | −0.057 | +0.031 | +0.068 |
| Frequency and bandwidth excluded | −0.086 | +0.011 | +0.031 |

The two smallest logistic feature sets reached mean F1 of about 0.514, with paired changes of +0.069 ± 0.346 and +0.068 ± 0.291. They remained below the original Isolation Forest’s 0.591. Spectral-only Isolation Forest with tuned parameters reached 0.595 F1 and 0.585 balanced accuracy, with AP of 0.665 versus 0.681 in v1. Its F1 gain of 0.004 is small beside the split variability and the additional configurations compared.

### Joint selection and repeated sites

The primary policy selects both parameters and feature set by validation AP, then selects the cutoff by validation F1. Deltas compare each model with its own v1 result on the same test observations. The v1 majority control had mean F1 of 0.146, balanced accuracy of 0.500, and AP of 0.527.

| Model | v1 F1 | Joint F1 | Paired Δ F1 ± SD | Wins / ties / losses | Joint balanced accuracy (Δ) | Joint AP (Δ) |
|---|---:|---:|---:|---:|---:|---:|
| Isolation Forest | 0.591 | 0.484 | −0.108 ± 0.206 | 3 / 4 / 13 | 0.567 (+0.010) | 0.659 (−0.022) |
| XGBoost | 0.487 | 0.364 | −0.123 ± 0.343 | 6 / 4 / 10 | 0.524 (−0.031) | 0.642 (+0.016) |
| Logistic regression | 0.445 | 0.352 | −0.093 ± 0.317 | 7 / 4 / 9 | 0.515 (+0.047) | 0.598 (−0.027) |

Joint selection changed precision, recall, and specificity even where ranking AP improved. For example, XGBoost's mean recall fell from 0.587 to 0.437 while specificity rose from 0.525 to 0.612. With the same jointly selected XGBoost fits, an F2 cutoff raised F1 to 0.564 and reduced specificity to 0.332.

Sites recur in one to nine test splits. KD1LE contains 15 of the export's 29 poor observations and accounts for 105 of the 343 test appearances. Metrics give each seed equal weight, with no pooling of repeated test predictions. Paired standard deviations describe split variability. Train, validation, and test data recur across seeds, so uncertainty about generalization to new sites is greater than the number of splits suggests.

Omitting each test site in turn from the fixed predictions leaves 18–20 paired, two-class splits per omission. The resulting mean joint F1 deltas ranged from −0.136 to −0.051 for Isolation Forest, −0.189 to −0.010 for XGBoost, and −0.114 to −0.062 for logistic regression. Omitting KD1LE moved the Isolation Forest delta from −0.108 to −0.051 and the XGBoost delta from −0.123 to −0.189.

The full-feature F2 cutoff kept a positive mean F1 delta after every individual site omission. The ranges were +0.021 to +0.044 for Isolation Forest, +0.029 to +0.092 for XGBoost, and +0.024 to +0.050 for logistic regression. XGBoost's balanced accuracy delta remained negative throughout. These ranges describe sensitivity to test composition with fits and decisions held fixed. The reused pilot and many comparisons make the results exploratory.

### Reproduction and artifacts

Use the reviewed export and the audited v1 full-cohort run with seeds 42–61. The [v1 reproduction guide](CSV_PILOT_README.md) gives the download context and baseline command. The run used Python 3.12.3 and locked dependencies, including scikit-learn 1.7.2 and XGBoost 3.4.1.

```bash
printf '%s\n' 'bab5e32406813fa6154e6b0aa050409f6ce243e3881cfd2154e591e8dc208a67  data/processed/training_dataset.csv' | sha256sum -c -
uv sync --python 3.12 --locked --extra xgboost
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
uv run --locked --no-sync python scripts/benchmark_dashboard_optimization.py \
  --csv data/processed/training_dataset.csv \
  --baseline results/research-audit/pilot \
  --out results/model-optimization/study-v1
```

Supply the original `--site-map` if the reference used one. The output directory must be new and outside the reference. The full local outputs are Git-ignored.

| Artifact | Contents |
|---|---|
| `validation_trials.csv` | Per-seed validation metrics, thresholds, and parameter winners for every feature, parameter, and cutoff combination |
| `metrics_by_split.csv` | Outer-test metrics for each study policy, actual selections, and paired deltas against matched v1 models and v1 Isolation Forest |
| `predictions_by_split.csv` | Held-out observation IDs, sites, labels, scores, and decisions for each study policy |
| `study_summary.csv` and `v1_summary.csv` | Split means, standard deviations, ranges, counts, and paired win, tie, and loss counts where applicable |
| `site_exposure.csv`, `site_omission_by_split.csv`, and `site_omission_summary.csv` | Test exposure by physical site and sensitivity for the primary joint and full-feature v1-parameter cutoff comparisons |
| `study_manifest.json` and `splits.json` | Input, v1 artifact, code and lock checksums, exact seed and partition memberships, training feature columns, model settings, and selection rules |

Metrics include precision, recall, specificity, balanced accuracy, F1, F0.5, F2, and AP. The confusion matrix columns use usable and poor class order with true labels as rows, giving `[[tn, fp], [fn, tp]]`. An unavailable feature set is recorded without scores.
