# RF cross-station generalization

The continuous native-level and signal-integrity anomaly blend detected **13/13 failures** and rejected **14/82 valid recordings**, compared with **12/13** and **19/82** for the original two-stage Isolation Forest. It recovered one KD1LE failure and still rejected six of eight valid WI6P recordings. It also increased false rejection at N5BRG from one to three of four valid recordings. These comparisons reuse the previously studied cohort and remain exploratory. **Keep the original Isolation Forest as the reference.** The blend is a candidate for prospective evaluation on new sites.

## Evaluation

The experiment uses the same 95 reviewed, frequency-confirmed 10 MHz recordings across 11 physical sites. KD1LE contributes nine failures and no valid recordings. N5BRG contributes four failures and four valid recordings. Usable and partially usable recordings both count as valid for the rejection decision. The runner verifies the input hash, the exact historical outer memberships, the original Isolation Forest decisions and scores, and the fixed confirmed-only logistic decisions. The shared second stage distinguishes usable from partially usable and fits only confirmed valid training recordings.

Every new anomaly cutoff uses pooled scores from valid inner site holdouts. Each such score comes from a fit with its physical site removed. The cutoff lies just above the score boundary allowing at most 20% false rejection of the inner valid recordings, preserving tied decisions. The budget is a training calibration target. Held-out rejection can exceed it at a shifted site. Forest settings and the seed remain fixed. The suite runs no parameter grid. The same formulas and rules apply at every site. The source-ablation logistic models use a fixed cutoff of 0.5.

## A. RF representation checks

The full-feature variants keep all compact RF inputs and their allowlist. Heavy-tailed durations and counts use `log1p` in seconds or count units. RMS, peak amplitude, and selected small fractions use `log1p(x / s)`, where `s` is the median strictly positive value of that feature on the fitting partition. Zero maps to zero and missing measurements stay missing until imputation. Native power and noise PSD remain in their logged dB units. Signed frequency stays signed in the full-feature variants.

The variation screen, log scales, median imputation, and robust centering and IQR scaling use the entire fitting feature matrix without class labels. One full-feature candidate additionally clips the robust coordinates to ±6 IQR units. After transforming, the forest fits only valid training recordings. This separates the feature map from the class-conditioned anomaly model. The log mapping changes the intervals on which the forest can sample split points. The comparison evaluates log mapping and robust scaling together.

For family scoring, **native level** comprises RMS, peak amplitude, native power, and native noise PSD. **Integrity** keeps continuity and acquisition summaries, relative crest factor and normalized step size, component-power fraction, and spectral shape and contrast. The relative bandwidth proxy divides mean 99%-occupied bandwidth by mean FFT-bin width. It measures bandwidth in bin units and is missing when the bin width is missing or nonpositive. The integrity representation uses this proxy in place of absolute bandwidth, bin width, and baseband peak offset. It can still respond to receiver and propagation differences. [Compact feature allowlist](../src/rf_quality/dashboard_features.py) · [Existing feature-family definitions](MODEL_EVALUATION_AND_SCALABILITY.md#which-feature-families-matter)

## B. Continuous two-family anomaly score

Fit a separate forest for each family using the bounded log and robust representation. Map each forest's raw anomaly score to units of its valid in-fit IQR after subtracting the valid in-fit median. Apply the same 0.02 IQR floor as the earlier calibration. This aligns component score units within each fit.

For each family, take the median normalized score at each valid inner held-out site. Let its site drift be the root-mean-square deviation of those site medians from their median. The blend assigns component weights proportional to `1 / (1 + drift)` and normalizes their sum to one. It then takes a continuous weighted average and calibrates the combined threshold on the same inner valid scores. No held-out failure labels enter the weights or cutoff. The native-level weight ranged from 0.437 to 0.500 across outer folds. This comparison tests the continuous blend as a single policy. It does not isolate the effect of learning the weights from the effect of combining the scores.

### Results on the confirmed recordings

| Stage-one policy | Failure recall | Failure precision | Failure F2 | False rejection | Macro F1 | Partial F1 |
|---|---:|---:|---:|---:|---:|---:|
| Original two-stage Isolation Forest | 12/13 (92.3%) | 0.387 | 0.723 | 19/82 (23.2%) | 0.638 | 0.545 |
| Raw score, valid-only cutoff | 12/13 (92.3%) | 0.400 | 0.732 | 18/82 (22.0%) | 0.639 | 0.512 |
| Log + robust, full features | 12/13 (92.3%) | 0.444 | 0.759 | 15/82 (18.3%) | 0.651 | 0.533 |
| Log + bounded, full features | 7/13 (53.8%) | 0.368 | 0.493 | 12/82 (14.6%) | 0.579 | 0.500 |
| Integrity only | 5/13 (38.5%) | 0.238 | 0.342 | 16/82 (19.5%) | 0.514 | 0.476 |
| Native level only | 10/13 (76.9%) | 0.455 | 0.676 | 12/82 (14.6%) | 0.658 | 0.582 |
| Continuous blend | 13/13 (100.0%) | 0.481 | 0.823 | 14/82 (17.1%) | 0.673 | 0.553 |

![Failure detections and false rejections by anomaly policy](figures/cross-station-rf/anomaly_operating_points.png)

The unbounded log and robust representation retains the same 12 detections and removes four reference false rejections. Three are at WI6P and one is at KB1HFT. Bounding the full representation removes more rejections while losing five KD1LE detections. Integrity alone rejects only 2/8 at WI6P and detects 1/9 KD1LE failures. Native level alone detects 9/9 at KD1LE and 1/4 at N5BRG. The blend combines these complementary patterns. It removes eight reference false rejections and adds three elsewhere for a net reduction of five.

| Held-out site | Valid / failed | Original | Raw calibrated | Log + robust | Log + bounded | Integrity | Native level | Blend |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| AA6BD | 10 / 0 | 1 | 0 | 1 | 0 | 0 | 0 | 0 |
| AB1XB | 10 / 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| KB1HFT | 10 / 0 | 3 | 2 | 2 | 1 | 3 | 0 | 1 |
| KC4LE | 10 / 0 | 0 | 0 | 0 | 0 | 0 | 1 | 0 |
| KD1LE | 0 / 9 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| KE9SA | 7 / 0 | 1 | 1 | 1 | 1 | 1 | 0 | 0 |
| N5BRG | 4 / 4 | 1 | 1 | 1 | 1 | 1 | 4 | 3 |
| N6RFM/5 | 5 / 0 | 1 | 1 | 1 | 1 | 1 | 0 | 1 |
| W7LUX | 9 / 0 | 1 | 0 | 1 | 1 | 1 | 0 | 1 |
| WA9TKK | 9 / 0 | 3 | 5 | 3 | 2 | 7 | 0 | 2 |
| WI6P | 8 / 0 | 8 | 8 | 5 | 5 | 2 | 7 | 6 |

The site table reports false rejections as counts. Detections by failure site were:

| Policy | KD1LE | N5BRG |
|---|---:|---:|
| Original Isolation Forest, raw calibrated, or log + robust | 8/9 | 4/4 |
| Log + bounded | 3/9 | 4/4 |
| Integrity only | 1/9 | 4/4 |
| Native level only | 9/9 | 1/4 |
| Continuous blend | 9/9 | 4/4 |

Confusion matrix rows are true classes and columns are predicted classes. Both axes use usable, partially usable, and not usable.

| Policy | True usable row | True partial row | True failure row |
|---|---|---|---|
| Original Isolation Forest | 42, 5, 8 | 4, 12, 11 | 1, 0, 12 |
| Raw calibrated | 44, 5, 6 | 4, 11, 12 | 1, 0, 12 |
| Log + robust | 43, 6, 6 | 6, 12, 9 | 1, 0, 12 |
| Log + bounded | 44, 8, 3 | 6, 12, 9 | 5, 1, 7 |
| Integrity only | 44, 3, 8 | 9, 10, 8 | 6, 2, 5 |
| Native level only | 41, 9, 5 | 4, 16, 7 | 0, 3, 10 |
| Continuous blend | 42, 7, 6 | 6, 13, 8 | 0, 0, 13 |

### Ranking versus cutoff effects

![Failure ranking at KD1LE and N5BRG](figures/cross-station-rf/anomaly_failure_rankings.png)

The raw cutoff control preserves the score order at all 11 sites. The log and robust representation changes ordering in 7/11 folds, the bounded full representation in 11/11, integrity in 9/11, native level in 11/11, and the blend in 9/11. These counts compare all recordings within each site, including ties. N5BRG is the only failure site with both classes and can support a within-site failure ROC AUC. The original, raw cutoff, unbounded log, integrity, and blend all reach 1.000 there. Bounded full features fall to 0.813 and native level falls to 0.125. The blend's added N5BRG false rejections therefore reflect the operating point at a site where the failure ordering already works.

KD1LE has no held-out valid comparator. For that site the figure uses the median fraction of pooled, inner held-out valid scores below a failure score, with half credit for ties. It rises from 0.829 to 0.841 for the blend. Integrity alone falls to 0.659. This comparison describes how scores transfer onto training-calibration scales. It is not a KD1LE ROC estimate.

## C. Exploratory imported-data transfer

The source contrast changes only which folder-labeled records enter the fixed balanced logistic first stage. Each fold uses the same confirmed stage-two fit and a stage-one threshold of 0.5. Existing observation ID, source checksum, and RF fingerprint exclusions apply before subsetting the imports. The eligible pools provided 73 valid and 18 failed imports on every fold. No synthetic examples enter these fits or tests.

| Fixed logistic training pool | Failure recall | Failure precision | Failure F2 | False rejection | Macro F1 | Partial F1 |
|---|---:|---:|---:|---:|---:|---:|
| Confirmed only | 0/13 | 0.000 | 0.000 | 0/82 (0.0%) | 0.441 | 0.542 |
| Confirmed + valid imports | 0/13 | 0.000 | 0.000 | 0/82 (0.0%) | 0.441 | 0.542 |
| Confirmed + failed imports | 13/13 | 0.765 | 0.942 | 4/82 (4.9%) | 0.759 | 0.615 |
| Confirmed + all imports | 13/13 | 0.929 | 0.985 | 1/82 (1.2%) | 0.796 | 0.615 |

The two pools containing imported failures detect 9/9 at KD1LE and 4/4 at N5BRG. At N5BRG, logistic failure AUC is 0.000 with either of the first two pools and 1.000 when imported failures are added. The cutoff stays fixed, confirming a ranking change. Failure-import-only false rejections occur at KE9SA (2/7 valid), N5BRG (1/4), and W7LUX (1/9). Adding all imports leaves one false rejection at N5BRG. The confusion matrices are `[[46,9,0],[11,16,0],[6,7,0]]` for the first two rows, `[[43,9,3],[10,16,1],[0,0,13]]` with imported failures, and `[[45,9,1],[11,16,0],[0,0,13]]` with all imports. The earlier tuned imported logistic policy used training-selected cutoffs and detected 12/13 with 0/82 rejections. These fixed-cutoff results are a separate contrast. [Earlier supervised failure-recall study](SUPERVISED_FAILURE_RECALL.md)

![Imported feature ranges and held-out supervised score shifts](figures/cross-station-rf/imported_feature_and_score_shift.png)

Dots are medians, ranges are observed min–max, and right-side numbers are the nonmissing counts. Imported failures have median native RMS 0.00103 and median noise PSD −92.3 dB in native units per Hz. The imported valid medians are 0.0202 and −64.9 dB, respectively. The imports add examples with low native level and some substantial zero runs. Their longest zero-run maximum is 3,307 s, below the confirmed N5BRG failure range of 51,161–86,354 s. All 18 imported failures have complete compact features, while three of four confirmed N5BRG failures lack compact measurements. The imports provide evidence about low signal and shorter interruptions, while day-long near-flat recordings remain specific to the confirmed failure sample. These are feature signatures, with failure cause and types of interference unresolved.

In the N5BRG fold, using imported failures changed the mean longest-zero-run contribution to the failure logit relative to confirmed in-fit valid recordings from −1,000 to +12 logit units. Repeated run and zero fraction changed from strongly negative contributions to positive ones as well. The KD1LE fold's mean noise PSD contribution rose from +0.30 to +1.85. The fixed model and weight method therefore responded to adding failure examples through changed fitted feature effects rather than an adjusted cutoff. The ablation does not establish that the added labels or any particular physical mechanism transfer independently of station.

### Local provenance audit

All 91 imports have declared source hashes, paths and start/end fields. There are 91 distinct declared hashes. Station, station primary key, nominal frequency and reviewer details are blank. The basenames all follow generic channel-style naming. No path contains an explicit MHz value or a PSWS station ID token. The declared absolute sources were unavailable in this environment. One basename occurs under local raw or extracted data, but this generic channel name cannot establish identity. The confirmed CSV rows have no source hashes to join on, and none of the import hashes matches the available local raw sidecars or source-map configuration. No exact observation ID or feature fingerprint is shared. These checks cannot verify physical-site separation or frequency. The lab needs to supply a checksum-to-recording crosswalk with acquisition metadata before independent-site claims are possible.

## Decision and reproduction

Retain the original Isolation Forest as the confirmed-site reference. The continuous blend and unbounded log representation merit a prospective comparison with locked rules. In this reused cohort, the blend's gain includes one additional failure from an already studied site, and false rejection still varies sharply by station. Independent new failure sites and a verified import crosswalk are the priority.

Use the locked Python 3.12 environment and the saved augmented tuning outputs. The runner refuses a mismatched dataset or an existing output directory. [Historical study reproduction](OBSERVATION_MODEL_OPTIMIZATION.md#augmented-reproduction-and-artifacts)

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
CUDA_VISIBLE_DEVICES="" uv run --locked --no-sync python scripts/benchmark_cross_station_rf.py \
  --csv data/processed/training_dataset_augmented_80.csv \
  --prior-study results/model-optimization/augmented-tuning-10mhz \
  --out results/model-optimization/cross-station-rf-final \
  --include-exploratory
```

- `model_metrics.csv`, `per_site_metrics.csv`, `confusion_matrices.json`, and `rankings_by_site.csv` contain the complete comparison.
- `calibration.csv` and `blend_weights.csv` record the training-side budgets, cutoffs, and weights.
- `training_source_counts.csv`, `source_feature_distributions.csv`, `logistic_feature_effects.csv`, and `import_provenance.json` record the source sensitivity and aggregate provenance audit.
- `manifest.json` records checksums and runtime versions. Keep `predictions.csv` and the run directory local because they contain observation IDs.

Regression tests cover label-blind fitted transforms, missing and zero bandwidth denominators, and continuous weights under unequal site drift. The audit verified one held-out prediction per confirmed observation for each of the 11 policies, adherence to the inner rejection budgets, and reference decision and score parity. All 15 output files matched byte for byte across normal and CUDA-hidden runs. The full locked test suite passed 106 tests in each CUDA mode. Ruff, compilation, and the Git diff checks passed. Both suites emitted the existing Starlette TestClient/HTTPX deprecation warning.
