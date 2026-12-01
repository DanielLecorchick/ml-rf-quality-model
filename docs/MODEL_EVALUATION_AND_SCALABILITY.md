# PSWS model diagnostics and preprocessing scalability

This report covers the historical binary study and the local W7LUX workload. See the [optimization study](OBSERVATION_MODEL_OPTIMIZATION.md) for separately evaluated three-class tuning and WI6P diagnostics.

The observation experiments use the reviewed dashboard export of 63 observations from 12 physical sites and the 20 v1 site-held-out seeds, 42–61. The waveform performance experiment uses 1,435 unlabeled W7LUX I/Q windows from a single observation. The [v1 CSV pilot](CSV_PILOT_STUDY.md) remains the reference for both the original held-out-site and chronological evaluations. The additional diagnostics use the saved site-held-out scores and thresholds. The full-feature ablation refits reproduced those scores, thresholds, and metrics within an absolute tolerance of `1e-12`. The ablations reuse the exact ordered train, validation, and test observation IDs from v1.

## Which models perform best

| Observation model | Mean poor-class F1 ± SD | Mean balanced accuracy ± SD | Mean AP ± SD | Mean false-positive rate | Mean false-negative rate |
|---|---:|---:|---:|---:|---:|
| Isolation Forest | 0.591 ± 0.232 | 0.557 ± 0.133 | 0.681 ± 0.175 | 61.0% | 27.6% |
| XGBoost | 0.487 ± 0.281 | 0.556 ± 0.171 | 0.626 ± 0.234 | 47.5% | 41.3% |
| Balanced logistic regression | 0.445 ± 0.267 | 0.468 ± 0.110 | 0.625 ± 0.234 | 64.7% | 41.7% |
| Majority | 0.146 ± 0.253 | 0.500 ± 0.000 | 0.527 ± 0.231 | 30.0% | 70.0% |

Isolation Forest had the highest mean F1 and average precision (AP). XGBoost had nearly the same mean balanced accuracy, with fewer usable observations flagged as poor and more missed poor observations on average. Isolation Forest F1 ranged from 0.182 to 0.913 across test splits. Seed-level means and sample standard deviations describe the observed variability. Seeds share test observations, so this spread cannot be interpreted as uncertainty from 20 independent experiments. Confusion matrices average per-seed percentages with each true class as its row denominator. Precision–recall plots show each seed's curve, and the majority mean AP gives the mean poor-class prevalence.

## Where predictions fail

- Isolation Forest produced at least one false positive on 28 distinct observations and at least one false negative on 23. Eleven usable observations were flagged on every test appearance. These are observation counts from the error table and can be traced to the original held-out predictions and seeds.
- For the seven sites containing both classes, Isolation Forest's mean balanced accuracy ranged from 0.500 at W7LUX (five observations, one test seed) to 0.696 at KB1HFT (five observations, seven test seeds). The three KD1LE nodes were held out as one site. All 15 of its observations were labeled poor and Isolation Forest missed 38.1% on average across its seven test splits.
- At 10 MHz, 48 observations included both classes. Isolation Forest's mean false-negative rate was 19.3% and its false-positive rate was 61.0%. The five 5 MHz observations came from KD1LE and were all poor. Isolation Forest missed 85.7% on average over seven appearances of that site. The 15 MHz stratum contained ten poor observations across two sites. These strata cannot isolate band effects from site or class composition.
- The nine assistant-reviewed and 16 human-retained observations were all usable. Filtering assistant-reviewed rows from the same fixed test predictions increased Isolation Forest mean F1 by 0.036 and mean AP by 0.084. Using only the 38 human-reviewed rows increased them by 0.133 and 0.233. All 29 poor labels came from that human-reviewed cohort. These are paired changes in evaluation population with fixed models and decisions. Comparing reviewer agreement would require independent reviews on a shared set of observations.

Site, frequency, and source summaries compute metrics separately per seed and give eligible seeds equal weight. The CSVs report distinct held-out observations and both class counts alongside the number of eligible seeds. FPR requires usable examples and FNR requires poor examples. Balanced accuracy and AP require both classes. Blank metrics denote insufficient class or split support.

## Which feature families matter

Each configuration reruns the v1 estimators and preprocessing with fixed hyperparameters. All compact candidates present in the reviewed CSV are eligible. The train-only screen drops features with fewer than two distinct observed training values, then ablations remove the named family. Logistic regression fits its imputer and scaler on the training rows. Isolation Forest fits its imputer, scaler and model on acceptable training rows. XGBoost handles missing values natively. Learned cutoffs are selected on validation for each seed and configuration. The majority control uses a fixed cutoff of 0.5. Station IDs, nominal frequency, label sources and other metadata stay outside the feature matrix.

| Removed family | Isolation Forest Δ F1 | XGBoost Δ F1 | Logistic regression Δ F1 |
|---|---:|---:|---:|
| Amplitude and power | +0.002 | +0.007 | −0.029 |
| Frequency and bandwidth | −0.086 | +0.011 | +0.031 |
| Spectral and noise | −0.071 | −0.085 | −0.062 |
| Continuity and acquisition | −0.006 | −0.048 | −0.013 |

Deltas are paired against the full model on the same seed. Removing spectral and noise features reduced F1 for all three learned models. Frequency and bandwidth removal produced the largest Isolation Forest F1 drop. For XGBoost, spectral and noise removal reduced F1 by 0.085 and balanced accuracy by 0.040 while AP increased by 0.022. Ranking and thresholded performance can respond differently to the same feature removal. These descriptive results leave the v1 model choices intact. Correlated predictors and site, receiver, band, propagation, and label confounding limit causal interpretation.

The names below omit the shared `feature__` prefix. The generated membership manifest records the full names, columns present in the export, and the exact ordered columns fitted on each seed and configuration.

| Family | Compact feature members |
|---|---|
| Amplitude and power | `amplitude_kurtosis_mean`, `crest_factor_db_mean`, `mean_component_power_fraction_mean`, `peak_amplitude_native_mean`, `power_db_native_mean`, `rms_native_mean` |
| Frequency and bandwidth | `fft_bin_width_hz_mean`, `peak_baseband_hz_mean`, `received_bandwidth_99_hz_mean` |
| Spectral and noise | `above_noise_bin_fraction_mean`, `noise_psd_db_native_per_hz_mean`, `signal_detected_proxy_mean`, `signal_presence_fraction_valid_min_channel`, `spectral_contrast_db_mean`, `spectral_entropy_mean`, `spectral_flatness_mean`, `spectral_region_count_mean` |
| Continuity and acquisition | `longest_gap_seconds_worst`, `longest_repeated_run_seconds_worst`, `longest_zero_run_seconds_worst`, `max_step_over_rms_mean`, `missing_fraction_worst`, `nonfinite_fraction_mean`, `nonfinite_sample_fraction_worst`, `repeat_pair_fraction_mean`, `unreadable_samples_worst`, `zero_fraction_mean` |

The spectral and noise family groups signal-detection and presence proxies with the summaries that characterize signal relative to noise. Continuity and acquisition includes steps, repeats, zero runs, gaps and unreadable or nonfinite samples. The groupings were defined from the allowlisted schema before fitting.

## When Dask helps or hurts

This local run used the verified W7LUX PSWS NPZ for observation `185810`. Each case processed the same 1,435 windows with 600 samples per I/Q channel, one warmup, and 15 timed repetitions in a fresh process. The serial case and all Dask threaded cases emitted bit-identical arrays of 22 waveform features and matched the features saved in the NPZ. Assembly and extraction timings include in-memory window assembly and the scheduler work. NPZ load and validation took 18.1–18.4 ms per case and are timed separately. Peak RSS covers the entire case process, including imports, the initial NPZ load, and warmup.

| Configuration | Total timed seconds (15 repeats) | Median ms per batch | P95 ms per batch | Windows/s | Peak RSS (MiB) |
|---|---:|---:|---:|---:|---:|
| Serial | 4.435 | 295.7 | 296.9 | 4,853.3 | 126.8 |
| Dask, 2 threads | 8.279 | 549.3 | 600.1 | 2,600.0 | 144.0 |
| Dask, 4 threads | 9.408 | 622.4 | 650.0 | 2,288.0 | 142.0 |
| Dask, 8 threads | 9.620 | 637.9 | 660.0 | 2,237.5 | 143.6 |

The fastest Dask case ran at about 54% of serial throughput. The timing is consistent with overhead for many short per-window tasks. This experiment did not profile the scheduler or measure a workload where threading helps. The P95 comes from 15 repeats, and the cases ran sequentially on one host. DRF decoding, network transfer, distributed workers, sustained production throughput, and prediction quality are outside this measurement.

Environment was AMD Ryzen 9 9950X with 32 logical CPUs available, Linux x86-64, Python 3.12.3, NumPy 2.3.5, SciPy 1.17.1, and Dask 2026.8.0. OpenMP, MKL and OpenBLAS thread limits were set to one. The NPZ SHA-256 was `fdcea6cc7c131aa9b0d98cbf599c90b1ace5e4feeb9ffada86c215c632f05e76`. See the [PSWS ingestion audit](PSWS_INGESTION.md) for archive identity, sample rate and window provenance.

## Reproduce

Obtain the reviewed CSV through the [v1 pilot guide](CSV_PILOT_README.md) and the verified NPZ and QC report through the [PSWS ingestion audit](PSWS_INGESTION.md). The reviewed CSV SHA-256 must be `bab5e32406813fa6154e6b0aa050409f6ce243e3881cfd2154e591e8dc208a67`. Use a separate output directory for new runs. If the v1 benchmark used a custom physical-site map, give both analysis scripts its original `--site-map` file.

```bash
uv sync --python 3.12 --locked --extra all --extra dev
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

CSV=data/processed/training_dataset.csv
BASELINE=results/model-evaluation/v1-reference
OUT=results/model-evaluation
W7LUX=results/psws-ingestion/w7lux-185810-verified

# Use the existing verified v1 directory as BASELINE if available.
uv run --locked --no-sync python scripts/benchmark_dashboard_csv.py \
  --csv "$CSV" --out "$BASELINE" --seeds 20
uv run --locked --no-sync python scripts/diagnose_dashboard_csv.py \
  --csv "$CSV" --baseline "$BASELINE" --out "$OUT/diagnostics"
uv run --locked --no-sync python scripts/benchmark_dashboard_ablation.py \
  --csv "$CSV" --baseline "$BASELINE" --out "$OUT/ablation"
uv run --locked --no-sync python scripts/benchmark_dask.py \
  --data "$W7LUX/windows.npz" --qc-report "$W7LUX/qc_report.json" \
  --workers 1 2 4 8 --repeats 15 --out "$OUT/w7lux-dask.json" --figure "$OUT/w7lux-dask.png"

```

`diagnostics/research_report.md` links the confusion matrices, per-seed precision–recall curves, variability figure and error plots. Its CSVs include frequency crossed with physical site, paired label-source sensitivity, and errors by distinct observation. `ablation/research_report.md` links the paired F1, balanced accuracy, and AP comparison figures. Its split metrics and summary contain paired deltas, seed counts, and sample standard deviations. The JSON manifests identify the inputs and environment. The Dask JSON contains raw repeat times, separate NPZ load timing, memory, selected-window and output hashes, and dependency versions. All generated results stay under ignored `results/` paths.
