# Research progress

The dashboard export provides observational PSWS pilot evidence at the whole-observation level. Synthetic window runs measure local software execution. See the [project README](../README.md) for the workflows, the [CSV pilot study](CSV_PILOT_STUDY.md) for the observed results and figures, and the [verification log](VERIFICATION.md) for the execution checks.

| Question | Evidence available | Outstanding work |
|---|---|---|
| **RQ1 — Can we learn RF observation quality reliably?** | Twenty seeded site splits compare majority, logistic regression, XGBoost, and Isolation Forest. A single calendar holdout scores later days with overlapping sites. Held-out site performance varies substantially. | Collect representative sites and dates with poor and usable examples at each frequency. Reserve an independent test set. Join reviewed observations to raw I/Q and compare all five window models under a site- and observation-aware protocol. |
| **RQ2 — Can predictions be fast, interpretable, reproducible, and scalable?** | Local FastAPI validates I/Q shape, extracts RF features, returns scores and thresholds, and reloads trusted bundles. The locked workflow, bundle checksums, test manifests, and local latency, throughput, and peak RSS scripts support reproducibility. | Measure with representative real windows, varied batch sizes, and concurrent clients on target hardware. Evaluate distributed preprocessing separately, validate GPU execution, and evaluate score calibration and decision explanations. |
| **RQ3 — Which RF features predict quality?** | The pilot reports mean XGBoost gain from training fits. Noise spectral density, baseband peak, and amplitude-related features rank highly. Label and frequency sensitivity runs expose substantial confounding. | Test feature-family ablation and ranking stability on independently reviewed, frequency-balanced sites. Audit feature extraction and units against matching waveforms. |
| **RQ4 — Can alerts identify persistent station problems?** | SQLite station history, poor-fraction triggers, deduplication, and cooldown have software tests. Per-station held-out window diagnostics and whole-observation station counts are available. | Collect incident and recovery timelines. Measure event-level recall, false alerts per station-day, time to detection, and sensitivity to insufficient data. Validate delivery against the actual external Vector contract. |
| **RQ5 — How can we obtain and validate labeled data?** | The pilot export has a verified checksum and label source categories. The raw pipeline has label templates, a spectrogram gallery, and gap reporting. Reviewer source is strongly associated with the recorded label in the pilot. | Independently human-review the provisional assistant labels and a shared sample across sources. Document agreement, adjudication, coverage, waveform provenance, and any observation-to-window labeling rules. |

## Synthetic performance measurements

Both benchmarks used the generated fixture of 84 windows with 64 samples per I/Q channel, from seven simulated stations with 12 windows each and seed 42. The NPZ SHA-256 was `3aa5193d50857065d48171af99020423b2cc2b341012953d51a483566ea61ec5`. Measurements used an AMD Ryzen 9 9950X (16 cores, 32 logical CPUs available), Linux 7.0.0-43-generic x86-64, and Python 3.12.3. OpenMP, MKL, and OpenBLAS thread limits were set to one, and CUDA was disabled. The commands and verified JSON checksums are in the [verification log](VERIFICATION.md#final-cleanup).

### Dask preprocessing

Each case ran in a fresh process and timed five calls of 84 windows after one warmup. Timing covers window assembly and feature extraction. Peak process RSS includes NPZ loading. NPZ loading and Digital RF decoding are outside the timed scope.

| Workers | Scheduler | p50 ms per call | p95 ms per call | Windows/s | Peak RSS (MiB) |
|---:|---|---:|---:|---:|---:|
| 1 | Serial | 13.333 | 13.352 | 6,304.0 | 106.1 |
| 2 | Dask threads | 23.542 | 27.747 | 3,392.8 | 111.6 |
| 4 | Dask threads | 28.486 | 29.742 | 2,960.6 | 111.5 |

All three cases reproduced the fixture's feature hash. Serial extraction had the highest throughput on this fixture. Distributed preprocessing and larger workloads remain unmeasured.

### FastAPI and direct model

The local `TestClient` used the saved CPU XGBoost bundle trained on synthetic windows. Each case timed 100 serial calls after five warmups. The endpoint timings include parsing pre-encoded JSON, feature extraction, scoring, and writes to temporary SQLite. Direct model timing starts with loaded I/Q and precomputed features. The ASGI workload runs in process with one client. App creation took 13.2 ms, and peak process RSS across the benchmark was 273.6 MiB.

| Case | Windows per call | p50 ms per call | p95 ms per call | Windows/s |
|---|---:|---:|---:|---:|
| `/predict` | 1 | 2.055 | 2.315 | 484.1 |
| `/predict/batch` | 16 | 21.550 | 23.258 | 738.4 |
| Direct model | 16 | 0.057 | 0.075 | 239,893.8 |

Batching increased windows per second on this local workload. Network transport, concurrent requests, and real PSWS windows remain unmeasured.

## Audit changelog

- Screened compact RF columns within training partitions, added strict input and duplicate checks, and documented physical-site grouping and calendar boundary handling.
- Regenerated the pilot and both sensitivity runs with exact split and feature manifests. Added performance scripts for Dask workers, FastAPI, and direct artifact inference.
- Corrected the locked NumPy/Numba compatibility for MultiROCKET. CI now enforces the lock and runs Ruff, the CSV regressions, Dask parity, and model artifact checks on CPU.
