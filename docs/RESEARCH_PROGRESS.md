# Research progress

The strongest current observation evidence is the confirmed 10 MHz site holdout from the augmented export. The historical binary pilot and the generated-window software measurements answer separate questions. The [documentation index](README.md) links each study and the [verification log](VERIFICATION.md) records the execution checks.

| Question | Evidence available | Outstanding work |
|---|---|---|
| **RQ1 — Can we learn RF observation quality reliably?** | The original two-stage Isolation Forest remains the reference on the 95 confirmed observations. On this reused cohort the robust forest reduces false rejection from 19 to 15 among 82 valid recordings, and the continuous blend detects 13/13 failures with 14 false rejections. The binary v1 pilot retains its grouped and calendar evaluations. | Collect independently reviewed failures from additional sites, recover imported recording provenance, and reserve an untouched site/date test. Join reviewed observations to raw I/Q and compare the five window models with direct window labels. |
| **RQ2 — Can predictions be fast, interpretable, reproducible, and scalable?** | FastAPI serves trusted I/Q and dashboard-feature bundles. Feature requests enforce each artifact's training schema and return the model ID, validation threshold, decision margin, and score semantics. Both feature bundles reproduced the original held-out scores after reload. Serial ASGI benchmarks measured single and batched inference. | Measure with representative real windows, varied batch sizes, and concurrent clients on target hardware. Evaluate distributed preprocessing separately, validate GPU execution, and evaluate score calibration and decision explanations. |
| **RQ3 — Which RF features predict quality?** | The binary pilot reports training-fit XGBoost gain and paired feature-family ablations. In the cross-station study, native-level anomalies were more sensitive to KD1LE failures and integrity anomalies were more sensitive to N5BRG failures. The blend rejected six of eight WI6P recordings. The original rejected eight. | Audit receiver gain and feature units against matched RF recordings. Test ranking stability and site shift on independently reviewed, frequency-balanced sites. |
| **RQ4 — Can alerts identify persistent station problems?** | A loopback demo aggregated simulated feature predictions by station, emitted an alert at two poor observations out of three, deduplicated a replay, suppressed an event within cooldown, and emitted again after cooldown. I/Q and simulated feature histories are isolated. | Collect incident and recovery timelines. Measure event-level recall, false alerts per station-day, time to detection, and sensitivity to insufficient data. Validate delivery against the actual external Vector contract. |
| **RQ5 — How can we obtain and validate labeled data?** | The pilot export has a verified checksum and label source categories. The raw pipeline has label templates, a spectrogram gallery, and gap reporting. Reviewer source is strongly associated with the recorded label in the pilot. | Independently human-review the provisional assistant labels and a shared sample across sources. Document agreement, adjudication, coverage, waveform provenance, and any observation-to-window labeling rules. |

The submission report also provides warm stage-one scoring latency for the three principal observation models. The Dask and binary API measurements below cover different workloads. [CS523 executive summary](EXECUTIVE_SUMMARY_AUGMENTED_10MHZ.md) · [Historical optimization](OBSERVATION_MODEL_OPTIMIZATION.md)

## Synthetic performance measurements

Both benchmarks used the generated fixture of 84 windows with 64 samples per I/Q channel, from seven simulated stations with 12 windows each and seed 42. The NPZ SHA-256 was `3aa5193d50857065d48171af99020423b2cc2b341012953d51a483566ea61ec5`. Measurements used an AMD Ryzen 9 9950X (16 cores, 32 logical CPUs available), Linux 7.0.0-43-generic x86-64, and Python 3.12.3. OpenMP, MKL, and OpenBLAS thread limits were set to one, and CUDA was disabled. The commands and verified JSON checksums are in the [verification log](VERIFICATION.md#final-cleanup).

### Dask preprocessing

Each case ran in a fresh process and timed five calls of 84 windows after one warmup. Timing covers window assembly and feature extraction. Peak process RSS includes NPZ loading. NPZ loading and Digital RF decoding are outside the timed scope.

| Workers | Scheduler | p50 ms per call | p95 ms per call | Windows/s | Peak RSS (MiB) |
|---:|---|---:|---:|---:|---:|
| 1 | Serial | 13.333 | 13.352 | 6,304.0 | 106.1 |
| 2 | Dask threads | 23.542 | 27.747 | 3,392.8 | 111.6 |
| 4 | Dask threads | 28.486 | 29.742 | 2,960.6 | 111.5 |

All three cases reproduced the fixture's feature hash. Serial extraction had the highest throughput on this fixture. A separate workload used the verified W7LUX recording. Distributed execution remains unmeasured. [W7LUX scalability study](MODEL_EVALUATION_AND_SCALABILITY.md#when-dask-helps-or-hurts)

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

## Observation feature serving evaluation

### Verified functionality

RQ2 is supported by the locked export and reload workflow, artifact-bound input schema,
and explicit decision threshold and score semantics. The preselected seed-42 XGBoost
and Isolation Forest bundles reproduced the saved validation threshold and all 25
held-out scores for their split. The API verified direct-score parity using fixtures
and serves both models without an I/Q artifact. The full 63-observation pilot and both
sensitivity runs reproduced all predictions, thresholds, and non-timing metrics.

The loopback simulation provides preliminary RQ4 evidence for the mechanics of
station aggregation. Two poor predictions and one acceptable prediction caused
a local event at the configured threshold. A replay left the station count unchanged.
A further poor prediction during cooldown updated history without a new alert. Another
poor prediction after cooldown produced the second event. Simulated alerts use a
dedicated SQLite database and observational pilot predictions are score-only.

### Experimental performance

The two serial ASGI runs used FastAPI `TestClient`, 100 calls after five warmups per
case, batches of 16, and pre-encoded JSON. The feature workload used the first 16
held-out observations from the verified dashboard CSV and preselected grouped split 42.
The I/Q workload used the 64-sample synthetic fixture and its saved CPU XGBoost bundle.
Direct calls start with ordered feature matrices or precomputed I/Q features. Feature
requests include schema validation and JSON conversion with monitoring disabled.
I/Q requests include feature extraction and writes to temporary SQLite.

Measurements used an AMD Ryzen 9 9950X with 32 logical CPUs available, Linux
7.0.0-43-generic x86-64 and Python 3.12.3. OpenMP, MKL, and OpenBLAS were limited
to one thread and CUDA was disabled. Peak process RSS was 201.2 MiB for the combined
XGBoost run and 179.8 MiB for the feature-only Isolation Forest run. These are
whole-process high-water marks.

| Workload | Items per call | p50 ms | p95 ms | Predictions/s |
|---|---:|---:|---:|---:|
| XGBoost features, direct single | 1 | 0.045 | 0.052 | 21,368 |
| XGBoost features, direct batch | 16 | 0.050 | 0.057 | 301,128 |
| XGBoost `/predict/features` | 1 | 0.641 | 0.902 | 1,504 |
| XGBoost `/predict/features/batch` | 16 | 0.989 | 1.160 | 15,943 |
| Isolation Forest features, direct single | 1 | 1.715 | 1.954 | 572 |
| Isolation Forest features, direct batch | 16 | 1.727 | 1.919 | 9,113 |
| Isolation Forest `/predict/features` | 1 | 2.423 | 2.662 | 407 |
| Isolation Forest `/predict/features/batch` | 16 | 2.815 | 3.084 | 5,614 |
| XGBoost I/Q, direct batch | 16 | 0.057 | 0.072 | 264,961 |
| XGBoost `/predict` | 1 | 2.058 | 2.353 | 479 |
| XGBoost `/predict/batch` | 16 | 22.125 | 24.994 | 709 |

The benchmark records the data SHA-256, artifact IDs, manifest and payload hashes,
library versions, and workload details. The Uvicorn loopback demo verified HTTP
behavior separately. The timings above exclude socket transport and concurrent load.
See [reproduction commands and report hashes](VERIFICATION.md#feature-serving-and-station-demo).

### Scientific limitations and remaining work

The 63-observation observational pilot has limited site, date, frequency, and reviewer
coverage. XGBoost's probability estimate is uncalibrated, and Isolation Forest returns
a signed anomaly score. The threshold and margin explain the classification rule.
Feature attribution and calibrated uncertainty require separate evaluation. Repeat
serving measurements with representative payloads, multiple clients, and target
deployment hardware to assess scaling.

Simulated station events verify the alert logic. Real-world alert utility requires
independently reviewed incident and recovery timelines, event-level recall, false
alerts per station-day, and time-to-detection estimates. External Vector authentication
and payload contracts remain unverified.
