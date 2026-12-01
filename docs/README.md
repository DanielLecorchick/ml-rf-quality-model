# Documentation

Start with the [project README](../README.md) for installation and a smoke test that uses generated data. Commands in these guides run from the repository root.

## Observation research

| Document | Purpose |
|---|---|
| [CS523 executive summary](EXECUTIVE_SUMMARY_AUGMENTED_10MHZ.md) | Final comparison of the original reference, robust Isolation Forest and continuous blend, with station results and aggregate figures |
| [Observation model optimization](OBSERVATION_MODEL_OPTIMIZATION.md) | Confirmed-site calibration, supervision and hybrid tuning, WI6P error analysis, and the earlier binary optimization study |
| [Supervised failure-recall diagnosis](SUPERVISED_FAILURE_RECALL.md) | Per-site score and rank replay, feature effects, targeted calibration checks, and the reference-model decision |
| [RF cross-station generalization](CROSS_STATION_GENERALIZATION.md) | Robust RF representations, a continuous anomaly blend, imported-training source sensitivity, and local provenance |
| [Three-class v2 evaluation](V2_THREE_LEVEL_EVALUATION.md) | Label semantics and reproduction for the reviewed v2 export |
| [Binary v1 pilot guide](CSV_PILOT_README.md) and [results](CSV_PILOT_STUDY.md) | Historical 63-record setup, site splits, calendar holdout, and aggregate figures |
| [Model diagnostics and scalability](MODEL_EVALUATION_AND_SCALABILITY.md) | Historical v1 feature and error diagnostics and verified W7LUX preprocessing timings |
| [Research progress](RESEARCH_PROGRESS.md) | Evidence by research question, local performance measurements, and outstanding scientific work |

## Use the software

| Document | Purpose |
|---|---|
| [PSWS ingestion](PSWS_INGESTION.md) | Rebuild the verified W7LUX recording, inspect gaps and window coverage, and import direct review |
| [Annotation guidelines](ANNOTATION_GUIDELINES.md) | Observation and window labels, review provenance, and independent adjudication |
| [Window evaluation](EVALUATION.md) | Train or compare the five window models under station or time splits |
| [Model artifacts](MODEL_ARTIFACTS.md) | Bundle formats, score semantics, version checks, and trusted loading |
| [Local API](LOCAL_API.md) | Binary I/Q and observation feature scoring, simulated alerts, and request examples |

## Verify and reproduce

- [Verification](VERIFICATION.md) records the final checks, commands for the five-model and performance smokes, and historical audit outcomes.
- [Reproducibility](REPRODUCIBILITY.md) explains the lock, runtime, data provenance, and experiment manifests. [Submission reproduction](REPRODUCIBILITY.md#cs523-submission-reproduction)
- [Data conventions](../data/README.md) describes local datasets, labels, and the boundary for sharing aggregate results.
- [Experiment configuration](../configs/README.md) describes the example grid and W7LUX source mapping.
