# PSWS Digital RF ingestion audit

## Reproduce the W7LUX build

Use Python 3.12 and the locked dependencies. The dashboard CSV is the project team's original export described in the [CSV pilot guide](CSV_PILOT_README.md). The build can run without `--dashboard` and flags the missing reconciliation in the report.

```bash
uv sync --python 3.12 --locked --extra drf --extra dev
source .venv/bin/activate

rf-quality ingest --station S000068 --start 2026-10-01 --end 2026-10-01 \
  --frequency 10 --max-mb 100 --out data/raw
archive=data/raw/S000068_2026-10-01_2026-10-01_ed56d63d2ac8.zip
mapping=configs/psws-w7lux-185810.json
dashboard=data/processed/training_dataset.csv

rf-quality psws-build --archive "$archive" --observation-map "$mapping" \
  --dashboard "$dashboard" --seconds 60 --stride-seconds 60 \
  --out results/psws-ingestion/w7lux-185810-window-review
```

Set `PSWS_WINDOW_RUNS` to the output directory in the dashboard checkout and open **I/Q windows**. Save the exported window reviews as `data/labels/w7lux-185810.csv`. Follow the [dashboard instructions](../../dataclassification-dashboard/README.md) and the [annotation guidelines](ANNOTATION_GUIDELINES.md).

Rerun with the same archives, mapping and window settings to reproduce the reviewed dataset and QC. Use a fresh output directory.

```bash
rf-quality psws-build --archive "$archive" --observation-map "$mapping" \
  --dashboard "$dashboard" --seconds 60 --stride-seconds 60 \
  --reviews data/labels/w7lux-185810.csv --out results/psws-ingestion/w7lux-185810-reviewed
```

Pass `--reviews` once per CSV when reviewers export independently. Provide all decisions for the audited build together. Archive bytes, the download sidecar, source mapping, dashboard CSV, review CSVs and window settings together specify the run. If the server republishes different ZIP bytes, verify the new capture and update the source mapping before using it.

The standalone `review-gallery` and `label-template` commands still produce legacy direct-window CSVs. The audited importer accepts legacy `0` (usable), `1` (poor), and blank template rows, and requires at least one binary decision in a legacy file. Each binary row needs a reviewer ID, UTC timestamp and rationale. Use `psws-build --reviews` for the versioned dashboard export.

## Identity, labels and QC

- The observation map binds each archived observation root to its ZIP SHA-256 and the original PSWS observation ID, station, physical site, UTC start and end, instrument, frequency, sample rate and source references. For additional ZIPs, repeat `--archive` and add entries to the map after checking the public observation record and physical-site evidence. Station IDs and dashboard primary keys come from their respective sources. Co-located nodes should share the mapped `physical_site`. The existing station holdout uses the NPZ station ID, so a multi-node site needs a physical-site grouping step before evaluating a site holdout.
- Dashboard reconciliation uses the original observation ID and checks station name, nominal UTC start and end, frequency and instrument type. Missing dashboard matches are flagged. Duplicate matching IDs, conflicting identity, missing mapped roots, mismatched ZIPs or malformed requested inputs fail the run with a QC report and a nonzero exit code.
- Windows are fixed-length complex I/Q on a grid anchored at the first recorded sample. The audited workflow accepts a single complex subchannel per selected channel and a uniform sample rate per dataset. Grape frequency metadata units are declared in the source map and checked against the mapped frequency. The manifest uses half-open sample intervals and gives exact internal gaps independently of the window cap. It also records actual first and last sample times and the start offset from the nominal observation. Dashboard end times are recorded at minute precision, so the audit does not derive a loss count beyond the last recorded sample.
- Dashboard observation labels are retained as observation metadata. Observation exports use `target_usable = 1` for usable. Window targets use `0` for usable and `1` for poor. Missing or unreadable windows are excluded from the dataset and recorded in QC.

| File | Contents |
|---|---|
| `window_review_manifest.json` | The `psws-window-review-v1` bundle entry point. It includes the producer, label mapping and SHA-256 of each of the four files below. It is published after a successful build. |
| `qc_report.json` | Input and output hashes, source and per-file manifests, dashboard matches and outstanding IDs, sample coverage, exact gap intervals, window counts, label counts, dependency versions and model-input schema. Also records failures and incomplete coverage when the window cap is reached. |
| `window_gaps.csv` | Rejected candidate windows, sample positions and read failures, with a distinction between indexed sample gaps and other unreadable I/Q. |
| `windows.json` | Generated window IDs, source and physical site, UTC time, sample positions, per-window signal and feature hashes, and any supplied review evidence. |
| `windows.npz` | Unnormalized float32 I/Q `(N, 2, T)` in I-then-Q order, ordered float32 waveform features `(N, 22)`, labels, IDs and UTC epoch timestamps. The build reloads it and checks its serialized arrays. |

### Window contract

- `windows.json` rows correspond to `windows.npz` in the same order. `observation_id` is the original PSWS ID represented as a string. `window_id` is the exact opaque ID emitted by the source build, currently `psws:<observation_id>:<channel>:<sample_count>:<sample_index>`. The sample interval is `[sample_index, sample_index + sample_count)`, in Digital RF sample indices since the Unix epoch. Rows include `station_id`, `station_name`, `physical_site`, `channel`, `subchannel` (0), `sample_rate_hz`, `timestamp_unix`, `archive_sha256` and `iq_sha256`. The waveform checksum hashes the ordered `(2, T)` I-then-Q array as little-endian float32 in C order. Source record URLs, archive root and acquisition QC are in the report's matching observation entry.
- A v1 CSV row has `schema_version=psws-window-review-v1`, `review_status=reviewed`, and `label_source=human`. It repeats `window_id`, `observation_id`, `station_id`, `station_name`, `physical_site`, `channel`, `subchannel`, `sample_index`, `sample_count`, `archive_sha256` and `iq_sha256`. It supplies the textual `label` (`usable`, `poor` or `uncertain`), `reviewer`, `reviewed_at_utc` (ISO 8601 with UTC offset), `reason` and `reviewer_notes`. At least one of reason and notes is required. An empty v1 export or an omitted window leaves the model label at `-1`. A blank label on an explicit v1 decision is invalid.
- The importer rejects unknown window IDs, stale identity or checksum bindings, invalid review metadata, and repeated decisions from the same reviewer for the same window, including repeats across files. Reviewer identity is compared after trimming and case-folding. A valid binary decision receives a target only if all supplied reviewers for that window agree. An uncertain decision leaves the target at `-1`. Any disagreement, including binary versus uncertain, leaves the target at `-1` and adds the window ID to the QC conflict list. The window rows preserve each decision and the originating CSV filename and checksum. QC counts unreviewed, reviewed, uncertain and conflicting windows separately.
- Supervised evaluation selects binary targets. Review provenance stays in JSON. The NPZ carries assigned targets in its labels array. Signals, waveform-derived features and their hashes are independent of the supplied decisions.

## Observed results

The public PSWS API supplied a 13,100,086-byte ZIP with SHA-256 `5b01b5cc1520c370364ff04bbece41581981dc7114ca37c3c12f7488afbb74fb`. The ZIP contains an `OBS2026-10-01T00-00/ch0` tree. The public observation record identifies it as `185810`, station `S000068`, callsign `W7LUX`, recording at 10 samples/s and 10 MHz. The physical site ID `W7LUX-DM45dc` uses the PSWS callsign and grid. The dashboard SHA-256 is `bab5e32406813fa6154e6b0aa050409f6ce243e3881cfd2154e591e8dc208a67`. Its row `185810` agrees on the checked fields and reports `usable` at observation level. [PSWS observation record](https://pswsnetwork.eng.ua.edu/observations/select_download_range/185810/) · [PSWS station listing](https://pswsnetwork.eng.ua.edu/stations/stations/?sort=-elevation)

| Measurement | Result |
|---|---|
| First and last recorded samples, UTC | `2026-10-01 00:00:17.300` and `23:59:17.800` |
| Sample span and recorded samples | 863,406 sample positions, 862,028 recorded |
| Internal gap | 1,378 samples, `00:13:00.000` through `00:15:17.800` UTC, end exclusive |
| Complete 60 s candidates | 1,439, of which 4 intersect the gap and 1,435 were emitted |
| Model inputs | `(1435, 2, 600)` float32 I/Q and `(1435, 22)` float32 features, with the canonical `FEATURE_NAMES` |
| Reviewed window labels | 0 binary decisions, 1,435 unknown windows |

The original reader treated the Digital RF last sample as exclusive. The updated reader uses the documented inclusive bound, and a generated recording test exercises a window ending exactly at that sample. The real-archive test re-extracts all 1,435 feature vectors and compares them to the saved rows. Serial extraction and a two-worker Dask build of the real archive produced identical I/Q and features, including an identical NPZ hash `fdcea6cc7c131aa9b0d98cbf599c90b1ace5e4feeb9ffada86c215c632f05e76` in the locked environment. [Digital RF reader source](https://github.com/MITHaystack/digital_rf/blob/afb3e6deaf3513c63a1c0474a94f35b303279912/python/digital_rf/digital_rf_hdf5.py)

The other 62 dashboard observation IDs have no verified archive in this run. Their availability was not checked. No direct human window reviews were available for `185810`. The label import and rejection paths were tested with generated Digital RF and test-only decisions. This one-station run establishes ingestion and feature reproducibility. Evaluating quality classification requires independently reviewed real windows across sites.

```bash
PSWS_TEST_ARCHIVE="$archive" python -m pytest -q tests/test_psws_audit.py
```

The real-data test uses the pinned W7LUX ZIP from `PSWS_TEST_ARCHIVE` or its default path under `data/raw/`. It skips when neither is available and fails if an explicitly provided archive is missing or differs from the mapped capture. The test uses the dashboard CSV when present. No tests download data. The original synthetic and mocked tests remain runnable independently.

The local `w7lux-185810-window-review` bundle retains all 1,435 unlabeled windows and has the same `windows.npz` SHA-256 as `w7lux-185810-verified`. The dashboard's cross-repository test used the local raw ZIP and verified NPZ, exported six test-only decisions, and imported them with the actual `psws-build` command. It checked the unchanged observation exports, recorded gaps, and exact I/Q, feature and window identity arrays. The review round trip produced one usable and one poor target, with uncertainty and reviewer disagreement preserved in QC. The raw ZIP and derived artifacts stayed in ignored directories.

The full ML suite passed all 57 tests. The sandbox denied sends on asyncio's socketpair, so the test process and its subprocesses used a temporary event-loop timer to wake the selector for FastAPI tests. The timer was supplied from outside the checkout for this test run. Ruff and Python compilation checks passed.
