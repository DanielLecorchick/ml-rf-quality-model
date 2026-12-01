# Local scoring API and station alerts

FastAPI provides loopback scoring and local SQLite station events. Window and observation feature
bundles both use binary output contracts. The three-class evaluator is a research workflow.

Use the full project installation or install the XGBoost and serving extras with
`uv sync --python 3.12 --locked --extra serve --extra xgboost`. The [smoke test](../README.md#install-and-run-a-private-data-free-smoke-test)
creates the trusted window bundle and synthetic I/Q used below. Activate the environment before
using the bare `rf-quality` and `python` commands.

Start on loopback only:

```bash
rf-quality serve \
  --model results/smoke/seed-42/xgboost/artifact \
  --alert-db results/local_alerts.sqlite --port 8000 \
  --min-windows 5 --poor-fraction 0.6 \
  --history-windows 20 --cooldown-seconds 3600
```

Available routes:

- `GET /health` and `GET /model` for service/model metadata.
- `POST /predict` for one observation; `POST /predict/batch` for 1–64 observations.
- `GET /stations/{station_id}` for recent local station health.
- `GET /alerts?limit=100` for local SQLite event history.
- `GET /docs` for FastAPI's interactive OpenAPI documentation.

Request body (`POST /predict`):

```json
{"station_id":"S000028", "window_id":"S000028:2026-11-16:1200", "i":[0.1,0.2], "q":[0.1,0.2]}
```

**Important:** The two shown samples are only illustrative. The real `i` and `q` arrays must
contain exactly the **trained window length** (e.g., 600 samples per channel), with finite numeric
values, or the API returns HTTP 422. It extracts the 22 RF features automatically; raw Digital RF
files must first be decoded into I/Q windows. The optional `window_id` should be unique per
station/window to suppress accidental repeated alert counts.

Example client using an already prepared NPZ:

```python
import numpy as np
import requests
with np.load("data/processed/smoke.npz", allow_pickle=False) as d:
    signal = d["signals"][0]
    payload = {"station_id": str(d["station_ids"][0]),
               "window_id": str(d["window_ids"][0]),
               "i": signal[0].tolist(), "q": signal[1].tolist()}
print(requests.post("http://127.0.0.1:8000/predict", json=payload, timeout=15).json())
```

Alert policy uses a sliding window of the latest `history_windows` station predictions and emits
an event when at least `min_windows` exist and the predicted poor fraction meets or exceeds
`poor_fraction`. A cooldown suppresses repeated events. `window_id` deduplication is persisted
in the local SQLite database. Operational deployment requires authentication, centralized data
controls, monitoring, and independently validated incident and false-alarm performance.

The response includes the 22 model input feature values, the quality class,
model score, decision threshold and local station status. `confidence_score` is
provided only for the probability-like classifier outputs and is **uncalibrated**.
For anomaly-based models it is `null`. Never present it as an error probability
without calibration data and an independent validation study.

The separate `rf-quality alert-dispatch` command previews the local outbox by default.
`--confirm-send` enables an opt-in generic HTTPS receiver. Live Vector integration remains unverified.
Use `rf-quality alert-dispatch --help` for the interface. The verification guide shows
how to measure local ASGI request latency and direct model throughput.

## Serve dashboard CSV feature predictions

The CSV prediction routes accept precomputed observation summaries. Use a trusted local
bundle produced by the CSV benchmark's export mode. For the reviewed pilot, follow the
[pilot reproduction guide](CSV_PILOT_README.md) to verify the SHA-256 and obtain the
grouped `splits.json` first.

```bash
uv sync --locked --extra serve --extra xgboost
source .venv/bin/activate
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/benchmark_dashboard_csv.py \
  --csv data/processed/training_dataset.csv \
  --split-manifest results/research-audit/pilot/splits.json --split-seed 42 \
  --dataset-sha256 bab5e32406813fa6154e6b0aa050409f6ce243e3881cfd2154e591e8dc208a67 \
  --export-model xgboost --out results/feature-api/pilot-xgb
rf-quality serve --feature-model results/feature-api/pilot-xgb --port 8000
```

For Isolation Forest, use `--export-model isolation_forest` and a new output directory.
Use the same `--subset` and `--site-map` as the split generator when applicable. Choose the
model and grouped split seed before looking at test performance. Export checks the CSV hash,
observation IDs, disjoint sites, and ordered training-selected features against the split.
It refits on those training rows and selects the threshold on validation rows. Test rows are
described by the split manifest and excluded from fitting, threshold selection, and scoring
during export.

The bundle's manifest records the feature order and schema, parameters, threshold, numeric
class mapping, score semantics, dependency versions, dataset and split hashes, and payload
SHA-256. XGBoost saves native JSON with its native missing-value behavior. Isolation Forest
saves the fitted median imputer, scaler and estimator using joblib. Keep the bundle local and
load only artifacts from a trusted source. Recreate the locked environment for reload.

`--model` can be added to the same serve command to load I/Q as well. With just a feature
bundle, `GET /health` works and I/Q model, prediction and history routes return HTTP 503.
The feature routes return HTTP 503 when their model or monitor is disabled.

| Feature route | Purpose |
|---|---|
| `GET /model/features` | Ordered `feature_names`, feature schema, artifact ID, version, threshold, class mapping, missing-value policy, and calibration status. |
| `POST /predict/features` | One observation and its prediction. |
| `POST /predict/features/batch` | One to 64 observations. Predictions are returned in input order. |
| `GET /stations/{station_id}/features` | Recent simulated feature observations and station summary. |
| `GET /alerts/features?limit=100` | Local simulated alert history, newest first. |

Every key in `feature_names` is required in the `features` object. JSON key order is
flexible. The server restores the training order. Use finite JSON numbers in float32 range
or explicit `null` for an unavailable measurement. XGBoost follows its learned missing
branches. Isolation Forest applies its fitted imputer and scaler, including any columns
dropped by the training imputer. An omitted key, unexpected key, numeric string, boolean,
NaN, or infinity returns HTTP 422. Only the optional `station_id` and `observation_id` are
accepted alongside `features`. They are echoed and excluded from scoring. The same holds
for the batch envelope, which accepts only `observations`.

This request matches the two-feature simulated bundle created by the demo below. For a
different bundle, inspect `GET /model/features` and supply that bundle's complete schema.

```json
{
  "station_id": "simulated-station",
  "observation_id": "example-1",
  "features": {
    "feature__rms_native_mean": 9.05,
    "feature__spectral_entropy_mean": 0.805
  }
}
```

For a batch, wrap one or more such request objects in `{"observations": [...]}`. HTTP 422
in any observation rejects the batch before any station writes. A prediction reports
`predicted_label` (0 acceptable, 1 poor), `quality`, `score`, `decision_threshold`, and
`decision_margin` (score minus threshold). The class is poor at or above the threshold.
Higher scores indicate poorer predicted quality. XGBoost produces an uncalibrated
poor-class probability estimate. Isolation Forest produces a signed anomaly score.
`score_is_calibrated` is false for both. The decision margin measures distance from the
cutoff in model score units.

## Run the simulated station demo

```bash
python scripts/demo_feature_api.py --out results/feature-api/demo
```

Use a fresh output directory. The executable generates a synthetic CSV and a grouped
split, invokes the export command, and launches Uvicorn on a dynamically assigned
loopback port. It sends single and batch requests, checks the trigger at two poor
predictions out of three, repeats an ID, tests suppression during cooldown, and checks
that a subsequent event appears after cooldown. It stops the server and leaves
`demo.json`, `single.json`, `batch.json`, Uvicorn logs, and SQLite history.

Start the demo artifact again to send requests manually.

```bash
rf-quality serve --feature-model results/feature-api/demo/artifact \
  --feature-alert-db results/feature-api/manual-simulated.sqlite \
  --min-windows 3 --poor-fraction 0.6666666666666666 \
  --history-windows 5 --cooldown-seconds 5 --port 8000
```

Send the following requests from a second terminal.

```bash
curl --noproxy '*' -fsS http://127.0.0.1:8000/model/features
curl --noproxy '*' -fsS -H 'Content-Type: application/json' \
  --data-binary @results/feature-api/demo/single.json http://127.0.0.1:8000/predict/features
curl --noproxy '*' -fsS -H 'Content-Type: application/json' \
  --data-binary @results/feature-api/demo/batch.json http://127.0.0.1:8000/predict/features/batch
curl --noproxy '*' -fsS http://127.0.0.1:8000/stations/simulated-station/features
curl --noproxy '*' -fsS http://127.0.0.1:8000/alerts/features
```

Feature monitoring is off by default. It requires an explicitly tagged synthetic
training bundle and a dedicated SQLite path. Use only simulated submissions with this
option. Observational pilot artifacts serve predictions only. With simulation enabled,
both IDs are required to write history. Repeating an observation ID at a station scores the request and marks the history write
as a duplicate. The first recorded observation remains in history. SQLite tracks the stream
type and rejects reuse across I/Q and simulated features. The generic sender permits a
local dry run for simulated alerts and blocks their external delivery.
