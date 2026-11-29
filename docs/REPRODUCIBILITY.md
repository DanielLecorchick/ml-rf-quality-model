# Reproducibility controls

## Environment

Python 3.12 and the committed `uv.lock` are the reference environment. Run `uv lock --check` and `uv sync --python 3.12 --locked --extra all --extra dev` from the project root. Use `uv run --locked --no-sync` after syncing to keep the selected extras installed. CI uses a locked CPU test environment. For an intentional dependency update, run `scripts/generate_lock.sh`, review the lock diff, and rerun the affected models.

The audited lock pins NumPy 2.3.5 and Numba 0.63.1. Aeon 1.6 requires Numba below 0.64. MultiROCKET training failed with the previous NumPy 2.4 lock because that Numba series still referenced `np.trapz`, which NumPy 2.4 removed. [Numba 0.64 release notes](https://numba.readthedocs.io/en/0.64.0/release/0.64.0-notes.html)

PyTorch models automatically choose CUDA when available and otherwise use CPU. Set `CUDA_VISIBLE_DEVICES=''` to force CPU. Tensor bundles load weights onto CPU first, then move to the selected device. Record the device, driver/runtime, processor, OS, and any thread controls with the run. Seeds and dependency pins support reruns. Expect numerical differences across devices, hardware, and native library versions. See [verification](VERIFICATION.md) for the tested scope.

## Data and splits

- **Dashboard CSV.** Retain the original export and any physical site map, feature/label schema versions, hashes, accepted row IDs, fitted feature names, and both split manifests. The exact commands and expected input SHA-256 are in the [pilot guide](CSV_PILOT_README.md).
- **Raw Digital RF.** Retain the query/download manifest, archive SHA-256, channel and sample-rate information, window length/stride, skipped-window gap report, annotation export, and derived NPZ. Record the linkage among original archive, observation ID, window ID, and reviewers. The CLI run metadata hashes the NPZ and optional grid and records arguments, installed versions, and the Git revision when available.
- Preserve `uv.lock`, the source revision and any local diff, the seed list and split manifests, model artifacts, and evaluation files for the run. Review the test results only after selecting features, model settings, and thresholds. Keep raw data, model bundles, and machine-specific timings in working storage or an authorized archive.

## Inference artifacts and upstream sources

Saved [window model bundles](MODEL_ARTIFACTS.md) record constructor parameters, seed, threshold, class mapping, score semantics, input shape, ordered feature names, versions, payload checksum, and relevant source fingerprints. Neural bundles include training normalization. The loader checks payload and known source fingerprints and relevant model package versions where recorded. Offline predictions check shape and ordered features against the artifact. The API additionally requires the built-in window schema and extracts those features from incoming I/Q. Load joblib bundles only from trusted sources.

The native InceptionTime-style network and convolutional autoencoder are local. The legacy tsai-backed InceptionTime bundle path uses the `legacy-tsai` extra with compatible versions. Third-party runtimes come from the locked Python packages. `third_party/sources.json` and `scripts/fetch_upstream_sources.sh` pin reference source checkouts for inspection and attribution. Account for upstream licensing before redistributing their sources.
