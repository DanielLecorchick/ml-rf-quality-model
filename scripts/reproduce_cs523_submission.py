#!/usr/bin/env python3
"""Run the frozen CS523 comparisons and record their input and output hashes."""

import argparse
import json
import os
import platform
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

from rf_quality.provenance import sha256_file

AUGMENTED_SHA256 = "54d1e83ffac7933510c98dcedfd448dd280cc411abfcadf015382b91b425ef46"
REVIEWED_V2_SHA256 = "fe686b709070ec53c255cfa32a760a8527e4806f21509a0f97fe5ede6161d1a8"
BINARY_V1_SHA256 = "bab5e32406813fa6154e6b0aa050409f6ce243e3881cfd2154e591e8dc208a67"
SEED = 42
ROOT = Path(__file__).resolve().parents[1]
SOURCE_NAMES = (
    "reproduce_cs523_submission.py", "benchmark_dashboard_v2.py", "benchmark_dashboard_augmented.py",
    "_dashboard_augmented_optimization.py", "benchmark_dashboard_ablation.py",
    "diagnose_dashboard_failure_recall.py", "benchmark_cross_station_rf.py",
)
THREADS = {"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
           "CUDA_VISIBLE_DEVICES": ""}
PRIOR_FILES = ("study_manifest.json", "splits.json", "selections.json", "predictions.csv")


def verify_hash(path: Path, expected: str) -> str:
    value = sha256_file(path)
    if value != expected:
        raise ValueError(f"Unexpected SHA-256 for {path.name}: {value}")
    return value


def run(args: argparse.Namespace) -> None:
    if sys.version_info[:2] != (3, 12):
        raise ValueError("Use the locked Python 3.12 environment")
    if Path.cwd() != ROOT:
        raise ValueError("Run from the repository root")
    if not args.out.resolve().is_relative_to(ROOT / "results") or args.out.exists():
        raise ValueError("Choose a new output directory under results/")
    hashes = {"augmented": verify_hash(args.csv, AUGMENTED_SHA256)}
    prior_hashes = {name: sha256_file(args.prior_study / name) for name in PRIOR_FILES}
    replay = ["--csv", str(args.csv), "--prior-study", str(args.prior_study), "--include-exploratory"]
    runs = {
        "augmented-reference": ("benchmark_dashboard_augmented.py", [
            "--csv", str(args.csv), "--seed", str(SEED), "--include-exploratory",
        ]),
        "supervised-replay": ("diagnose_dashboard_failure_recall.py", replay),
        "cross-station": ("benchmark_cross_station_rf.py", [*replay, "--timing-repeats", "20"]),
    }
    if args.v2_csv:
        hashes["historical_reviewed_v2"] = verify_hash(args.v2_csv, REVIEWED_V2_SHA256)
        opts = ["--csv", str(args.v2_csv)]
        if args.v1_csv:
            hashes["historical_binary_v1"] = verify_hash(args.v1_csv, BINARY_V1_SHA256)
            opts += ["--v1", str(args.v1_csv)]
        runs = {"v2-reviewed": ("benchmark_dashboard_v2.py", opts), **runs}

    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    source_hashes = {f"scripts/{name}": sha256_file(ROOT / "scripts" / name) for name in SOURCE_NAMES}
    source_hashes["src/rf_quality/provenance.py"] = sha256_file(ROOT / "src/rf_quality/provenance.py")
    packages = ("numpy", "pandas", "scipy", "scikit-learn", "xgboost", "matplotlib", "joblib",
                "threadpoolctl")
    manifest = {
        "source_commit": commit, "source_sha256": source_hashes, "python": platform.python_version(),
        "system": platform.system(), "machine": platform.machine(), "seed": SEED,
        "lockfile_sha256": sha256_file(ROOT / "uv.lock"), "datasets_sha256": hashes,
        "packages": {name: version(name) for name in packages}, "environment": THREADS,
        "prior_study_sha256": prior_hashes, "runs": {},
    }
    args.out.mkdir(parents=True)
    for name, (script, options) in runs.items():
        dest = args.out / name
        command = [f"scripts/{script}", *options, "--out", str(dest)]
        subprocess.run([sys.executable, *command], check=True, env=os.environ | THREADS)
        manifest["runs"][name] = {
            "command": ["python", *command],
            "outputs_sha256": {path.name: sha256_file(path) for path in sorted(dest.iterdir())
                               if path.is_file()},
        }
    (args.out / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--csv", type=Path, required=True, help="Published 260-row augmented dataset")
    p.add_argument("--prior-study", type=Path, required=True, help="Saved tuning selections and folds")
    p.add_argument("--out", type=Path, required=True, help="New directory under results/")
    p.add_argument("--v2-csv", type=Path, help="Historical, separately reviewed 92-row dataset")
    p.add_argument("--v1-csv", type=Path, help="Historical binary CSV for the optional v2 label audit")
    args = p.parse_args()
    if args.v1_csv and not args.v2_csv:
        p.error("--v1-csv requires --v2-csv")
    try:
        run(args)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        p.error(str(error))


if __name__ == "__main__":
    main()
