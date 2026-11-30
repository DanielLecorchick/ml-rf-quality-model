#!/usr/bin/env python3
"""Refit v1 observation models with RF feature families removed on the saved site splits."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from _dashboard_evaluation import (
    REFERENCE_METRICS,
    SCORE_METRICS,
    check_output_directory,
    load_reference,
    summarize_splits,
)
from benchmark_dashboard_csv import MODELS, metrics, score_model, training_features

from rf_quality.dashboard_features import COMPACT_FEATURES, FEATURE_PREFIX, FEATURE_SCHEMA
from rf_quality.provenance import sha256_file

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402

# Compact v1 columns with the common feature__ prefix omitted for readability.
FAMILY_SCHEMA = {
    "amplitude_power": (
        "amplitude_kurtosis_mean", "crest_factor_db_mean", "mean_component_power_fraction_mean",
        "peak_amplitude_native_mean", "power_db_native_mean", "rms_native_mean",
    ),
    "frequency_bandwidth": (
        "fft_bin_width_hz_mean", "peak_baseband_hz_mean", "received_bandwidth_99_hz_mean",
    ),
    "spectral_noise": (
        "above_noise_bin_fraction_mean", "noise_psd_db_native_per_hz_mean",
        "signal_detected_proxy_mean", "signal_presence_fraction_valid_min_channel",
        "spectral_contrast_db_mean", "spectral_entropy_mean", "spectral_flatness_mean",
        "spectral_region_count_mean",
    ),
    "continuity_acquisition": (
        "longest_gap_seconds_worst", "longest_repeated_run_seconds_worst",
        "longest_zero_run_seconds_worst", "max_step_over_rms_mean", "missing_fraction_worst",
        "nonfinite_fraction_mean", "nonfinite_sample_fraction_worst", "repeat_pair_fraction_mean",
        "unreadable_samples_worst", "zero_fraction_mean",
    ),
}
FAMILY_LABELS = dict(zip(FAMILY_SCHEMA, (
    "Amplitude and power", "Frequency and bandwidth", "Spectral and noise",
    "Continuity and acquisition",
), strict=True))
COMPARISON_METRICS = ("f1_poor", "balanced_accuracy", "average_precision")
FIGURES = {
    "f1_poor": ("Poor-class F1", "paired_f1_change.png"),
    "balanced_accuracy": ("Balanced accuracy", "paired_balanced_accuracy_change.png"),
    "average_precision": ("Average precision", "paired_average_precision_change.png"),
}


def feature_families() -> dict[str, tuple[str, ...]]:
    families = {
        family: tuple(FEATURE_PREFIX + column for column in members)
        for family, members in FAMILY_SCHEMA.items()
    }
    assigned = [column for members in families.values() for column in members]
    if set(assigned) != COMPACT_FEATURES or len(assigned) != len(set(assigned)):
        raise ValueError("Feature families must uniquely cover the compact RF allowlist")
    return families


def verify_full_result(reference, saved_predictions, row, scores):
    if any(not np.isclose(row[key], reference[key], rtol=0, atol=1e-12)
           for key in ("threshold", *REFERENCE_METRICS)) or not np.allclose(
        scores, saved_predictions, rtol=0, atol=1e-12,
    ):
        raise ValueError(
            f'Full-feature rerun diverged from v1 for {row["model"]}, seed {row["seed"]}. '
            "Use the locked v1 dependency versions and thread settings."
        )


def evaluate_ablations(reference):
    families = feature_families()
    configs = {"all": (), **{f"without_{family}": columns for family, columns in families.items()}}
    rows, fitted = [], []
    y = reference.frame.y_poor.to_numpy()
    X = reference.frame[reference.features]
    saved_metrics = reference.scores.set_index(["model", "seed"])
    saved_scores = reference.predictions.set_index(
        ["model", "seed", "observation_id"],
    ).score.sort_index()
    for seed, (train, validation, test) in reference.splits.items():
        names = training_features(X.iloc[train])
        test_ids = reference.frame.observation_id.iloc[test].tolist()
        for config, removed in configs.items():
            columns = [name for name in names if name not in removed]
            # Variance screening is per-column, so the full training screen applies to each subset.
            matrix = X[columns].to_numpy()
            fitted.append({"seed": seed, "ablation": config, "feature_names": columns})
            for model in MODELS:
                row = {
                    "seed": seed, "ablation": config, "model": model, "feature_count": len(columns),
                    "removed_fitted_features": len(names) - len(columns),
                    "train_n": len(train), "validation_n": len(validation), "test_n": len(test),
                }
                if not columns and model != "majority":
                    rows.append({**row, "status": "no_varying_training_features"})
                    continue
                scores, cutoff, _, _ = score_model(
                    model, matrix[train], y[train], matrix[validation], y[validation],
                    matrix[test], seed,
                )
                row.update(status="evaluated", threshold=cutoff, **metrics(y[test], scores, cutoff))
                if config == "all":
                    key = (model, seed)
                    verify_full_result(
                        saved_metrics.loc[key], saved_scores.loc[key].reindex(test_ids).to_numpy(),
                        row, scores,
                    )
                rows.append(row)
    return pd.DataFrame(rows), fitted


def compare_ablations(by_seed):
    keys = ["model", "seed"]
    full = by_seed.loc[by_seed.ablation.eq("all")].set_index(keys)
    compared = by_seed.join(full[list(SCORE_METRICS)].add_suffix("_all"), on=keys,
                            validate="many_to_one")
    for metric in SCORE_METRICS:
        compared[f"{metric}_delta"] = compared[metric] - compared[f"{metric}_all"]
    summary = summarize_splits(
        compared, ["model", "ablation"], (*SCORE_METRICS, *(f"{m}_delta" for m in SCORE_METRICS)),
    )
    support = compared.groupby(["model", "ablation"]).agg(
        evaluated_seeds=("status", lambda values: values.eq("evaluated").sum()),
        seeds_with_fitted_features_removed=("removed_fitted_features", lambda v: v.gt(0).sum()),
    )
    return compared, summary.join(support, on=["model", "ablation"])


def save_figure(path, compared, metric, label):
    labels = list(FAMILY_LABELS.values())
    configs = [f"without_{name}" for name in FAMILY_SCHEMA]
    fig, axes = plt.subplots(2, 2, figsize=(10, 6), sharex=True, sharey=True, layout="constrained")
    for model, ax in zip(MODELS, axes.flat, strict=True):
        rows = compared.loc[compared.model.eq(model)]
        for pos, config in enumerate(configs):
            values = rows.loc[rows.ablation.eq(config), f"{metric}_delta"].dropna()
            if values.empty:
                continue
            jitter = np.linspace(-0.17, 0.17, len(values)) if len(values) > 1 else 0
            ax.scatter(values, pos + jitter, color="#17658a", alpha=0.5, s=17)
            ax.scatter(values.mean(), pos, color="#a83e21", marker="D", s=26, zorder=3)
        ax.axvline(0, ls="--", lw=0.8, color="#444444")
        ax.set(yticks=range(len(labels)), yticklabels=labels,
               title=model.replace("_", " ").replace("xgboost", "XGBoost"))
        ax.grid(axis="x", alpha=0.22)
    axes[0, 0].invert_yaxis()
    fig.supxlabel(f"{label} change from all features within the same split")
    fig.suptitle("Feature-family removal · each point is a seed, diamonds show paired means")
    fig.savefig(path, dpi=160)
    plt.close(fig)


def metric_text(mean, sd) -> str:
    if pd.isna(mean):
        return "—"
    return f"{mean:.3f} ± {sd:.3f}" if pd.notna(sd) else f"{mean:.3f}"


def write_report(out, summary, manifest):
    lines = [
        "# Observation-level RF feature ablation",
        "",
        f'{len(manifest["seeds"])} saved site partitions across {manifest["physical_sites"]} physical '
        f'sites. Dataset SHA-256 `{manifest["dataset_sha256"]}`. Every full-feature refit '
        "reproduced the v1 metrics and saved scores. All models used the v1 hyperparameters.",
        "",
        "Training rows determine feature eligibility and all fitted preprocessing. Each learned "
        "decision threshold uses its configuration’s validation scores and labels. The majority "
        "control uses the training poor fraction and a fixed 0.5 threshold.",
        "",
        "| Model | Removed family | Seeds | F1 mean ± SD | Δ F1 | Balanced accuracy Δ | AP Δ |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in summary.itertuples(index=False):
        label = FAMILY_LABELS.get(row.ablation.removeprefix("without_"), "All features")
        changes = [getattr(row, f"{name}_delta_mean") for name in COMPARISON_METRICS]
        delta = [f"{value:+.3f}" if pd.notna(value) else "—" for value in changes]
        lines.append(
            f"| {row.model} | {label} | {row.evaluated_seeds} | "
            f"{metric_text(row.f1_poor_mean, row.f1_poor_std)} | " + " | ".join(delta) + " |"
        )
    lines.extend([
        "",
        *(f"![Paired {label} changes]({file})" for label, file in FIGURES.values()),
        "",
        "Deltas compare held-out scores on the same seed and test observations. Larger drops "
        "indicate reliance under this particular benchmark. Correlated features can substitute "
        "across families. RF features may encode site, frequency, receiver, or propagation. "
        "Small cohorts, shared observations between seeds, and class imbalance limit the "
        "generality of rankings. See `feature_membership.json` for assigned and fitted columns.",
        "",
    ])
    (out / "research_report.md").write_text("\n".join(lines))


def run(csv, baseline, out, site_map=None):
    check_output_directory(out, baseline)
    reference = load_reference(csv, baseline, site_map)
    by_seed, fitted = evaluate_ablations(reference)
    compared, summary = compare_ablations(by_seed)
    manifest = {
        **reference.provenance,
        "ablation_sha256": sha256_file(Path(__file__)),
        "analysis_helper_sha256": sha256_file(Path(__file__).with_name("_dashboard_evaluation.py")),
        "benchmark_sha256": sha256_file(Path(__file__).with_name("benchmark_dashboard_csv.py")),
        "lock_sha256": sha256_file(Path(__file__).resolve().parents[1] / "uv.lock"),
        "feature_schema": FEATURE_SCHEMA,
        "families": feature_families(),
        "compact_candidates_present": [name for name in reference.features if name in COMPACT_FEATURES],
        "fitted_features_by_seed_and_ablation": fitted,
        "full_feature_matches_reference": True,
    }
    out.mkdir(parents=True, exist_ok=True)
    compared.to_csv(out / "metrics_by_split.csv", index=False)
    summary.to_csv(out / "ablation_summary.csv", index=False)
    (out / "feature_membership.json").write_text(json.dumps(manifest, indent=2) + "\n")
    for metric, (label, file) in FIGURES.items():
        save_figure(out / file, compared, metric, label)
    write_report(out, summary, manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True, help="Full-cohort v1 output directory")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--site-map", type=Path, help="Original v1 site map, when used")
    args = parser.parse_args()
    try:
        run(args.csv, args.baseline, args.out, args.site_map)
    except (OSError, ValueError, TypeError, KeyError) as error:
        parser.error(str(error))
    print(args.out)


if __name__ == "__main__":
    main()
