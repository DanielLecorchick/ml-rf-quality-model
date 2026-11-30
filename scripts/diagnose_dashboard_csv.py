#!/usr/bin/env python3
"""Diagnose saved v1 observation-level predictions on physical-site holdouts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from _dashboard_evaluation import check_output_directory, load_reference, summarize_splits
from benchmark_dashboard_csv import MODELS
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_curve

from rf_quality.provenance import sha256_file

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402

STRATA = ("site", "frequency_mhz", "label_source")
DIAGNOSTIC_METRICS = (
    "accuracy", "balanced_accuracy", "f1_poor", "precision_poor", "recall_poor", "average_precision",
    "false_positive_rate", "false_negative_rate",
)
SENSITIVITY_METRICS = (
    "balanced_accuracy", "f1_poor", "average_precision", "false_positive_rate",
    "false_negative_rate",
)
MODEL_NAMES = dict(zip(MODELS, ("Majority", "Logistic", "XGBoost", "Isolation Forest"), strict=True))
COLORS = ("#727782", "#16826e", "#395ea8", "#a83e21")


def frequency_groups(frame: pd.DataFrame) -> pd.Series:
    """Normalize nominal MHz values in a dashboard export."""
    if "frequency" not in frame:
        return pd.Series("unknown", index=frame.index)
    raw = frame.frequency.astype("string").str.strip().str.lower()
    numbers = pd.to_numeric(raw.str.removesuffix("mhz").str.strip(), errors="coerce").astype(float)
    return numbers.map(lambda value: f"{value:.12g}" if 0 < value < np.inf else "unknown")


def diagnostic_metrics(rows: pd.DataFrame) -> dict:
    tn, fp, fn, tp = map(int, confusion_matrix(rows.y_poor, rows.pred_poor, labels=[0, 1]).ravel())
    usable, poor = tn + fp, tp + fn
    fpr = fp / usable if usable else np.nan
    fnr = fn / poor if poor else np.nan
    return {
        "n": len(rows), "usable": usable, "poor": poor, "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        "accuracy": (tn + tp) / len(rows) if len(rows) else np.nan,
        "balanced_accuracy": 1 - (fpr + fnr) / 2,
        "f1_poor": 2 * tp / (2 * tp + fp + fn) if poor else np.nan,
        "precision_poor": tp / (tp + fp) if tp + fp else (0.0 if poor else np.nan),
        "recall_poor": tp / poor if poor else np.nan,
        "average_precision": average_precision_score(rows.y_poor, rows.score)
        if usable and poor else np.nan,
        "false_positive_rate": fpr,
        "false_negative_rate": fnr,
    }


def by_split(predictions: pd.DataFrame, strata: tuple[str, ...] = ()) -> pd.DataFrame:
    keys = ("model", "seed", *strata)
    data = [
        {**dict(zip(keys, key, strict=True)), **diagnostic_metrics(rows)}
        for key, rows in predictions.groupby(list(keys), sort=True)
    ]
    return pd.DataFrame(data, columns=[*keys, "n", "usable", "poor", "tn", "fp", "fn", "tp",
                                       *DIAGNOSTIC_METRICS])


def summarize_groups(by_seed, predictions, group):
    metrics = summarize_splits(by_seed, ["model", group], DIAGNOSTIC_METRICS)
    # All models score the same held-out IDs. Count support only once across models and seeds.
    unique = predictions.drop_duplicates("observation_id")
    coverage = unique.groupby(group).y_poor.agg(unique_observations="size", unique_poor="sum")
    coverage["unique_usable"] = coverage.unique_observations - coverage.unique_poor
    return metrics.merge(coverage.reset_index(), on=group, validate="many_to_one")


def label_sensitivity(predictions, overall):
    cohorts = {
        "all": predictions,
        "exclude_assistant_review": predictions.loc[predictions.label_source.ne("assistant-review")],
        "human_only": predictions.loc[predictions.label_source.eq("human")],
    }
    slices = pd.concat([
        by_split(rows).assign(cohort=cohort) for cohort, rows in cohorts.items()
        if len(rows) and (cohort == "all" or len(rows) < len(predictions))
    ], ignore_index=True)
    reference = overall.set_index(["model", "seed"])
    matched = slices.join(
        reference[list(SENSITIVITY_METRICS)].add_suffix("_all"), on=["model", "seed"],
        validate="many_to_one",
    )
    deltas = tuple(f"{metric}_delta" for metric in SENSITIVITY_METRICS)
    for name, delta in zip(SENSITIVITY_METRICS, deltas, strict=True):
        matched[delta] = matched[name] - matched[f"{name}_all"]
    coverage = pd.DataFrame(
        [{"cohort": key, "unique_observations": rows.observation_id.nunique()}
         for key, rows in cohorts.items()]
    )
    return matched, summarize_splits(
        matched, ["model", "cohort"], (*DIAGNOSTIC_METRICS, *deltas)
    ).merge(coverage, on="cohort", validate="many_to_one")


def error_counts(predictions):
    keys = ("model", "observation_id", "site", "station", "frequency_mhz", "label_source", "y_poor")
    counts = predictions.assign(
        false_positive=lambda df: df.y_poor.eq(0) & df.pred_poor.eq(1),
        false_negative=lambda df: df.y_poor.eq(1) & df.pred_poor.eq(0),
    ).groupby(list(keys), sort=True).agg(
        held_out_splits=("seed", "size"), false_positives=("false_positive", "sum"),
        false_negatives=("false_negative", "sum"),
    ).reset_index()
    counts["error_fraction"] = (counts.false_positives + counts.false_negatives) / counts.held_out_splits
    return counts.sort_values(["model", "error_fraction", "held_out_splits"],
                              ascending=[True, False, False])


def pr_curves(predictions):
    curves = []
    for (model, seed), rows in predictions.groupby(["model", "seed"], sort=True):
        if rows.y_poor.nunique() < 2:
            continue
        precision, recall, threshold = precision_recall_curve(rows.y_poor, rows.score)
        curves.append(pd.DataFrame({
            "model": model, "seed": seed, "recall": recall, "precision": precision,
            "threshold": np.r_[threshold, np.nan],
        }))
    return pd.concat(curves, ignore_index=True)


def save_model_figures(out, overall, curves):
    fig_cm, cm_axes = plt.subplots(2, 2, figsize=(7, 6), layout="constrained")
    fig_pr, pr_axes = plt.subplots(2, 2, figsize=(8, 6), layout="constrained")
    for model, cm, pr, color in zip(MODELS, cm_axes.flat, pr_axes.flat, COLORS, strict=True):
        rows = overall.loc[overall.model.eq(model)]
        fpr, fnr = rows[["false_positive_rate", "false_negative_rate"]].mean()
        matrix = np.array([[1 - fpr, fpr], [fnr, 1 - fnr]])
        for i, j in np.ndindex(matrix.shape):
            rate = matrix[i, j]
            cm.text(j, i, f"{rate:.1%}", ha="center", va="center",
                    color="white" if rate > 0.45 else "#172738", fontsize=13)
        cm.imshow(matrix, vmin=0, vmax=1, cmap="Blues")
        cm.set(xticks=[0, 1], xticklabels=["Usable", "Poor"], xlabel="Prediction",
               yticks=[0, 1], yticklabels=["Usable", "Poor"], ylabel="Recorded label",
               title=MODEL_NAMES[model])
        for _, split in curves.loc[curves.model.eq(model)].groupby("seed"):
            pr.step(split.recall, split.precision, where="post", color=color, alpha=0.26, lw=1.4)
        prevalence = (rows.poor / rows.n).mean()
        pr.axhline(prevalence, color="#333333", ls=":", label="Mean test prevalence")
        pr.set(xlim=(0, 1), ylim=(0, 1.03), xlabel="Recall", ylabel="Precision",
               title=f"{MODEL_NAMES[model]} · mean AP {rows.average_precision.mean():.3f}")
        pr.legend(loc="lower left", frameon=False, fontsize=8)
    fig_cm.suptitle("Observation confusion matrices · mean of split-wise row percentages")
    fig_cm.savefig(out / "confusion_matrices.png", dpi=160)
    fig_pr.suptitle("Poor-quality precision–recall · one curve per held-out-site split")
    fig_pr.savefig(out / "precision_recall.png", dpi=160)
    plt.close(fig_cm)
    plt.close(fig_pr)

    fig, axes = plt.subplots(1, 3, figsize=(10, 4), sharey=True, layout="constrained")
    for ax, (metric, label) in zip(axes, (
        ("f1_poor", "Poor-class F1"), ("average_precision", "Average precision"),
        ("balanced_accuracy", "Balanced accuracy"),
    ), strict=True):
        for i, (model, color) in enumerate(zip(MODELS, COLORS, strict=True)):
            values = overall.loc[overall.model.eq(model), metric]
            jitter = np.linspace(-0.18, 0.18, len(values)) if len(values) > 1 else 0
            ax.scatter(values, i + jitter, color=color, s=16, alpha=0.55)
            ax.scatter(values.mean(), i, color="black", marker="D", s=24, zorder=3)
        ax.set(xlim=(-0.03, 1.03), xlabel=label)
        ax.grid(axis="x", alpha=0.25)
    axes[0].set(yticks=range(len(MODELS)), yticklabels=list(MODEL_NAMES.values()))
    axes[0].invert_yaxis()
    fig.suptitle("Held-out-site variability by seed · diamonds show split means")
    fig.savefig(out / "split_variability.png", dpi=160)
    plt.close(fig)


def save_stratum_figure(out, key, summary):
    labels = sorted(summary[key].unique())
    if key == "frequency_mhz":
        labels.sort(key=lambda label: float(label) if label != "unknown" else np.inf)
    fig, axes = plt.subplots(1, 2, figsize=(9, max(3.6, 0.35 * len(labels) + 1.4)),
                             sharey=True, layout="constrained")
    for ax, (metric, title) in zip(axes, (
        ("false_positive_rate", "False-positive rate"), ("false_negative_rate", "False-negative rate"),
    ), strict=True):
        for model, color, offset in zip(MODELS, COLORS, np.linspace(-0.22, 0.22, len(MODELS)),
                                        strict=True):
            rows = summary.loc[summary.model.eq(model)].set_index(key).reindex(labels)
            ax.scatter(rows[f"{metric}_mean"], np.arange(len(labels)) + offset, color=color,
                       label=MODEL_NAMES[model], s=22)
        ax.set(xlim=(-0.04, 1.04), xlabel=title)
        ax.grid(axis="x", alpha=0.24)
    axes[0].set(yticks=range(len(labels)), yticklabels=labels)
    axes[0].invert_yaxis()
    handles, names = axes[1].get_legend_handles_labels()
    fig.legend(handles, names, loc="outside lower center", frameon=False, ncols=len(MODELS))
    title = {"site": "physical site", "frequency_mhz": "frequency (MHz)",
             "label_source": "recorded label source"}[key]
    fig.suptitle(f"Observation errors by {title} · mean of eligible splits")
    fig.savefig(out / f"errors_by_{key}.png", dpi=160)
    plt.close(fig)


def write_report(out, provenance, overall, sites, sensitivity, errors):
    leaders = overall.sort_values("f1_poor_mean", ascending=False)
    lines = [
        "# Observation-level diagnostics",
        "",
        f'Input has {provenance["dataset_rows"]} PSWS dashboard observations from '
        f'{provenance["physical_sites"]} physical sites. Evaluated {len(provenance["seeds"])} '
        'saved site-held-out splits. Poor quality is the positive class.',
        "",
        "| Model | Poor F1 mean ± SD | Balanced accuracy mean ± SD | AP mean ± SD | Mean FPR | Mean FNR |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for model, row in leaders.set_index("model").iterrows():
        cells = []
        for key in ("f1_poor", "balanced_accuracy", "average_precision"):
            mean, sd = row[[f"{key}_mean", f"{key}_std"]]
            cells.append(f"{mean:.3f} ± {sd:.3f}" if pd.notna(sd) else f"{mean:.3f}")
        cells.extend(f'{row[f"{key}_mean"]:.1%}' for key in ("false_positive_rate", "false_negative_rate"))
        lines.append(f"| {MODEL_NAMES[model]} | " + " | ".join(cells) + " |")
    best = leaders.model.iloc[0]
    site_scores = sites.loc[sites.model.eq(best)].dropna(subset=["balanced_accuracy_mean"])
    lines += [
        "",
        "Seed means give equal weight to each eligible split. Repeated test observations contribute "
        "to several split summaries. SD measures between-split variability with overlapping cohorts.",
        "",
        "![Confusion matrices](confusion_matrices.png)",
        "![Per-seed precision–recall curves](precision_recall.png)",
        "![Split variability](split_variability.png)",
        "",
        "## Site, frequency and recurring errors",
        "",
    ]
    if len(site_scores):
        low = site_scores.loc[site_scores.balanced_accuracy_mean.idxmin()]
        high = site_scores.loc[site_scores.balanced_accuracy_mean.idxmax()]
        lines.append(f"{MODEL_NAMES[best]} mean balanced accuracy among two-class sites ranged "
                     f"from {low.balanced_accuracy_mean:.3f} ({low.site}) to "
                     f"{high.balanced_accuracy_mean:.3f} ({high.site}).")
    errors = errors.loc[errors.model.eq(best)]
    for truth, name in ((0, "false-positive"), (1, "false-negative")):
        miss = errors.loc[errors.y_poor.eq(truth) & errors.error_fraction.gt(0)]
        persistent = miss.error_fraction.eq(1).sum()
        lines.append(f"{MODEL_NAMES[best]} made a {name} error on {len(miss)} distinct observations "
                     f"at least once. It made that error on every test appearance for {persistent}.")
    lines += [
        "",
        "Rate summaries omit splits without the relevant true class. AP and balanced accuracy "
        "require both classes. The CSVs record unique held-out support and eligible seed counts. "
        "Band, physical site, and the recorded labels can vary together.",
        "",
        "![Errors by physical site](errors_by_site.png)",
        "![Errors by nominal frequency](errors_by_frequency_mhz.png)",
        "",
        "## Label-source sensitivity",
        "",
        "The cohort comparisons filter the same fixed predictions and compare each eligible seed "
        "to its original full test set. Differences reflect case mix and class prevalence.",
        "",
        "| Model | Held-out cohort | Unique observations | Paired mean F1 change | Paired mean AP change |",
        "|---|---|---:|---:|---:|",
    ]
    for row in sensitivity.loc[sensitivity.cohort.ne("all")].itertuples(index=False):
        labels = {"exclude_assistant_review": "Exclude assistant-review", "human_only": "Human only"}
        lines.append(f"| {MODEL_NAMES[row.model]} | {labels[row.cohort]} | {row.unique_observations} | "
                     f"{row.f1_poor_delta_mean:+.3f} | {row.average_precision_delta_mean:+.3f} |")
    if sensitivity.cohort.eq("all").all():
        lines.append("| — | No distinct nonempty source subset | — | — | — |")
    lines += [
        "",
        "![Errors by recorded label source](errors_by_label_source.png)",
        "",
        "Label sources may review different cases. Assessing agreement requires independent labels "
        "on the same observations. These diagnostics apply to dashboard observations. "
        "Waveform windows have a separate unit and label policy.",
        "",
    ]
    (out / "research_report.md").write_text("\n".join(lines))


def run(csv, baseline, out, site_map=None):
    check_output_directory(out, baseline)
    reference = load_reference(csv, baseline, site_map)
    frequency = frequency_groups(reference.frame).rename("frequency_mhz")
    frequency.index = reference.frame.observation_id
    predictions = reference.predictions.join(
        frequency, on="observation_id", validate="many_to_one",
    )
    overall = by_split(predictions)
    overall_summary = summarize_splits(overall, ["model"], DIAGNOSTIC_METRICS)
    sensitivity, sensitivity_summary = label_sensitivity(predictions, overall)
    errors = error_counts(predictions)
    curves = pr_curves(predictions)

    out.mkdir(parents=True, exist_ok=True)
    for name, data in (
        ("diagnostics_by_split", overall), ("split_variability", overall_summary),
        ("precision_recall_by_split", curves), ("errors_by_observation", errors),
        ("label_sensitivity_by_split", sensitivity), ("label_sensitivity_summary", sensitivity_summary),
    ):
        data.to_csv(out / f"{name}.csv", index=False)
    summaries = {}
    for key in STRATA:
        rows = by_split(predictions, (key,))
        summary = summarize_groups(rows, predictions, key)
        summaries[key] = summary
        rows.to_csv(out / f"{key}_by_split.csv", index=False)
        summary.to_csv(out / f"{key}_summary.csv", index=False)
        save_stratum_figure(out, key, summary)
    # Joint strata show which physical sites support the frequency estimates.
    band_sites = by_split(predictions, ("frequency_mhz", "site"))
    band_sites.to_csv(out / "frequency_site_by_split.csv", index=False)
    provenance = {
        **reference.provenance,
        "diagnostics_sha256": sha256_file(Path(__file__)),
        "analysis_helper_sha256": sha256_file(Path(__file__).with_name("_dashboard_evaluation.py")),
        "label_sensitivity": "Same predictions and thresholds, paired within seed by test cohort",
    }
    (out / "diagnostics_manifest.json").write_text(json.dumps(provenance, indent=2) + "\n")
    save_model_figures(out, overall, curves)
    write_report(out, provenance, overall_summary, summaries["site"], sensitivity_summary, errors)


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
