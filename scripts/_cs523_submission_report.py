"""Build the aggregate publication from a verified CS523 reproduction run."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator

from rf_quality.provenance import sha256_file

PRIMARY = "confirmed_10mhz_station_loso"
IMPORTED = "imported_training_unknown_site_frequency"
SOURCE_ABLATION = "imported_training_sensitivity_unknown_site_frequency"
LABELS = ("Usable", "Partially usable", "Not usable")
CLASS_KEYS = ("usable", "partially-usable", "not-usable")
PRINCIPAL = {
    "two_stage_isolation_forest": "Original Isolation Forest",
    "log_robust_valid_20": "Log + robust Isolation Forest",
    "stability_blend_valid_20": "Continuous anomaly blend",
}
CONTROLS = {
    "raw_valid_20": "Raw score, calibrated cutoff",
    "log_bounded_valid_20": "Log + bounded Isolation Forest",
    "integrity_valid_20": "Signal integrity alone",
    "levels_valid_20": "Native level alone",
}
IMPORT_MODELS = {
    "fixed_logistic_confirmed": "Fixed logistic, confirmed only",
    "fixed_logistic_imported_valid": "Fixed logistic + valid imports",
    "fixed_logistic_imported_failures": "Fixed logistic + failure imports",
    "fixed_logistic_all_imports": "Fixed logistic + all imports",
    "logistic_tuned_20": "Tuned logistic + imports",
    "xgboost_tuned_20": "Tuned XGBoost + imports",
}
PALETTE = ("#385a80", "#117e79", "#a84b23")
HISTORICAL_AUGMENTED = {
    "majority": "Majority class", "multiclass_logistic": "Multiclass logistic",
    "multiclass_xgboost": "Multiclass XGBoost", "two_stage_logistic": "Two-stage logistic",
    "two_stage_xgboost": "Two-stage XGBoost", "two_stage_iforest_q90": "In-fit Isolation Forest q90",
    "two_stage_iforest_q95": "In-fit Isolation Forest q95",
    "two_stage_iforest_robust_q90": "In-fit Isolation Forest robust q90",
    "two_stage_logistic_oof": "OOF-calibrated logistic", "two_stage_xgboost_oof": "OOF-calibrated XGBoost",
}
SUPERVISED = {
    "logistic_tuned_20": "Tuned logistic", "xgboost_tuned_20": "Tuned XGBoost",
    "logistic_valid_tail_20": "Logistic, valid-only cutoff",
    "logistic_bounded_tail_20": "Bounded logistic, valid-only cutoff",
    "xgboost_valid_tail_20": "XGBoost, valid-only cutoff",
}


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def rates(matrix):
    """Derive report metrics from rows=true class and columns=predicted class."""
    if matrix.shape != (3, 3) or np.any(matrix < 0) or not np.array_equal(matrix.sum(1), [55, 27, 13]):
        raise ValueError("Expected a 3 × 3 confusion matrix on the confirmed 95-row cohort")
    correct = matrix.diagonal()
    predicted = matrix.sum(0)
    actual = matrix.sum(1)
    precision = np.divide(correct, predicted, out=np.zeros(3), where=predicted != 0)
    recall = correct / actual
    f1 = 2 * correct / (predicted + actual)
    detected = int(correct[2])
    false_rejected = int(matrix[:2, 2].sum())
    f2 = 5 * detected / (4 * actual[2] + predicted[2])
    return {"precision": precision, "recall": recall, "f1": f1, "detected": detected,
            "false_rejected": false_rejected, "f2": f2, "macro": f1.mean()}


def checked_rates(matrix, saved):
    calculated = rates(matrix)
    for actual, key in (
        (calculated["macro"], "macro_f1"), (calculated["f1"][1], "partially_usable_f1"),
        (calculated["recall"][2], "not_usable_recall"), (calculated["precision"][2], "not_usable_precision"),
        (calculated["false_rejected"] / 82, "false_rejection_rate_valid"),
    ):
        if not np.isclose(actual, saved[key], rtol=0, atol=1e-12):
            raise ValueError(f"Metrics and confusion counts disagree for {key}")
    if "failure_f2" in saved and not np.isclose(calculated["f2"], saved["failure_f2"], rtol=0, atol=1e-12):
        raise ValueError("Metrics and confusion counts disagree for failure_f2")
    return calculated


def check_sites(sites, matrices):
    for policy, matrix in matrices.items():
        rows = sites.xs(policy, level="policy")
        if len(rows) != 11 or rows.index.nunique() != 11:
            raise ValueError(f"Expected all 11 physical sites for {policy}")
        values = np.array([json.loads(value) for value in rows.confusion_matrix])
        if not (np.array_equal(values.sum(0), matrix)
                and np.array_equal(values[:, 2, 2], rows.true_rejections)
                and np.array_equal(values[:, :2, 2].sum(1), rows.false_rejections)
                and np.array_equal(values[:, 2, :].sum(1), rows.failures)
                and np.array_equal(values[:, :2, :].sum((1, 2)), rows.valid)):
            raise ValueError(f"Site results do not match the confusion counts for {policy}")


def model_table(items):
    lines = [
        "| Policy | Failure recall | Failure precision | Failure F2 | False rejection | Macro F1 | Partial F1 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for label, r in items:
        lines.append(f"| {label} | {r['detected']}/13 | {r['precision'][2]:.3f} | {r['f2']:.3f} | "
                     f"{r['false_rejected']}/82 ({r['false_rejected'] / 82:.1%}) | {r['macro']:.3f} | {r['f1'][1]:.3f} |")
    return "\n".join(lines)


def per_class_table(metrics):
    lines = ["| Policy | Class | Precision | Recall | F1 |", "|---|---|---:|---:|---:|"]
    for policy, label in PRINCIPAL.items():
        r = metrics[policy]
        for i, name in enumerate(LABELS):
            lines.append(f"| {label} | {name} | {r['precision'][i]:.3f} | {r['recall'][i]:.3f} | {r['f1'][i]:.3f} |")
    return "\n".join(lines)


def confusion_table(matrices):
    lines = ["| Policy | True usable | True partially usable | True not usable |", "|---|---|---|---|"]
    for key, label in PRINCIPAL.items():
        counts = [" · ".join(map(str, row)) for row in matrices[key]]
        lines.append(f"| {label} | {' | '.join(counts)} |")
    return "\n".join(lines)


def site_table(sites):
    lines = [
        "| Physical site | Actual valid / failed | Original false / caught | Log + robust false / caught | Blend false / caught |",
        "|---|---:|---:|---:|---:|",
    ]
    for site in sorted(sites.index.unique("heldout_site")):
        rows = sites.xs(site, level="heldout_site").loc[list(PRINCIPAL)]
        first = rows.iloc[0]
        cells = [f"{r.false_rejections} / {r.true_rejections}" for r in rows.itertuples()]
        lines.append(f"| {site} | {first.valid} / {first.failures} | {' | '.join(cells)} |")
    return "\n".join(lines)


def timing_table(timings):
    if timings is None:
        return "This run did not collect stage-one inference timings."
    lines = ["| Policy | Median site p50 (ms) | Median site p95 (ms) |", "|---|---:|---:|"]
    for policy, label in PRINCIPAL.items():
        rows = timings.loc[timings.policy.eq(policy)]
        lines.append(f"| {label} | {rows.p50_ms.median():.2f} | {rows.p95_ms.median():.2f} |")
    return "\n".join(lines) + (
        f"\n\nTiming used {timings.repeats.iloc[0]} warm repeats for each of 11 site batches "
        f"({timings.batch_n.min()}–{timings.batch_n.max()} observations). Values are medians of per-site "
        "latency percentiles on this CPU run. They include the fitted first-stage transforms and forest "
        "scores, plus score combination for the blend. They exclude RF feature extraction, bandwidth "
        "ratio creation, fitting, calibration, the second stage, and API serving."
    )


def save(fig, directory, name):
    fig.savefig(directory / name, dpi=225, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def composition_plot(audit, directory):
    fig, ax = plt.subplots(figsize=(8.8, 3.7), layout="constrained")
    offsets = np.zeros(3, dtype=int)
    sources = ["human", "human-folder", "synthetic"]
    for key, label, color in zip(CLASS_KEYS, LABELS, PALETTE, strict=True):
        values = np.array([audit["source_label_counts"][source].get(key, 0) for source in sources])
        bars = ax.barh(np.arange(3), values, left=offsets, color=color, height=0.58, label=label)
        ax.bar_label(bars, labels=[str(n) if n else "" for n in values], label_type="center",
                     color="white", weight="bold")
        offsets += values
    ax.set(yticks=range(3), yticklabels=["Reviewed", "Folder-labeled import", "Synthetic"],
           xlabel="Observations", xlim=(0, 108))
    ax.invert_yaxis()
    for i, total in enumerate(offsets):
        ax.text(total + 2, i, f"{total}", va="center", weight="bold")
    ax.legend(ncols=3, loc="upper center", bbox_to_anchor=(0.5, 1.17), frameon=False)
    save(fig, directory, "dataset_composition.png")


def comparison_plot(metrics, directory):
    fig, (left, right) = plt.subplots(1, 2, figsize=(11.4, 3.9), layout="constrained")
    for idx, key in enumerate(PRINCIPAL):
        r = metrics[key]
        left.barh(idx, r["macro"], color=PALETTE[idx], height=0.6)
        left.text(r["macro"] + 0.018, idx, f"{r['macro']:.3f}", va="center")
        right.scatter(r["false_rejected"], r["detected"], s=85, marker=("o", "s", "D")[idx],
                      color=PALETTE[idx])
        right.annotate(f"{r['detected']}/13, {r['false_rejected']}/82",
                       (r["false_rejected"], r["detected"]), xytext=(0, -17 if idx == 2 else 10),
                       textcoords="offset points", ha="center", fontsize=9)
    left.set(yticks=range(3), yticklabels=list(PRINCIPAL.values()), xlim=(0, 1), xlabel="Macro F1")
    left.invert_yaxis()
    right.set(xlabel="Valid recordings falsely rejected (out of 82)", xlim=(12.5, 21),
              ylabel="Failures detected (out of 13)", yticks=[11, 12, 13], ylim=(10.8, 13.4))
    right.grid(alpha=0.25, axis="both")
    save(fig, directory, "model_comparison.png")


def confusion_plot(matrices, directory):
    fig, axes = plt.subplots(1, 3, figsize=(11.7, 3.7), sharey=True, layout="constrained")
    names = ("Original reference", "Log + robust", "Continuous blend")
    ticks = ["Usable", "Partial", "Not usable"]
    max_count = max(matrix.max() for matrix in matrices.values())
    for ax, policy, title in zip(axes, PRINCIPAL, names, strict=True):
        matrix = matrices[policy]
        im = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=max_count)
        for (i, j), count in np.ndenumerate(matrix):
            ax.text(j, i, str(count), va="center", ha="center",
                    color="white" if count > max_count * 0.55 else "#132a40", weight="bold")
        ax.set(title=title, xticks=range(3), xticklabels=ticks, yticks=range(3), yticklabels=ticks)
    axes[0].set_ylabel("Actual class")
    fig.supxlabel("Predicted class")
    fig.colorbar(im, ax=axes, label="Observations", shrink=0.8)
    save(fig, directory, "confusion_matrices.png")


def site_plot(sites, directory):
    fig, ax = plt.subplots(figsize=(10.8, 4.8), layout="constrained")
    sites = sites.reset_index()
    valid = sites.loc[sites.policy.eq(next(iter(PRINCIPAL))) & sites.valid.gt(0)]
    order = valid.heldout_site.tolist()
    x = np.arange(len(order))
    for i, (policy, label) in enumerate(PRINCIPAL.items()):
        counts = sites.loc[sites.policy.eq(policy)].set_index("heldout_site").loc[order, "false_rejections"]
        ax.bar(x + (i - 1) * 0.23, counts, 0.22, color=PALETTE[i], label=label)
    short = [f"{site_name(r.heldout_site)}\n(n={r.valid})" for r in valid.itertuples()]
    ax.set(xticks=x, xticklabels=short, ylabel="Valid recordings falsely rejected", ylim=(0, 9))
    ax.get_xticklabels()[[site_name(site) for site in order].index("WI6P")].set_weight("bold")
    ax.legend(frameon=False, ncols=3, loc="upper center", bbox_to_anchor=(0.5, 1.13))
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    save(fig, directory, "site_false_rejections.png")

    fig, ax = plt.subplots(figsize=(7.8, 2.8), layout="constrained")
    rates_wi6p = sites.loc[sites.heldout_site.map(site_name).eq("WI6P")].set_index("policy").loc[list(PRINCIPAL)]
    bars = ax.barh(range(3), rates_wi6p.false_rejections, color=PALETTE, height=0.55)
    ax.bar_label(bars, labels=[f"{row.false_rejections}/{row.valid}" for row in rates_wi6p.itertuples()], padding=5)
    ax.set(yticks=range(3), yticklabels=list(PRINCIPAL.values()), xlim=(0, 9),
           xticks=range(9), xlabel="Valid WI6P recordings falsely rejected")
    ax.invert_yaxis()
    save(fig, directory, "wi6p_comparison.png")


def site_name(site):
    return site.split()[0].split("_", 1)[0].split("-", 1)[0]


def paired_plot(series, labels, axis_labels, denominators, directory, name):
    fig, axes = plt.subplots(1, 2, figsize=(10.7, 3.8), sharey=True, layout="constrained")
    for ax, values, text, denominator in zip(axes, series, axis_labels, denominators, strict=True):
        bars = ax.barh(range(len(labels)), values, color="#385a80", height=0.6)
        ax.bar_label(bars, labels=[f"{n}/{denominator}" for n in values], padding=4, fontsize=9)
        ax.set(yticks=range(len(labels)), yticklabels=labels, xlabel=text, xlim=(0, max(values) * 1.24))
        ax.xaxis.set_major_locator(MaxNLocator(integer=True, prune="upper"))
        ax.grid(axis="x", alpha=0.25)
        ax.set_axisbelow(True)
    axes[0].invert_yaxis()
    save(fig, directory, name)


def build_publication(csv, root, out):
    manifest = read_json(root / "run_manifest.json")
    digest = sha256_file(csv)
    if digest != manifest["datasets_sha256"]["augmented"]:
        raise ValueError("Submission run and input dataset checksum differ")
    # Verify the saved inputs to the report before using any of their counts.
    def artifact(run, name):
        path = root / run / name
        if sha256_file(path) != manifest["runs"][run]["outputs_sha256"][name]:
            raise ValueError(f"Artifact checksum mismatch for {run}/{name}")
        return path

    aug, replay, cross = "augmented-reference", "supervised-replay", "cross-station"
    audit = read_json(artifact(aug, "dataset_audit.json"))
    if (audit["csv_sha256"] != digest or audit["all_rows"] != 260 or audit["known_10mhz_real_rows"] != 95
            or audit["known_10mhz_site_count"] != 11
            or audit["source_counts"] != {"human": 96, "human-folder": 91, "synthetic": 73}):
        raise ValueError("Unexpected augmented or confirmed evaluation cohort")
    archive = read_json(artifact(aug, "aggregate_confusion_matrices.json"))
    diagnosis = read_json(artifact(replay, "confusion_matrices.json"))
    confusions = read_json(artifact(cross, "confusion_matrices.json"))
    saved = pd.read_csv(artifact(cross, "model_metrics.csv")).set_index(["scenario", "policy"])
    original = pd.read_csv(artifact(aug, "model_metrics.csv")).set_index(["scenario", "model"])
    source_block = pd.read_csv(artifact(aug, "source_block_metrics.csv")).set_index("model")
    supervised = pd.read_csv(artifact(replay, "model_metrics.csv")).set_index(["scenario", "policy"])
    sites = pd.read_csv(artifact(cross, "per_site_metrics.csv")).set_index(["scenario", "policy", "heldout_site"])
    sites = sites.loc[PRIMARY]
    matrices = {k: np.array(confusions[PRIMARY][k]) for k in PRINCIPAL}
    reference = next(iter(PRINCIPAL))
    if not (np.array_equal(matrices[reference], archive[f"{PRIMARY}__{reference}"])
            and np.array_equal(matrices[reference], diagnosis[PRIMARY][reference])):
        raise ValueError("Original Isolation Forest confusion matrix differs across runners")
    check_sites(sites, matrices)
    metrics = {k: checked_rates(m, saved.loc[PRIMARY, k]) for k, m in matrices.items()}
    expected = [(12, 19, 0.638), (12, 15, 0.651), (13, 14, 0.673)]
    observed = [(r["detected"], r["false_rejected"], round(r["macro"], 3)) for r in metrics.values()]
    if observed != expected:
        raise ValueError(f"Frozen headline results changed: {observed}")

    controls = [(label, checked_rates(np.array(confusions[PRIMARY][key]), saved.loc[PRIMARY, key]))
                for key, label in CONTROLS.items()]
    historical = [(label, checked_rates(np.array(archive[f"{PRIMARY}__{key}"]), original.loc[PRIMARY, key]))
                  for key, label in HISTORICAL_AUGMENTED.items()]
    tuned = [(label, checked_rates(np.array(diagnosis[PRIMARY][key]), supervised.loc[PRIMARY, key]))
             for key, label in SUPERVISED.items()]
    fixed_import, tuned_import = [], []
    for i, (key, label) in enumerate(IMPORT_MODELS.items()):
        if i < 4:
            scenario = PRIMARY if i == 0 else SOURCE_ABLATION
            r = checked_rates(np.array(confusions[scenario][key]), saved.loc[scenario, key])
            fixed_import.append((label, r))
        else:
            r = checked_rates(np.array(diagnosis[IMPORTED][key]), supervised.loc[IMPORTED, key])
            tuned_import.append((label, r))
    augmented_import = [
        (f"{scenario_label} / {model_label}",
         checked_rates(np.array(archive[f"{scenario}__{model}"]), original.loc[scenario, model]))
        for scenario, scenario_label in (
            (IMPORTED, "Imports"),
            ("imported_plus_synthetic_training_unknown_site_frequency", "Imports + synthetic"),
            ("unparented_synthetic_training_unknown_frequency", "Unparented synthetic"),
        )
        for model, model_label in (("multiclass_xgboost", "multiclass XGBoost"),
                                   ("two_stage_logistic", "two-stage logistic"),
                                   (reference, "two-stage Isolation Forest"))
    ]
    timings = None
    if "inference_runtime.csv" in manifest["runs"][cross]["outputs_sha256"]:
        timings = pd.read_csv(artifact(cross, "inference_runtime.csv"))
        if len(timings) != 33 or timings.duplicated(["policy", "heldout_site"]).any():
            raise ValueError("Expected timings for each principal model and physical site")

    figs = out.parent / "figures" / "cs523-submission"
    figs.mkdir(parents=True, exist_ok=True)
    composition_plot(audit, figs)
    comparison_plot(metrics, figs)
    confusion_plot(matrices, figs)
    site_plot(sites, figs)
    focus = [reference, "log_robust_valid_20", "integrity_valid_20", "levels_valid_20", "stability_blend_valid_20"]
    failure_sites = [
        sites.xs(site, level="heldout_site").loc[focus]
        for site in sites.index.unique("heldout_site") if site_name(site) in {"KD1LE", "N5BRG"}
    ]
    paired_plot([s.true_rejections for s in failure_sites],
                ["Original reference", "Log + robust", "Signal integrity alone", "Native level alone", "Continuous blend"],
                ["KD1LE failures detected", "N5BRG failures detected"], [9, 4], figs, "failure_site_detection.png")
    transfer = fixed_import + tuned_import
    paired_plot([[r[key] for _, r in transfer] for key in ("detected", "false_rejected")],
                [label for label, _ in transfer], ["Failures detected", "Valid recordings falsely rejected"],
                [13, 82], figs, "imported_training.png")
    packages = ", ".join(f"{name} {value}" for name, value in manifest["packages"].items())
    sources = [(label, audit["source_counts"][key], audit["source_label_counts"][key]) for key, label in
               (("human", "Reviewed"), ("human-folder", "Folder-labeled imports"), ("synthetic", "Synthetic"))]
    source_lines = "\n".join(
        f"| {label} | {n} | {' | '.join(str(counts.get(key, 0)) for key in CLASS_KEYS)} |"
        for label, n, counts in sources
    )
    v2_line = ""
    if "v2-reviewed" in manifest["runs"]:
        profile = read_json(artifact("v2-reviewed", "dataset_profile.json"))
        v2 = pd.read_csv(artifact("v2-reviewed", "model_metrics.csv")).set_index("model").loc[reference]
        v2_line = (
            f"The separate historical three-class v2 export had {profile['observations']} rows and "
            f"{profile['sites']} physical-site groups. Its two-stage Isolation Forest had macro F1 "
            f"{v2.macro_f1:.3f} and failure recall {v2.not_usable_recall:.1%}. "
            "The historical export has its own cohort and split manifest. [Historical v2 report](V2_THREE_LEVEL_EVALUATION.md)"
        )
    out.write_text(f"""# Scalable Machine Learning for RF Observation Quality Assessment

**University of Alabama · CS523 final project · Executive summary**

The project evaluates whether compact RF measurements can distinguish usable, partially usable and failed observations across receiving stations. On the 95 confirmed 10 MHz recordings, the continuous anomaly blend had the strongest observed result among the confirmed-only policies evaluated here. It caught **{metrics['stability_blend_valid_20']['detected']}/13** failures and falsely rejected **{metrics['stability_blend_valid_20']['false_rejected']}/82** valid recordings. The cohort has been studied repeatedly and all failures came from two physical sites. Keep the original two-stage Isolation Forest as the research reference and evaluate the blend prospectively on new sites.

## 1. Dataset and validity

| Source | Total | Usable | Partially usable | Not usable |
|---|---:|---:|---:|---:|
{source_lines}

![Observation counts by provenance and class](figures/cs523-submission/dataset_composition.png)

The confirmed real-data benchmark consists of **95 reviewed, frequency-confirmed 10 MHz recordings across 11 physical sites**. It contains 55 usable, 27 partially usable and 13 not usable recordings. One reviewed 15 MHz observation is outside the benchmark. Folder labels describe the imported data's categories. The 91 imports have no verified site or frequency metadata. The 73 synthetic rows include {audit['synthetic_unique_feature_hashes']} distinct feature fingerprints and {audit['synthetic_derived_parent_count']} records with known imported parents.

The runners validate class labels and provenance, use an allowlist of compact RF summaries, and screen feature columns and fit preprocessing within training partitions. Median imputation where applicable, log scales and robust scaling are learned in the fit. Known observation IDs, declared hashes and RF fingerprints are checked across relevant holdouts. Synthetic training additions preserve parent separation, exclude unmatched parent-dependent samples where required by the protocol, and are deduplicated for the historical comparisons. Synthetic rows never enter real-data testing. [Data and label provenance](../data/README.md) · [Optimization protocol](OBSERVATION_MODEL_OPTIMIZATION.md)

## 2. Evaluation methodology

The outer evaluation holds out each physical site in turn, including the co-located KD1LE nodes as one group. Each confirmed observation contributes one held-out prediction per model. The common confirmed-only second stage is a balanced logistic classifier for usable versus partially usable, fitted on valid training rows. The original first-stage forest learns from both valid classes and uses its original decision boundary. The two new anomaly policies use a 20% false rejection budget in pooled **inner held-out valid-site scores**. This is a calibration target, and the outer site rejection rate can exceed it. Each fold's thresholds and weights are fitted without outer labels. Failure metrics use not usable as positive. False rejection divides valid recordings predicted not usable by all 82 valid recordings. Zero predicted positives receive zero precision.

{v2_line}

## 3. Confirmed 10 MHz results

{model_table((label, metrics[key]) for key, label in PRINCIPAL.items())}

![Macro F1 and the failure-detection versus false-rejection comparison](figures/cs523-submission/model_comparison.png)

The left panel compares macro F1 over all three classes. The right panel shows counts on the same 95 held-out recordings. An improvement on these observations does not estimate change on new failure sites.

{per_class_table(metrics)}

**Confusion counts.** Each triple follows predicted usable, partially usable, then not usable.

{confusion_table(matrices)}

![Confusion matrices for the original Isolation Forest, log and robust Isolation Forest, and continuous blend](figures/cs523-submission/confusion_matrices.png)

### Optimization and controls

{model_table(controls)}

Earlier 20% valid-only Isolation Forest calibration saved one false rejection and decreased partial-class F1 from 0.545 to 0.512. The historical supervised and hybrid selections did not recover a confirmed failure. The final run preserves those archived results and replays the locked 20% supervised selections without repeating the search.

The log + robust forest uses training-fitted log transforms for heavy-tailed, nonnegative measures, median imputation and IQR scaling. It changes within-site score order in seven of 11 folds, retains the original 12 detections, and reduces false rejection by four. The continuous blend separately models native level and signal integrity. It aligns component scores with valid training medians and IQRs, downweights the family with larger score drift across valid inner held-out sites, and calibrates the weighted score on those inner valid holdouts. Its score order changes in nine folds. At N5BRG, the original and blend both rank failures above valid recordings, but the blend rejects more valid recordings at its fitted operating point. KD1LE has no within-site valid comparator. [Cross-station study and ranking analysis](CROSS_STATION_GENERALIZATION.md)

<details>
<summary>Original augmented confirmed-only controls</summary>

{model_table(historical)}

</details>

### Supervised failure recall

{model_table(tuned)}

The confirmed-only logistic and XGBoost fits learned patterns at the only failure site available when the other failure site was held out. Their inner failure scores were high. At KD1LE, held-out tuned scores were at most 0.026 for logistic and about 0.040 for XGBoost. At N5BRG, logistic ranked every failure below every valid observation. XGBoost ranked them below or tied with valid observations. The logistic score extrapolated to near-flat recordings with day-long zero runs and underflowed to zero. Training-only cutoff and clipping checks still caught zero confirmed failures. The replay verified class orientation, feature screening, saved cutoffs and decisions. These results chiefly reflect a failure-pattern transfer problem across the two observed sites. [Supervised diagnosis and score distributions](SUPERVISED_FAILURE_RECALL.md)

### Physical sites

{site_table(sites)}

Each result cell gives false rejections among the site's valid recordings and detections among its failures. WI6P contained eight valid observations. False rejections were eight for the original, five for log + robust and six for the blend. The blend recovered one KD1LE failure and raised false rejection at N5BRG from one to three of four valid observations.

![Per-site false rejections, with valid denominators shown](figures/cs523-submission/site_false_rejections.png)

![False rejections among eight valid WI6P records](figures/cs523-submission/wi6p_comparison.png)

![Failure detections for KD1LE and N5BRG by anomaly approach](figures/cs523-submission/failure_site_detection.png)

### Inference timing

{timing_table(timings)}

## 4. Exploratory imported and synthetic training

{model_table(transfer)}

Fixed logistic uses the same 0.5 stage-one cutoff and confirmed-trained second stage in all four source conditions. Failure detection improves when imports contain examples labeled as failures. Valid imports alone leave failure recall at zero. The fixed and tuned import experiments have distinct fitting and calibration protocols. Imported failure examples include low native level and shorter zero runs than the day-long N5BRG failures. At N5BRG, adding imported failures changed the fixed logistic score ordering from every held-out failure below the valid examples to every failure above them.

![Failure detections and false rejections for training-source contrasts](figures/cs523-submission/imported_training.png)

All 91 imports have distinct declared source hashes, but their station and frequency cannot be verified from available metadata or hashes. Exact ID and fingerprint checks do not establish independent sites. Report these results as exploratory training-transfer evidence on the confirmed holdouts. [Source coverage and provenance audit](CROSS_STATION_GENERALIZATION.md#local-provenance-audit)

The separate reverse source-block experiment tests on all {source_block.loc['multiclass_xgboost', 'n']} folder-labeled imports. Multiclass XGBoost achieved macro F1 {source_block.loc['multiclass_xgboost', 'macro_f1']:.3f} and failure recall {source_block.loc['multiclass_xgboost', 'not_usable_recall']:.1%} against the folder categories. The reference runner saves this comparison separately in `source_block_metrics.csv`.

<details>
<summary>Historical augmented training runs, also exploratory</summary>

These variants refit on the indicated added training source and test on the same 95 reviewed recordings. Their protocols differ from the fixed-cutoff source contrasts above.

{model_table(augmented_import)}

</details>

## 5. Conclusion and threats to validity

The original Isolation Forest remains the archived reference. The continuous blend produced the strongest confirmed-only trade-off observed in this study, with one more failure detected and five fewer false rejections. Its 13/13 recall represents nine failures at KD1LE and four at N5BRG on a cohort that informed the research questions. Eleven overall sites cannot compensate for only two independent failure-site groups. Receiver gain, acquisition conditions and missing measurements can differ by site. Establish a prospective validation cohort with additional failure sites, record receiver and acquisition context, verify the import metadata crosswalk, and lock the candidate and acceptance criteria before scoring it.

The feature-based three-class evaluator is an offline research workflow. The raw Digital RF/I/Q window models are a separate workflow. The current FastAPI feature endpoint serves binary inference, and the station alert demonstration is local and simulated. [Local API](LOCAL_API.md) · [Raw ingestion](PSWS_INGESTION.md)

## 6. Reproducibility and delivery

The run used seed **{manifest['seed']}**, Python **{manifest['python']}**, and **{packages}** on {manifest['system']} {manifest['machine']}. The Git HEAD was `{manifest['source_commit']}`. The run used the local checkout and its uncommitted research code. `run_manifest.json` records the actual source, lockfile, dataset, saved tuning input and output checksums, and the commands for each run. The augmented CSV SHA-256 is `{digest}`.

From the repository root, with the lab dataset and archived tuned-study artifacts available:

```bash
uv lock --check
uv sync --locked --python 3.12 --extra all --extra dev
uv run --locked --no-sync python scripts/reproduce_cs523_submission.py \\
  --csv data/processed/training_dataset_augmented_80.csv \\
  --prior-study results/model-optimization/augmented-tuning-10mhz \\
  --out results/cs523-submission-replay
uv run --locked --no-sync python scripts/render_dashboard_augmented_report.py \\
  --csv data/processed/training_dataset_augmented_80.csv \\
  --submission-run results/cs523-submission-replay \\
  --out results/cs523-submission-replay/publication/EXECUTIVE_SUMMARY_AUGMENTED_10MHZ.md
```

To include the separately reviewed 92-row v2 result, pass `--v2-csv ../training_dataset_v2.csv --v1-csv data/processed/training_dataset.csv` to the reproduction command. The rerun produces stage-specific CSVs, confusion JSON, diagnostic figures and runtime measurements. The publication renderer checks its inputs against the run manifest and the three principal confusion matrices against their corresponding aggregate metrics. Keep the run directories and prediction-level artifacts local. [Run inputs and artifact inventory](REPRODUCIBILITY.md#cs523-submission-reproduction) · [Verification](VERIFICATION.md)
""", encoding="utf-8")
    return out
