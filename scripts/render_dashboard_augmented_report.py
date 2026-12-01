#!/usr/bin/env python3
"""Render aggregate-only figures and executive Markdown from augmented benchmark outputs."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
import xgboost
from benchmark_dashboard_augmented import EXPERIMENTAL
from benchmark_dashboard_augmented import PRIMARY as KEY

SOURCE_ORDER = ["human", "human-folder", "synthetic"]
SOURCE_NAMES = ["Reviewed export", "Imported folder labels", "Synthetic (training only)"]
COLORS = {"usable": "#188977", "partially-usable": "#e8a53b", "not-usable": "#c65c59"}
PUBLISHED_CSV_SHA256 = "54d1e83ffac7933510c98dcedfd448dd280cc411abfcadf015382b91b425ef46"


def saveplot(fig: plt.Figure, out: Path) -> None:
    fig.savefig(out, dpi=175, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def figures(
    df: pd.DataFrame,
    metrics: pd.DataFrame,
    sites: pd.DataFrame,
    out: Path,
    confusions: dict,
    external: pd.DataFrame,
) -> None:
    out.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(9, 4.6))
    xx = np.arange(3)
    offset = np.zeros(3)
    for label in ["usable", "partially-usable", "not-usable"]:
        vals = [int(((df.label_source == src) & (df.label == label)).sum()) for src in SOURCE_ORDER]
        bars = ax.bar(
            xx,
            vals,
            bottom=offset,
            label=label.replace("-", " ").title(),
            color=COLORS[label],
            width=0.66,
        )
        for b, num, bottom in zip(bars, vals, offset, strict=True):
            if num:
                ax.text(
                    b.get_x() + b.get_width() / 2,
                    bottom + num / 2,
                    str(num),
                    ha="center",
                    va="center",
                    fontsize=10,
                    color="white" if label != "partially-usable" else "black",
                    weight="bold",
                )
        offset += vals
    ax.set_xticks(xx, SOURCE_NAMES)
    ax.set_ylabel("Observation records")
    ax.set_title("Labels by data provenance (260 exported rows)")
    ax.legend(frameon=False, ncol=3, loc="upper left")
    ax.spines[["top", "right"]].set_visible(False)
    saveplot(fig, out / "01_labels_by_source.png")

    # Clearly separate rows with verified 10 MHz and with absent frequency/site metadata.
    fig, ax = plt.subplots(figsize=(9, 3.0))
    columns = ["Confirmed 10 MHz + site", "Known 15 MHz (excluded)", "Unknown station/frequency"]
    values = [95, 1, 164]
    bars = ax.barh(columns, values, color=["#188977", "#7a86a0", "#c65c59"])
    for bar, value in zip(bars, values, strict=True):
        ax.text(
            value + 2, bar.get_y() + bar.get_height() / 2, str(value), va="center", weight="bold"
        )
    ax.set_xlim(0, 205)
    ax.invert_yaxis()
    ax.set_xlabel("Records")
    ax.set_title("Metadata coverage determines credible test eligibility")
    ax.spines[["top", "right"]].set_visible(False)
    saveplot(fig, out / "02_metadata_coverage.png")

    base = metrics[metrics.scenario == KEY].copy()
    base = base.sort_values("macro_f1")
    fig, ax = plt.subplots(figsize=(10.8, 5.8))
    name = [
        v.replace("two_stage_", "2-stage ").replace("multiclass_", "3-class ").replace("_", " ")
        for v in base.model
    ]
    col = [
        "#188977"
        if v == "two_stage_isolation_forest"
        else "#7a86a0"
        if "iforest" in v
        else "#93b0ce"
        for v in base.model
    ]
    bars = ax.barh(name, base.macro_f1, color=col)
    ax.set_xlim(0, 0.85)
    ax.set_xlabel("Pooled macro F1 (held-out stations)")
    ax.set_title("Confirmed 10 MHz: baseline models and training-only threshold policies")
    for bar, v in zip(bars, base.macro_f1, strict=True):
        ax.text(v + 0.015, bar.get_y() + bar.get_height() / 2, f"{v:.3f}", va="center", fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    saveplot(fig, out / "03_primary_model_comparison.png")

    selected = metrics.loc[
        (
            (metrics.scenario == KEY)
            & (
                metrics.model.isin(
                    [
                        "two_stage_isolation_forest",
                        "two_stage_iforest_q90",
                        "two_stage_iforest_q95",
                        "two_stage_logistic",
                        "multiclass_xgboost",
                    ]
                )
            )
        )
        | (
            (metrics.scenario != KEY)
            & (
                metrics.model.isin(
                    ["two_stage_logistic", "multiclass_xgboost", "two_stage_isolation_forest"]
                )
            )
        )
    ].copy()
    fig, ax = plt.subplots(figsize=(9.2, 6.2))
    mapping = {
        KEY: "Confirmed training only",
        EXPERIMENTAL[0]: "Exploratory · added imports",
        EXPERIMENTAL[1]: "Exploratory · added imports and synthetic",
        EXPERIMENTAL[2]: "Exploratory · added synthetic",
    }
    palette = {
        KEY: "#188977",
        "imported_training_unknown_site_frequency": "#3276bc",
        "imported_plus_synthetic_training_unknown_site_frequency": "#c18738",
        "unparented_synthetic_training_unknown_frequency": "#9e73ad",
    }
    for scenario, g in selected.groupby("scenario"):
        reference_only = scenario == KEY
        color = palette[scenario]
        ax.scatter(
            g.false_rejection_rate_valid * 100,
            g.not_usable_recall * 100,
            s=166 if reference_only else 82,
            marker="D" if reference_only else "o",
            facecolors="none" if reference_only else color,
            edgecolors=color if reference_only else "white",
            label=mapping[scenario],
            linewidths=1.8 if reference_only else 0.8,
            zorder=4 if reference_only else 3,
        )
        # Label only selected highlights, avoid clutter.
        for _, r in g.iterrows():
            if (
                (scenario == KEY and r.model == "two_stage_isolation_forest")
                or (
                    scenario == "imported_training_unknown_site_frequency"
                    and r.model == "two_stage_logistic"
                )
                or (
                    scenario == "imported_plus_synthetic_training_unknown_site_frequency"
                    and r.model == "multiclass_xgboost"
                )
            ):
                ax.annotate(
                    r.model.replace("_", " "),
                    (r.false_rejection_rate_valid * 100, r.not_usable_recall * 100),
                    xytext=(7, -10),
                    textcoords="offset points",
                    fontsize=8,
                )
    ax.set_xlabel("Valid recordings falsely rejected (%) — lower is better")
    ax.set_ylabel("Unusable recordings detected (%) — higher is better")
    ax.set_xlim(-3, 39)
    ax.set_ylim(-5, 108)
    ax.set_title("Failure detection vs false rejection on the same 95 held-out real rows")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, frameon=False, fontsize=9)
    ax.grid(alpha=0.16)
    ax.spines[["top", "right"]].set_visible(False)
    saveplot(fig, out / "04_failure_recall_vs_false_rejection.png")

    key_defs = [
        (f"{KEY}__two_stage_isolation_forest", "Confirmed training\nReference Isolation Forest"),
        (
            "imported_training_unknown_site_frequency__two_stage_logistic",
            "Exploratory training\nLogistic with imports",
        ),
        (
            "imported_plus_synthetic_training_unknown_site_frequency__multiclass_xgboost",
            "Exploratory training\nXGBoost with imports and synthetic data",
        ),
    ]
    fig, axs = plt.subplots(1, 3, figsize=(14, 4.2), constrained_layout=True)
    vmax = max(np.max(confusions[key]) for key, _ in key_defs)
    for ax, (key, title) in zip(axs, key_defs, strict=True):
        m = np.asarray(confusions[key])
        im = ax.imshow(m, cmap="Blues", vmin=0, vmax=vmax)
        for i in range(3):
            for j in range(3):
                ax.text(
                    j,
                    i,
                    str(m[i, j]),
                    ha="center",
                    va="center",
                    fontsize=12,
                    weight="normal",
                    color="white" if m[i, j] > 0.58 * vmax else "#182434",
                )
        ax.set_xticks([0, 1, 2], ["Usable", "Partial", "Not usable"], rotation=25)
        ax.set_yticks([0, 1, 2], ["Usable", "Partial", "Not usable"])
        ax.set_xlabel("Predicted label")
        ax.set_ylabel("True label")
        ax.set_title(title, fontsize=10)
    fig.colorbar(im, ax=axs, shrink=0.73, label="Held-out observations")
    saveplot(fig, out / "05_three_confusion_matrices.png")

    base_site = sites[
        (sites.scenario == KEY) & (sites.model == "two_stage_isolation_forest")
    ].sort_values("false_rejections")
    fig, ax = plt.subplots(figsize=(10, 5.4))
    ax.barh(
        base_site.heldout_site,
        base_site.false_rejections,
        color="#c65c59",
        label="False rejections",
    )
    ax.barh(
        base_site.heldout_site,
        base_site.missed_failures,
        left=base_site.false_rejections,
        color="#e8a53b",
        label="Missed failures",
    )
    ax.set_xlabel("Misclassified observations (counts)")
    ax.set_title("Reference Isolation Forest: where errors occur by held-out site")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    saveplot(fig, out / "06_reference_errors_by_station.png")

    data = df[["label_source", "label", "feature__rms_native_mean"]].dropna().copy()
    data["log_rms"] = np.log10(np.maximum(data.feature__rms_native_mean, 1e-12))
    groups = []
    names = []
    for source in SOURCE_ORDER:
        for label in ("usable", "partially-usable", "not-usable"):
            rows = data[(data.label_source == source) & (data.label == label)]
            if len(rows):
                groups.append(rows.log_rms.to_numpy())
                names.append(f"{source}\n{label}")
    fig, ax = plt.subplots(figsize=(12.5, 4.3))
    box = ax.boxplot(groups, patch_artist=True, showfliers=True, flierprops={"markersize": 2.7})
    for patch, name in zip(box["boxes"], names, strict=True):
        patch.set_facecolor(COLORS[name.split("\n")[-1]])
        patch.set_alpha(0.76)
    ax.set_xticks(range(1, len(names) + 1), names, rotation=35, ha="right", fontsize=8)
    ax.set_ylabel("log10(RMS amplitude in native units)")
    ax.set_title(
        "Amplitude distributions differ by source and label; synthetic values can be extreme"
    )
    ax.grid(axis="y", alpha=0.15)
    ax.spines[["top", "right"]].set_visible(False)
    saveplot(fig, out / "07_rms_amplitude_source_shift.png")

    if len(external):
        ex = external.sort_values("macro_f1")
        fig, ax = plt.subplots(figsize=(9, 4.2))
        bars = ax.barh(ex.model.str.replace("_", " "), ex.macro_f1, color="#7a86a0")
        for b, val in zip(bars, ex.macro_f1, strict=True):
            ax.text(val + 0.012, b.get_y() + b.get_height() / 2, f"{val:.3f}", va="center")
        ax.set_xlim(0, 0.92)
        ax.set_xlabel("Macro F1 on imported folder-labeled recordings")
        ax.set_title("Reverse source-block test (91 rows, station and frequency UNKNOWN)")
        ax.spines[["top", "right"]].set_visible(False)
        saveplot(fig, out / "08_imported_source_block.png")


def fm(x: float) -> str:
    return f"{x:.3f}"


def model_table(frame: pd.DataFrame, site: bool = False) -> str:
    headers = [
        "Model",
        "Macro F1",
        "Failure recall",
        "Failure precision",
        "False rejection",
        "Partial F1",
    ]
    if site:
        headers += ["Site macro F1 (mean ± SD)"]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] + ["---:"] * (len(headers) - 1)) + " |",
    ]
    for _, r in frame.iterrows():
        cols = [
            r.model.replace("_", " "),
            fm(r.macro_f1),
            f"{100 * r.not_usable_recall:.1f}%",
            f"{100 * r.not_usable_precision:.1f}%",
            f"{100 * r.false_rejection_rate_valid:.1f}%",
            fm(r.partially_usable_f1),
        ]
        if site:
            cols.append(f"{r.site_macro_f1_mean:.3f} ± {r.site_macro_f1_std:.3f}")
        lines.append("| " + " | ".join(cols) + " |")
    return "\n".join(lines)


def read_report_data(csv: Path, audit: dict) -> pd.DataFrame:
    data = csv.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest != audit.get("csv_sha256"):
        raise ValueError("The CSV checksum does not match dataset_audit.json")
    # The narrative and cohort labels describe the published 260-row snapshot.
    if digest != PUBLISHED_CSV_SHA256:
        raise ValueError("This report template requires the published augmented CSV")
    return pd.read_csv(io.BytesIO(data), low_memory=False)


def render(csv: Path, results: Path, out: Path, repo_commit: str) -> Path:
    audit = json.loads((results / "dataset_audit.json").read_text(encoding="utf-8"))
    df = read_report_data(csv, audit)
    metrics = pd.read_csv(results / "model_metrics.csv")
    if set(EXPERIMENTAL) - set(metrics.scenario):
        raise ValueError("Report requires benchmark outputs generated with --include-exploratory")
    sites = pd.read_csv(results / "per_site_metrics.csv")
    try:
        external = pd.read_csv(results / "source_block_metrics.csv")
    except pd.errors.EmptyDataError as error:
        raise ValueError("Report requires the exploratory source-block results") from error
    conf = json.loads((results / "aggregate_confusion_matrices.json").read_text(encoding="utf-8"))
    figs = out.parent / "figures" / "augmented-quality"
    primary = metrics[metrics.scenario == KEY]
    imported = metrics[metrics.scenario == "imported_training_unknown_site_frequency"]
    both = metrics[metrics.scenario == "imported_plus_synthetic_training_unknown_site_frequency"]
    synthetic = metrics[metrics.scenario == "unparented_synthetic_training_unknown_frequency"]
    primary_models = primary.set_index("model")
    reference = primary_models.loc["two_stage_isolation_forest"]
    q90 = primary_models.loc["two_stage_iforest_q90"]
    q95 = primary_models.loc["two_stage_iforest_q95"]
    il = imported[imported.model == "two_stage_logistic"].iloc[0]
    xs = both[both.model == "multiclass_xgboost"].iloc[0]
    base_cm = np.asarray(conf[f"{KEY}__two_stage_isolation_forest"])
    imported_cm = np.asarray(conf[f"{EXPERIMENTAL[0]}__two_stage_logistic"])
    combined_cm = np.asarray(conf[f"{EXPERIMENTAL[1]}__multiclass_xgboost"])
    valid, failed = base_cm[:2].sum(), base_cm[2].sum()
    detected, rejected = base_cm[2, 2], base_cm[:2, 2].sum()
    source_block = external.sort_values("macro_f1", ascending=False)
    figbase = "figures/augmented-quality/"
    md = f"""# Executive summary — Augmented PSWS RF observation quality assessment

**Evaluation snapshot:** November 30, 2026

**Purpose:** Reference evaluation of the 260-row augmented PSWS export and its training-source sensitivity experiments. The follow-up tuning report covers calibration and WI6P diagnostics.

**Repository:** [DanielLecorchick/ml-rf-quality-model](https://github.com/DanielLecorchick/ml-rf-quality-model)

**Starting benchmark revision:** `{repo_commit}`

**Dataset SHA-256:** `{audit["csv_sha256"]}`

**Modeling code:** `scripts/benchmark_dashboard_augmented.py` (companion report-rendering script included)

## Executive decision

The confirmed benchmark uses {audit["known_10mhz_real_rows"]} reviewed 10 MHz observations from {audit["known_10mhz_site_count"]} physical-site groups. Its original two-stage Isolation Forest obtained **macro F1 {reference.macro_f1:.3f}**, detected **{detected}/{failed} unusable observations ({100 * reference.not_usable_recall:.1f}% recall)**, and falsely rejected **{rejected}/{valid} valid observations ({100 * reference.false_rejection_rate_valid:.1f}%)**.

Adding the {len(df[df.label_source == "human-folder"])} imported folder-labeled records to *training* yielded an exploratory two-stage logistic result of **macro F1 {il.macro_f1:.3f}; failure recall {100 * il.not_usable_recall:.1f}%; false rejection {100 * il.false_rejection_rate_valid:.1f}%** on the same 95 known-site test rows. Adding both imported data and deduplicated synthetic records yielded multiclass XGBoost **macro F1 {xs.macro_f1:.3f}; failure recall {100 * xs.not_usable_recall:.1f}%; false rejection {100 * xs.false_rejection_rate_valid:.1f}%**. **Do not represent either as a verified generalization gain** until the imported station identities and frequencies are recovered. Unknown station overlap could invalidate the purported independent-site boundary.

The newly supplied CSV contains **260 rows** but not 260 independent, frequency-confirmed, human-reviewed examples. Synthetic records are training-only and never appear in scored real test sets.

## 1. Data audit and provenance

| Population | Records | Usable | Partially usable | Not usable | Test eligibility |
|---|---:|---:|---:|---:|---|
| Reviewed export (`human`) | 96 | 55 | 28 | 13 | Only 95 frequency-confirmed 10 MHz rows enter primary LOSO; one 15 MHz row excluded |
| Imported folder labels (`human-folder`) | 91 | 45 | 28 | 18 | Not eligible for verified site-held-out 10 MHz testing: site and frequency unknown |
| Artificially constructed (`synthetic`) | 73 | 0 | 24 | 49 | **Training-only**; construction labels are not independent human reviews |
| **Total** | **260** | **100** | **80** | **80** | **95** eligible for the primary known-site test |

![Label composition by source]({figbase}01_labels_by_source.png)

*Figure 1 — Exact label counts by source.* The apparent class balance relies heavily on constructed examples, particularly **49/80 failed labels from synthetic rows**. Only 31 non-synthetic failed examples exist, with 18 of those coming from imported folders of unverified station and frequency.

![Metadata coverage]({figbase}02_metadata_coverage.png)

*Figure 2 — Metadata completeness.* The verified 10 MHz test uses 95 reviewed rows (55 usable, 27 partially usable, 13 failed). One reviewed row is explicitly 15 MHz and excluded. The 91 imported and 73 synthetic rows (164 total) lack station and frequency. **Do not silently assume they are 10 MHz.**

### Provenance and data integrity

- **127 RF feature fields** and **{audit["compact_feature_columns"]} predeclared compact candidate summaries**; {audit["rows_with_missing_compact_features"]} rows have missing values among compact candidates ({audit["missing_compact_cells"]} missing compact cells). Feature selection, imputation, and scaling are done within each training partition.
- The file contains **73 synthetic rows but {audit["synthetic_unique_feature_hashes"]} unique synthetic feature fingerprints**; nine flatline examples have identical fingerprints and were deduplicated *for training* so they are not over-weighted as independent examples.
- **39 synthetic records are explicitly derived from imported parent recordings**, with parent IDs and source checksums. Parent/source exclusion and exact fingerprint checks were implemented; these do not replace actual station identity checks.
- Imported labels are **folder-assigned** (`human-folder`), rather than documented independent expert adjudications. All reviewer fields are blank. Source-specific labeling differences and recording provenance must be reviewed.
- Missing-feature patterns can correlate with failures. Several reviewed failed recordings have many missing feature columns. No target labels, station names, reviewer metadata, or frequency fields enter the predictors.

![RF RMS feature distributions by source]({figbase}07_rms_amplitude_source_shift.png)

*Figure 3 — Native RMS amplitude on a log scale.* The synthetic failures include amplitude ranges not represented by the normal reviewed failures. This creates a real risk that models identify the synthetic construction process rather than real failure mechanisms. Absolute amplitude alone is not a valid failure criterion.

## 2. Evaluated models and safeguards

**Available inputs:** This CSV contains observation-level RF summaries, *not* raw Digital RF / I/Q windows. We ran the repository's existing summary-feature models—majority, logistic regression, XGBoost, and Isolation Forest, including the two-stage designs. The waveform-only CNN/InceptionTime, MultiROCKET, and convolutional autoencoder **cannot be scientifically run on this CSV alone**. Their original `(N,2,T)` I/Q input and independently reviewed window labels are not present.

**Primary evaluation:** hold out each of the 11 confirmed physical-site groups once; fit the model only on other known 10 MHz reviewed observations; aggregate exactly one held-out prediction per known 10 MHz row. Primary baseline hyperparameters and thresholds are unchanged from `benchmark_dashboard_v2.py`. All labels, test metrics, confusion matrices, and added source counts are saved as aggregate outputs; no individual laboratory records are distributed with this report.

**Exploratory sources:** additional cases append folder-labeled real recordings, deduplicated synthetic records, or unparented synthetic records **only to training in each outer known-site fold**. Exact observation-ID, parent-ID, source-checksum, and RF-fingerprint overlap exclusions are enforced. **These measures cannot rule out real-world station overlap** when the imported station field is blank. Thus these cases are sensitivity studies, not valid final proofs of new-station generalization.

**Refinement trials:** Isolation Forest 90th/95th percentiles of the anomaly scores of valid *training* rows, a robust-scaled anomaly variant, and supervised inner training-only stratified out-of-fold thresholds. The inner stratified folds are not independent physical-site validation because the 13 real failed examples come from only two sites. Parameters were not selected from outer test results, and no claims of validated deployment thresholds are made.

## 3. Results on confirmed 10 MHz, known-site holdouts

{model_table(primary, site=True)}

*Macro F1 is computed on the pooled held-out predictions; site macro F1 (mean ± sample SD) describes variability across 11 heterogeneous held-out site groups. These are different aggregations, and site folds often contain only one class. All F1 scores are unitless. False rejection = fraction of the 82 genuinely usable or partially usable observations labeled `not-usable`.*

![Primary classification results]({figbase}03_primary_model_comparison.png)

*Figure 4 — Six reference policies and five training-only refinements on the confirmed 10 MHz holdouts. Bars show pooled macro F1, and the table above reports failure recall and false rejection.*

### Main confusion matrix and station errors

**Reference two-stage Isolation Forest confusion matrix** (rows = actual, columns = predicted, in order usable / partial / not usable):

```text
{np.array2string(base_cm)}
```

It detects **{detected} of {failed}** failed observations and rejects **{rejected} of {valid} valid** observations.

![Per-site error distribution]({figbase}06_reference_errors_by_station.png)

*Figure 5 — Valid recordings rejected and failures missed by the reference Isolation Forest, grouped by held-out physical site.*

### Refinement outcome

- Training-only q90 and q95 cutoffs gave false rejection rates of **{q90.false_rejection_rate_valid:.1%}** and **{q95.false_rejection_rate_valid:.1%}**, with failure recall of **{q90.not_usable_recall:.1%}** and **{q95.not_usable_recall:.1%}**.
- Supervised threshold selection from training-only, row-stratified out-of-fold predictions gave failure recall of **{primary_models.loc["two_stage_logistic_oof", "not_usable_recall"]:.1%}** for logistic regression and **{primary_models.loc["two_stage_xgboost_oof", "not_usable_recall"]:.1%}** for XGBoost. Only two sites supply failures.

## 4. Exploratory results using newly imported and synthetic training data

**Same 95 confirmed 10 MHz held-out test records for each scenario.** The added training sources have unknown station and/or frequency, and their possible overlap with test sites has not been excluded.

| Extra training data | Model | Macro F1 | Failure recall | False rejection | Partial F1 |
|---|---|---:|---:|---:|---:|
"""
    scenario_names = {
        "imported_training_unknown_site_frequency": "91 imported folder-labeled",
        "imported_plus_synthetic_training_unknown_site_frequency": "91 imported + 65 unique synthetic",
        "unparented_synthetic_training_unknown_frequency": "31 unique unparented synthetic",
    }
    for f in (imported, both, synthetic):
        for _, r in f.iterrows():
            md += f"| {scenario_names[r.scenario]} | {r.model.replace('_', ' ')} | {r.macro_f1:.3f} | {r.not_usable_recall * 100:.1f}% | {r.false_rejection_rate_valid * 100:.1f}% | {r.partially_usable_f1:.3f} |\n"
    md += f"""
![Failure detection and rejection tradeoff]({figbase}04_failure_recall_vs_false_rejection.png)

*Figure 6 — Failure recall versus false rejection on the same 95 confirmed test records. Outlined diamonds show confirmed-only training. Circles mark exploratory training, and coincident policies share coordinates.*

![Three confusion matrices]({figbase}05_three_confusion_matrices.png)

*Figure 7 — Confusion matrices on the same 95 confirmed 10 MHz observations. The panels using imported or synthetic training data are exploratory.* The imported-only logistic model detected **{imported_cm[2, 2]}/{failed} failures and rejected {imported_cm[:2, 2].sum()}/{valid} valid** observations. The combined-data XGBoost detected **{combined_cm[2, 2]}/{failed} failures and rejected {combined_cm[:2, 2].sum()}/{valid} valid** observations.

### Reverse, cross-source stress test (not an external frequency-verified test)

As an additional sensitivity check, models fitted on all 95 confirmed 10 MHz observations scored the **91 folder-labeled imported observations as a single held-out source block**. Their station IDs and frequencies remain unknown, and the labels originate from folder membership; these are **cross-source diagnostics, not a substitute for site-held-out or prospective testing**.

{model_table(source_block, site=False)}

![Cross-source imported block performance]({figbase}08_imported_source_block.png)

*Figure 8 — Performance on the imported folder-labeled source block.* Strong or weak performance here cannot establish behavior at an independent 10 MHz station because station and frequency provenance is incomplete.

## 5. Interpretation and recommendations

1. **Request lab metadata first:** obtain station ID, channel frequency, capture timestamp/source archive, and physical-site grouping for all 91 imported recordings. Confirm which are genuinely 10 MHz before re-running the primary benchmark. This is the highest-value action for scientific credibility.
2. **Keep synthetic strictly training-only:** the 73 construction-labeled examples are useful stress tests but may encode unrealistically extreme signal amplitudes. Group all 39 parent-derived examples with their original recordings and deduplicate identical feature fingerprints; never score synthetic rows as an independent real-data test.
3. **Retain the original Isolation Forest as the reference.** Failure cases occupy only two physical sites.
4. **Do not replace the API contract yet:** the repository's current FastAPI feature endpoint serves binary artifacts, and the three-class policies in this study are evaluators, **not serialized, tested three-class API bundles**. Version the response schema and station alert semantics only after provenance and threshold validation.
5. **Investigate WI6P and the missingness signal:** all eight WI6P rows were falsely rejected in the reference. Review receiver gain, station calibration, and spectral/continuity features before concluding that low amplitude or interference alone causes failure.
6. **Validate future refinements against new real stations:** when the lab storage migration makes more records available, collect failed cases from multiple independent sites. Reserve a genuinely untouched site/date test set for the final model selection.

## 6. Reproducibility and delivery

**Source dataset:** `training_dataset_augmented_80.csv` (SHA-256 above). Never commit the laboratory CSV, individual observation predictions, station-source paths, or derivative private I/Q data. The generated executive summary and aggregate plots are safe to review before committing.

```bash
# Existing repository with Python 3.12, uv, and its committed lockfile
uv sync --python 3.12 --locked --extra xgboost --extra dev
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
uv run --locked --no-sync python scripts/benchmark_dashboard_augmented.py \\
  --csv data/processed/training_dataset_augmented_80.csv \\
  --out results/augmented-10mhz --include-exploratory
uv run --locked --no-sync python scripts/render_dashboard_augmented_report.py \\
  --csv data/processed/training_dataset_augmented_80.csv \\
  --results results/augmented-10mhz \\
  --out results/augmented-10mhz/report/EXECUTIVE_SUMMARY_AUGMENTED_10MHZ.md
```

**Files:** `results/augmented-10mhz/model_metrics.csv`, `per_site_metrics.csv`, `source_block_metrics.csv`, `thresholds_and_train_counts.csv`, `aggregate_confusion_matrices.json`, `source_block_confusions.json`, and `dataset_audit.json`. `docs/EXECUTIVE_SUMMARY_AUGMENTED_10MHZ.md` links the eight aggregate figures in `docs/figures/augmented-quality/`. Outputs in `results/` should stay Git-ignored.

**Execution environment:** The benchmark audit records Python **{audit["python"]}**. The report renderer used NumPy **{np.__version__}**, pandas **{pd.__version__}**, scikit-learn **{sklearn.__version__}**, and XGBoost **{xgboost.__version__}**. This study evaluates CPU models from tabular RF summaries.

**Repository delivery:** This evaluation is prepared for publication with its source code, tests, executive summary, and aggregate figures. The underlying laboratory dataset and detailed evaluation results remain local and Git-ignored.
"""
    figures(df, metrics, sites, figs, conf, external)
    out.write_text(md, encoding="utf-8")
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--csv", required=True, type=Path)
    inputs = p.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--results", type=Path, help="Historical augmented benchmark directory")
    inputs.add_argument("--submission-run", type=Path, help="Completed CS523 reproduction directory")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--source-commit", default="61f673cb2e977a575c2b48013e23a53b756c831f")
    a = p.parse_args()
    try:
        if a.submission_run:
            from _cs523_submission_report import build_publication

            print(build_publication(a.csv, a.submission_run, a.out))
        else:
            print(render(a.csv, a.results, a.out, a.source_commit))
    except (OSError, ValueError, KeyError, IndexError) as error:
        p.error(str(error))


if __name__ == "__main__":
    main()
