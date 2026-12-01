#!/usr/bin/env python3
"""Replay saved 10 MHz supervised decisions and test narrow training-only remedies."""

from __future__ import annotations

import argparse
import json
from importlib.metadata import version
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from _dashboard_augmented_optimization import (
    IMPORTED,
    SEED,
    SUPERVISED,
    Config,
    append_imports,
    feature_options,
    fit_config,
    inner_splits,
    labels,
    metrics,
    valid_cutoff,
)
from benchmark_dashboard_augmented import (
    PRIMARY,
    partitions,
    read_augmented,
    validate_no_primary_test_leakage,
)
from benchmark_dashboard_optimization import feature_sets
from benchmark_dashboard_v2 import (
    CLASSES,
    LABEL_TO_INT,
    _fit,
    _logistic,
    site_groups,
    train_columns,
)
from scipy.special import expit
from xgboost import DMatrix

from rf_quality.provenance import sha256_file

BUDGET = 20
REFERENCE = "two_stage_isolation_forest"
STAGES = ("fit", "inner_oof", "test")
KEYS = ["scenario", "policy", "heldout_site"]


def check_split(train, test, record):
    for frame, key in ((train, "fit_known_observation_ids"), (test, "test_observation_ids")):
        if frame.observation_id.tolist() != record[key]:
            raise ValueError(f"Saved fold membership differs for {record['heldout_site']}")
    validate_no_primary_test_leakage(train, test)


def check_inner(train, inner, saved):
    actual = [
        {"fit_known_observation_ids": train.observation_id.iloc[tr].tolist(),
         "validation_observation_ids": train.observation_id.iloc[va].tolist()}
        for tr, va in inner
    ]
    if actual != saved:
        raise ValueError("Saved inner memberships differ from the replay")


def matrix(fit, train, frame, bounded=False):
    x = frame[fit.columns]
    if bounded:
        training = train[fit.columns]
        x = x.clip(lower=training.min(), upper=training.max(), axis=1)
    return x.to_numpy(float)


def supervised_scores(kind, fit, x):
    if not np.array_equal(fit.model.classes_, [0, 1]):
        raise ValueError("Expected binary classes [valid, failure]")
    p = fit.model.predict_proba(x)[:, 1].astype(float)
    if kind == "logistic":
        logit = fit.model.decision_function(x)
    else:
        logit = fit.model.predict(x, output_margin=True).astype(float)
    np.testing.assert_allclose(p, expit(logit), atol=2e-7, rtol=0)
    return {"failure_probability": p, "failure_logit": logit}


def probability_traces(kind, cfg, columns, train, outer_fit, inner, test, *, bounded=False):
    fit = fit_config(kind, cfg, outer_fit, columns)
    if fit is None:
        raise ValueError(f"No varying outer training columns for {kind}")
    train_scores = supervised_scores(kind, fit, matrix(fit, outer_fit, outer_fit, bounded))
    test_scores = supervised_scores(kind, fit, matrix(fit, outer_fit, test, bounded))
    oof = {name: np.full(len(train), np.nan) for name in train_scores}
    inner_fold = np.full(len(train), -1)
    for index, (fit_rows, vi) in enumerate(inner):
        estimator = fit_config(kind, cfg, fit_rows, columns)
        if estimator is None:
            raise ValueError(f"No varying inner training columns for {kind}")
        scores = supervised_scores(kind, estimator, matrix(estimator, fit_rows, train.iloc[vi], bounded))
        for name, values in scores.items():
            oof[name][vi] = values
        inner_fold[vi] = index
    if any(not np.isfinite(values).all() for values in oof.values()) or (inner_fold < 0).any():
        raise ValueError("Missing out-of-fold supervised scores")
    oof["inner_fold"] = inner_fold
    return fit, (train_scores, oof, test_scores)


def score_rows(tag, frame, stage, scores, threshold, predicted=None):
    return pd.DataFrame({
        **tag, "partition": stage, "observation_id": frame.observation_id.to_numpy(),
        "true_site": frame.physical_site.to_numpy(), "true_label": frame.label.to_numpy(),
        "label_source": frame.label_source.to_numpy(), **scores,
        "threshold": threshold if np.isfinite(threshold) else np.nan,
        "reject": scores.get("failure_probability", scores.get("anomaly_score")) >= threshold,
        "predicted_label": np.asarray(CLASSES)[predicted] if predicted is not None else None,
    })


def feature_effects(kind, fit, train, test):
    """Mean additive failure logit contributions relative to confirmed in-fit valid scores."""
    valid = train.loc[train.label.ne("not-usable") & train.label_source.eq("human")]
    y = test.label.eq("not-usable")
    if not y.any():
        return []
    x, reference = matrix(fit, train, test.loc[y]), matrix(fit, train, valid)
    if kind == "logistic":
        preprocess = fit.model[:-1]
        center = preprocess.transform(reference).mean(axis=0)
        shifts = (preprocess.transform(x) - center) * fit.model[-1].coef_[0]
    else:
        model = fit.model.get_booster()
        center = model.predict(DMatrix(reference, nthread=1), pred_contribs=True)[:, :-1].mean(axis=0)
        shifts = model.predict(DMatrix(x, nthread=1), pred_contribs=True)[:, :-1] - center
    observed = test.loc[y, fit.columns]
    fitted_range = train[fit.columns]
    outside = observed.lt(fitted_range.min()) | observed.gt(fitted_range.max())
    return [
        {"feature": name, "mean_logit_shift": float(shift), "above_or_below_fit_range": int(outside[name].sum()),
         "heldout_failures_missing": int(observed[name].isna().sum())}
        for name, shift in zip(fit.columns, shifts.mean(axis=0), strict=True)
    ]


def saved_selection(locked, scenario, site, kind, method):
    choice = locked[scenario, site, f"{kind}_tuned_20"]
    if choice["inner_method"] != method:
        raise ValueError(f"Saved inner protocol differs for {site}")
    return Config(**json.loads(choice["config"])), choice


def replay_site(parts, features, locked, fold, train, test, include_exploratory):
    site = fold["heldout_site"]
    check_split(train, test, fold)
    method, split = inner_splits(train, train.physical_site.to_numpy())
    check_inner(train, split, fold["inner"][method])
    inner = [(train.iloc[ti], vi) for ti, vi in split]
    outer_fit = {PRIMARY: train}
    inners = {PRIMARY: inner}
    if include_exploratory:
        outer_fit[IMPORTED] = append_imports(parts, train, test)
        inners[IMPORTED] = [
            (append_imports(parts, fit, test, train.iloc[vi]), vi) for fit, vi in inner
        ]

    cols = train_columns(train[features["full"]], np.arange(len(train)))
    ytrain = labels(train)
    stage2 = _logistic(
        train.loc[ytrain < 2, cols].to_numpy(float), ytrain[ytrain < 2], SEED,
    )
    partial = (stage2.predict_proba(test[cols].to_numpy(float))[:, 1] >= 0.5).astype(int)

    traces, settings, effects = [], [], []
    for kind in SUPERVISED:
        tuned, choice = saved_selection(locked, PRIMARY, site, kind, method)
        cases = [(PRIMARY, f"two_stage_{kind}", Config(), None), (PRIMARY, f"{kind}_tuned_20", tuned, choice)]
        if include_exploratory:
            imported, saved = saved_selection(locked, IMPORTED, site, kind, method)
            cases.append((IMPORTED, f"{kind}_tuned_20", imported, saved))
        cache = {}
        for scenario, policy, cfg, saved in cases:
            key = scenario, cfg.key()
            fit_rows = outer_fit[scenario]
            if key not in cache:
                cache[key] = probability_traces(
                    kind, cfg, features[cfg.features], train, fit_rows, inners[scenario], test,
                )
            fit, samples = cache[key]
            if saved and fit.columns != saved["columns"]:
                raise ValueError(f"Saved columns differ for {site} and {policy}")
            cutoff = 0.5 if saved is None else saved["threshold"]
            fitted_policies = [(policy, samples, np.inf if cutoff is None else cutoff)]
            if scenario == PRIMARY and saved is not None:
                tail = valid_cutoff(samples[1]["failure_probability"][ytrain < 2], BUDGET)
                fitted_policies.append((f"{kind}_valid_tail_20", samples, tail))
                if kind == "logistic":
                    _, bounded = probability_traces(
                        kind, cfg, features[cfg.features], train, fit_rows, inners[scenario], test,
                        bounded=True,
                    )
                    tail = valid_cutoff(bounded[1]["failure_probability"][ytrain < 2], BUDGET)
                    fitted_policies.append(("logistic_bounded_tail_20", bounded, tail))
            effects.extend(
                {"scenario": scenario, "policy": policy, "heldout_site": site, **row}
                for row in feature_effects(kind, fit, fit_rows, test)
            )
            yfit = labels(fit_rows)
            for name, scores, threshold in fitted_policies:
                tag = {"scenario": scenario, "policy": name, "heldout_site": site}
                predicted = np.where(scores[2]["failure_probability"] >= threshold, 2, partial)
                settings.append({
                    **tag, "inner_method": method, "columns": fit.columns,
                    "config": cfg.key(), "fit_failures": int((yfit == 2).sum()),
                    "fit_valid": int((yfit < 2).sum()),
                    "relative_failure_row_weight": float(((yfit < 2).sum() / (yfit == 2).sum()) ** cfg.weight_power),
                    "threshold": float(threshold) if np.isfinite(threshold) else None,
                })
                traces.extend(
                    score_rows(tag, frame, stage, score, threshold,
                               predicted if stage == "test" else None)
                    for stage, frame, score in zip(STAGES, (fit_rows, train, test), scores, strict=True)
                )

    ref = _fit("isolation_forest", train[cols].to_numpy(float), (ytrain == 2).astype(int), SEED)
    tag = {"scenario": PRIMARY, "policy": REFERENCE, "heldout_site": site}
    for stage, frame in (("fit", train), ("test", test)):
        anomaly = -ref.decision_function(frame[cols].to_numpy(float))
        traces.append(score_rows(tag, frame, stage, {"anomaly_score": anomaly}, 0,
                                 np.where(anomaly >= 0, 2, partial) if stage == "test" else None))
    return traces, settings, effects


def check_predictions(scores, prior, exploratory):
    expected_policies = [
        (PRIMARY, REFERENCE), *((PRIMARY, f"two_stage_{kind}") for kind in SUPERVISED),
        *((PRIMARY, f"{kind}_tuned_20") for kind in SUPERVISED),
    ]
    if exploratory:
        expected_policies.extend((IMPORTED, f"{kind}_tuned_20") for kind in SUPERVISED)
    keys = [*KEYS, "observation_id"]
    existing = pd.read_csv(prior / "predictions.csv", dtype={"observation_id": "string"},
                           float_precision="round_trip")
    for scenario, policy in expected_policies:
        old = existing.loc[existing.scenario.eq(scenario) & existing.policy.eq(policy)].set_index(keys)
        new = scores.loc[scores.scenario.eq(scenario) & scores.policy.eq(policy)].set_index(keys)
        if not new.index.is_unique or not old.index.is_unique or set(old.index) != set(new.index):
            raise ValueError(f"Saved test coverage differs for {scenario}/{policy}")
        new = new.reindex(old.index)
        for column in ("true_label", "predicted_label"):
            np.testing.assert_array_equal(new[column].to_numpy(), old[column].to_numpy())
        reported = old.stage1_score.notna()
        if reported.any():
            column = "anomaly_score" if policy == REFERENCE else "failure_probability"
            np.testing.assert_allclose(new.loc[reported, column], old.loc[reported, "stage1_score"],
                                       rtol=0, atol=1e-12)


def compare_rank(failed, valid):
    if not len(valid):
        return np.full(len(failed), np.nan), np.full(len(failed), np.nan)
    less = (failed[:, None] > valid).sum(axis=1)
    tied = (failed[:, None] == valid).sum(axis=1)
    return (less + 0.5 * tied) / len(valid), len(valid) - less


def failure_ranks(scores):
    """Use the score's own population and distinguish missing held-out valid comparators."""
    rows = []
    use = scores.loc[scores.failure_probability.notna()]
    for _, by_policy in use.groupby(KEYS, sort=False):
        fit_valid = by_policy.loc[
            by_policy.partition.eq("fit") & by_policy.true_label.ne("not-usable")
            & by_policy.label_source.eq("human"), "failure_probability",
        ].to_numpy()
        for _, group in by_policy.groupby("partition", sort=False):
            bad = group.true_label.eq("not-usable")
            failed = group.loc[bad].copy()
            rank = group.failure_probability.rank(method="min", ascending=False)
            v = group.loc[~bad, "failure_probability"].to_numpy()
            s = failed.failure_probability.to_numpy()
            local, at_or_above = compare_rank(s, v)
            vs_fit, fit_at_or_above = compare_rank(s, fit_valid)
            rows.append(failed.assign(
                rank_within_partition=rank.loc[bad], partition_count=len(group), valid_count=len(v),
                fraction_valid_outranked=local, valid_at_or_above=at_or_above,
                fit_valid_count=len(fit_valid), fraction_fit_valid_outranked=vs_fit,
                fit_valid_at_or_above=fit_at_or_above,
            ))
    return pd.concat(rows, ignore_index=True)


def summarize(test):
    rows, sites, confusions = [], [], {}
    for (scenario, policy), group in test.groupby(KEYS[:2], sort=False):
        tag = dict(scenario=scenario, policy=policy)
        result = metrics(group.true_label.map(LABEL_TO_INT).to_numpy(),
                         group.predicted_label.map(LABEL_TO_INT).to_numpy())
        confusions.setdefault(scenario, {})[policy] = result.pop("confusion_matrix")
        result.pop("support")
        rows.append(tag | result)
        for site, sub in group.groupby("heldout_site", sort=False):
            y = sub.true_label.map(LABEL_TO_INT).to_numpy()
            pred = sub.predicted_label.map(LABEL_TO_INT).to_numpy()
            result = metrics(y, pred)
            support = result.pop("support")
            result["not_usable_recall"] = result["not_usable_recall"] if support[2] else None
            sites.append(tag | {"heldout_site": site, "failures": support[2], "valid": sum(support[:2])}
                         | result)
    return pd.DataFrame(rows), pd.DataFrame(sites), confusions


def source_features(known, imported, features):
    pools = [
        ("confirmed", site, label, group)
        for (site, label), group in known.groupby(["physical_site", "label"], sort=True)
    ]
    pools.extend(("human-folder", "unknown", label, group) for label, group in imported.groupby("label"))
    return pd.DataFrame([
        {"source": source, "physical_site": site, "label": label, "feature": name, "n": len(group),
         "observed": int(group[name].count()), "missing": int(group[name].isna().sum()),
         "median": group[name].median(), "min": group[name].min(), "max": group[name].max()}
        for source, site, label, group in pools for name in features
    ])


def plot_diagnostics(out, scores, ranks, effects, summary):
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.ticker import MaxNLocator

    failure_sites = sorted(scores.loc[scores.partition.eq("test") & scores.true_label.eq("not-usable"),
                                       "heldout_site"].unique())
    stage_names = ("Train fit", "Inner OOF", "Held-out site")
    colors = {"valid": "#287873", "failure": "#bb532e"}
    fig, axes = plt.subplots(len(failure_sites), 2, figsize=(10.5, 2.8 * len(failure_sites)),
                             squeeze=False, layout="constrained")
    for row_axes, site in zip(axes, failure_sites, strict=True):
        for ax, kind in zip(row_axes, SUPERVISED, strict=True):
            part = scores.loc[(scores.heldout_site == site) & (scores.scenario == PRIMARY)
                              & (scores.policy == f"{kind}_tuned_20")]
            cutoff = part.threshold.iloc[0]
            if pd.notna(cutoff):
                ax.axvline(cutoff, color="#555555", linestyle="--", linewidth=1, label="Saved cutoff")
            for i, partition in enumerate(STAGES):
                selected = part.loc[part.partition.eq(partition)]
                bad = selected.true_label.eq("not-usable")
                for name, mask, offset in (("valid", ~bad, 0.13), ("failure", bad, -0.13)):
                    if mask.any():
                        lo, mid, hi = selected.loc[mask, "failure_probability"].quantile([0, .5, 1])
                        ax.hlines(i + offset, lo, hi, color=colors[name], linewidth=2)
                        ax.plot(mid, i + offset, "o", color=colors[name], label=name if i == 0 else "")
                        ax.text(1.01, i + offset, str(mask.sum()), fontsize=8, va="center",
                                color=colors[name])
            ax.set(title=f"{site.split()[0]} · {kind}", xlim=(-0.02, 1.07), ylim=(2.5, -0.5))
            ax.set_yticks(range(3), stage_names)
            ax.set_xlabel("Failure probability (model score)")
            ax.grid(axis="x", alpha=0.18)
    axes[0, 0].legend(loc="upper center", bbox_to_anchor=(0.5, 1.0), ncols=3,
                      frameon=False, fontsize=8)
    fig.savefig(out / "supervised_score_shift.png", dpi=160)
    plt.close(fig)

    rows = ranks.loc[ranks.policy.str.endswith("_tuned_20") | ranks.policy.eq("logistic_bounded_tail_20")]
    fig, axes = plt.subplots(1, len(failure_sites), figsize=(5.2 * len(failure_sites), 3.5),
                             squeeze=False, layout="constrained")
    policies = [(PRIMARY, "logistic_tuned_20", "Tuned logistic"),
                (PRIMARY, "xgboost_tuned_20", "Tuned XGBoost"),
                (PRIMARY, "logistic_bounded_tail_20", "Bounded logistic"),
                (IMPORTED, "logistic_tuned_20", "Exploratory logistic + imports"),
                (IMPORTED, "xgboost_tuned_20", "Exploratory XGBoost + imports")]
    for ax, site in zip(axes.flat, failure_sites, strict=True):
        group = rows.loc[rows.heldout_site.eq(site)]
        for scenario, policy, label in policies:
            data = group.loc[(group.scenario == scenario) & (group.policy == policy)]
            if data.empty:
                continue
            inner = data.loc[data.partition.eq("inner_oof"), "fraction_valid_outranked"].median()
            outer = data.loc[data.partition.eq("test"), "fraction_fit_valid_outranked"].median()
            style = {"markerfacecolor": "none", "linestyle": "--"} if scenario == IMPORTED else {}
            ax.plot((0, 1), (inner, outer), marker="o", label=label, **style)
        ax.set(title=site.split()[0], ylim=(-.05, 1.05), ylabel="Median fraction of valid scores outranked")
        ax.set_xticks((0, 1), ("Inner vs. OOF valid", "Test vs. in-fit valid"))
        ax.grid(axis="y", alpha=0.2)
    axes[0, 0].legend(loc="lower left", frameon=False, fontsize=8)
    fig.savefig(out / "failure_score_ranks.png", dpi=160)
    plt.close(fig)

    # Use the empirical logit decomposition only to explain the locked models.
    fig, axes = plt.subplots(len(failure_sites), 2, figsize=(11, 2.6 * len(failure_sites)),
                             squeeze=False, layout="constrained")
    for row_axes, site in zip(axes, failure_sites, strict=True):
        for ax, kind in zip(row_axes, SUPERVISED, strict=True):
            group = effects.loc[(effects.heldout_site == site) & (effects.scenario == PRIMARY)
                                & (effects.policy == f"{kind}_tuned_20")]
            top = group.loc[group.mean_logit_shift.abs().nlargest(5).index].sort_values("mean_logit_shift")
            names = top.feature.str.removeprefix("feature__").str.replace("_", " ", regex=False)
            ax.barh(names, top.mean_logit_shift, color=np.where(top.mean_logit_shift > 0, "#287873", "#bb532e"))
            if top.mean_logit_shift.abs().max() > 10:
                ax.set_xscale("symlog", linthresh=0.25)
                lo, hi = ax.get_xlim()
                ticks = [value for value in (-1000, -100, -10, 0, 10, 100, 1000) if lo <= value <= hi]
                ax.set_xticks(ticks, [f"{value:,}" for value in ticks])
            else:
                ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
            ax.axvline(0, color="#333333", linewidth=0.7)
            ax.set(title=f"{site.split()[0]} · {kind}", xlabel="Mean contribution to failure logit")
            ax.tick_params(axis="y", labelsize=8)
    fig.savefig(out / "failure_feature_effects.png", dpi=160)
    plt.close(fig)

    primary = summary.loc[summary.scenario.eq(PRIMARY)].set_index("policy")
    chosen = [REFERENCE, "logistic_tuned_20", "xgboost_tuned_20",
              "logistic_valid_tail_20", "xgboost_valid_tail_20", "logistic_bounded_tail_20"]
    print(primary.loc[chosen, ["true_rejections", "false_rejections", "macro_f1"]].to_string())


def run(csv: Path, prior: Path, out: Path, include_exploratory: bool):
    if out.exists() or out.resolve().is_relative_to(prior.resolve()):
        raise ValueError("Choose a new output directory outside the prior study")
    manifest = json.loads((prior / "study_manifest.json").read_text())
    frame, available, digest = read_augmented(csv)
    if manifest["audit"]["csv_sha256"] != digest or manifest["seed"] != SEED:
        raise ValueError("The input checksum or seed differs from the saved study")
    if include_exploratory and not manifest["exploratory_training"]:
        raise ValueError("The prior study must include imported-training policies for replay")
    parts = partitions(frame)
    known = parts["known"]
    known = known.assign(physical_site=site_groups(known))
    parts["imported"] = parts["imported"].assign(physical_site="unknown")
    available = set(available)
    features = {key: sorted(cols & available) for key, cols in feature_options(feature_sets()).items()}
    fold_file = prior / "splits.json"
    selections_file = prior / "selections.json"
    folds = {row["heldout_site"]: row for row in json.loads(fold_file.read_text())}
    if set(folds) != set(known.physical_site):
        raise ValueError("Saved physical sites differ from the replay")
    locked = {(row["scenario"], row["heldout_site"], row["policy"]): row
              for row in json.loads(selections_file.read_text())}
    rows, settings, effects = [], [], []
    for site, fold in sorted(folds.items()):
        heldout = known.physical_site.eq(site)
        traces, choices, shifts = replay_site(parts, features, locked, fold, known.loc[~heldout],
                                              known.loc[heldout], include_exploratory)
        rows.extend(traces)
        settings.extend(choices)
        effects.extend(shifts)
    scores = pd.concat(rows, ignore_index=True)
    test = scores.loc[scores.partition.eq("test")]
    check_predictions(test, prior, include_exploratory)
    ranks = failure_ranks(scores)
    effects = pd.DataFrame(effects)
    summary, sites, confusions = summarize(test)
    summary_keys = [*KEYS, "partition", "label_source", "true_label"]
    distribution = scores.groupby(summary_keys, sort=False)[["failure_probability", "failure_logit", "anomaly_score"]]
    percentiles = distribution.agg(["count", "min", "median", "max"])
    percentiles.columns = ["_".join(pair) for pair in percentiles.columns]

    out.mkdir(parents=True)
    for name, table in (
        ("scores", scores), ("failure_ranks", ranks), ("logit_feature_effects", effects),
        ("model_metrics", summary), ("per_site_metrics", sites),
        ("score_distributions", percentiles.reset_index()),
        ("source_feature_distributions", source_features(known, parts["imported"], sorted(available))),
    ):
        table.to_csv(out / f"{name}.csv", index=False)
    info = {
        "csv_sha256": digest, "seed": SEED, "valid_only_inner_budget_percent": BUDGET,
        "class_order": CLASSES, "includes_exploratory_imported_training": include_exploratory,
        "packages": {name: version(name) for name in ("numpy", "scikit-learn", "xgboost", "pandas")},
        "diagnostic_source_sha256": sha256_file(Path(__file__)),
        "prior_artifact_sha256": {name: sha256_file(prior / name) for name in
                                  ("study_manifest.json", "splits.json", "selections.json", "predictions.csv")},
        "historical_predictions_reproduced": True,
    }
    for name, data in (("manifest", info), ("confusion_matrices", confusions), ("settings", settings)):
        (out / f"{name}.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    plot_diagnostics(out, scores, ranks, effects, summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--prior-study", type=Path, required=True,
                        help="Saved augmented optimization output with the locked settings")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--include-exploratory", action="store_true",
                        help="Replay the separately reported imported-training experiment")
    args = parser.parse_args()
    try:
        run(args.csv, args.prior_study, args.out, args.include_exploratory)
    except (OSError, ValueError, KeyError, AssertionError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
