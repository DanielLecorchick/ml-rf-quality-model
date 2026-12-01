"""Train-only selection for the augmented three-class observation optimization study."""

from __future__ import annotations

import json
import os
import platform
from dataclasses import asdict, dataclass
from importlib.metadata import version
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from benchmark_dashboard_ablation import feature_families
from benchmark_dashboard_augmented import (
    EXPERIMENTAL,
    PRIMARY,
    augmentation_pool,
    build_audit,
    partitions,
    predict_refined,
    read_augmented,
    validate_no_primary_test_leakage,
)
from benchmark_dashboard_v2 import (
    CLASSES,
    LABEL_TO_INT,
    _logistic,
    evaluate,
    predict_policy,
    site_groups,
    train_columns,
)
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_curve
from sklearn.model_selection import LeaveOneGroupOut, StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

from rf_quality.provenance import sha256_file

SEED = 42
BUDGETS = (10, 20)
VALID_GATE_BUDGETS = (5, 10, 20, 30)
SUPERVISED = ("logistic", "xgboost")
ANOMALY = "isolation_forest"
IMPORTED = EXPERIMENTAL[0]
REFERENCE = (
    "majority", "multiclass_logistic", "multiclass_xgboost", "two_stage_logistic", "two_stage_xgboost",
    "two_stage_isolation_forest", "two_stage_iforest_q90", "two_stage_iforest_q95",
    "two_stage_iforest_robust_q90", "two_stage_logistic_oof", "two_stage_xgboost_oof",
)
ABLATIONS = ("without_amplitude_power", "without_frequency_bandwidth",
             "without_amplitude_frequency", "continuity_acquisition")


@dataclass(frozen=True)
class Config:
    features: str = "full"
    weight_power: float = 1.0
    overrides: dict | None = None

    def key(self):
        return json.dumps(asdict(self), sort_keys=True)


def feature_options(shared_sets):
    families = feature_families()
    full = shared_sets["full"]
    amp = set(families["amplitude_power"])
    freq = set(families["frequency_bandwidth"])
    continuity = set(families["continuity_acquisition"])
    return {
        **shared_sets,
        "without_amplitude_power": full - amp,
        "without_amplitude_frequency": full - amp - freq,
        "continuity_acquisition": continuity,
    }


def grids():
    # One-factor changes from the reference plus a few compact RF feature sets.
    common = [Config(), Config(weight_power=0), Config(weight_power=0.5)]
    compact = [Config(features) for features in (
        "spectral_noise", "spectral_noise_plus_amplitude_power", "without_frequency_bandwidth",
        "continuity_acquisition",
    )]
    return {
        "logistic": (
            *common, Config(overrides={"C": 0.01}), Config(overrides={"C": 1.0}),
            Config(overrides={"C": 1.0, "penalty": "l1", "solver": "liblinear"}),
            *compact,
        ),
        "xgboost": (
            *common, Config(overrides={"max_depth": 1}), Config(overrides={"max_depth": 3}),
            Config(overrides={"reg_lambda": 15, "min_child_weight": 2}),
            *compact,
        ),
        ANOMALY: (
            Config(), Config(overrides={"max_features": 0.6, "max_samples": 0.65}),
            *compact, Config("without_amplitude_power"), Config("without_amplitude_frequency"),
        ),
    }


def labels(frame):
    return frame.label.map(LABEL_TO_INT).to_numpy(int)


def inner_splits(train, groups, *, anomaly=False):
    """Use site folds when a classifier can fit both labels across those folds."""
    y = labels(train) == 2
    if len(set(groups[y])) >= 2 or anomaly:
        return "physical_site_loso", list(LeaveOneGroupOut().split(train, y, groups))
    counts = np.bincount(y, minlength=2)
    fingerprints = train.feature_sha256
    for size in range(min(3, int(counts.min())), 1, -1):
        if fingerprints.is_unique:
            cv = StratifiedKFold(size, shuffle=True, random_state=SEED)
            splits = list(cv.split(train, y))
        else:
            cv = StratifiedGroupKFold(size, shuffle=True, random_state=SEED)
            splits = list(cv.split(train, y, fingerprints))
        if all(np.unique(y[fit]).size == 2 for fit, _ in splits):
            return "within_failure_site_stratified", splits
    raise ValueError("Too few distinct training failures for out-of-fold supervised selection")


def append_imports(parts, train, outer_test, inner_test=None):
    heldout = outer_test if inner_test is None else pd.concat([outer_test, inner_test])
    pool = augmentation_pool(parts, IMPORTED, heldout)
    expanded = pd.concat([train, pool], ignore_index=True)
    validate_no_primary_test_leakage(expanded, heldout)
    return expanded


@dataclass
class Fit:
    model: object
    columns: list[str]
    center: float | None = None
    spread: float | None = None

    def score(self, frame):
        x = frame[self.columns].to_numpy(float)
        if self.center is None:
            return self.model.predict_proba(x)[:, 1]
        return (-self.model.decision_function(x) - self.center) / self.spread


def fit_config(kind, cfg, frame, columns, *, reference_screen=False):
    y = labels(frame) == 2
    screen = frame if kind != ANOMALY or reference_screen else frame.loc[~y]
    cols = [c for c in columns if screen[c].nunique(dropna=True) > 1]
    if not cols:
        return None
    x = frame[cols].to_numpy(float)
    overrides = cfg.overrides or {}
    if kind == ANOMALY:
        params = dict(n_estimators=160, contamination="auto", random_state=SEED, n_jobs=1)
        model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                              IsolationForest(**(params | overrides)))
        if (~y).sum() < 3:
            raise ValueError("Too few valid rows for Isolation Forest")
        model.fit(x[~y])
        quartiles = np.quantile(-model.decision_function(x[~y]), [0.25, 0.5, 0.75])
        return Fit(model, cols, float(quartiles[1]), float(max(quartiles[2] - quartiles[0], 0.02)))

    weights = compute_sample_weight("balanced", y) ** cfg.weight_power
    weights /= weights.mean()
    if kind == "logistic":
        params = dict(C=0.1, max_iter=500, random_state=SEED)
        model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                              LogisticRegression(**(params | overrides)))
        model.fit(x, y, logisticregression__sample_weight=weights)
    else:
        params = dict(n_estimators=120, max_depth=2, learning_rate=0.05, subsample=0.85,
                      colsample_bytree=0.9, n_jobs=1, reg_lambda=5, random_state=SEED,
                      objective="binary:logistic", eval_metric="logloss")
        model = XGBClassifier(**(params | overrides)).fit(x, y, sample_weight=weights)
    return Fit(model, cols)


def oof_scores(kind, cfg, train, inner, columns):
    scores = np.full(len(train), np.nan)
    for fit_rows, val in inner:
        fit = fit_config(kind, cfg, fit_rows, columns)
        if fit is None:
            return None
        scores[val] = fit.score(train.iloc[val])
    if not np.isfinite(scores).all():
        raise AssertionError("Incomplete or nonfinite inner predictions")
    return scores


def failure_f2(tp, fp, fn):
    denominator = 5 * tp + 4 * fn + fp
    return 5 * tp / denominator if denominator else 0.0


def rejection_counts(y, rejection):
    return int((y & rejection).sum()), int((~y & rejection).sum())


def valid_cutoff(valid_scores, budget):
    """Largest attainable rejection count at or below the budget, keeping ties intact."""
    allowed = len(valid_scores) * budget // 100
    boundary = np.sort(valid_scores)[::-1][allowed]
    return float(np.nextafter(boundary, np.inf))


@dataclass(frozen=True)
class Cutoff:
    threshold: float
    true_rejections: int
    false_rejections: int
    f2: float

    @property
    def rank(self):
        return self.f2, -self.false_rejections

    def record(self):
        return {
            **asdict(self),
            "threshold": self.threshold if np.isfinite(self.threshold) else None,
        }


def cutoff_result(y, rejection, threshold):
    tp, fp = rejection_counts(y, rejection)
    return Cutoff(float(threshold), tp, fp, failure_f2(tp, fp, int(y.sum()) - tp))


def f2_cutoff(y, scores, budget):
    false_rate, true_rate, thresholds = roc_curve(y, scores, drop_intermediate=False)
    valid, bad = int((~y).sum()), int(y.sum())
    fps, tps = np.rint(false_rate * valid).astype(int), np.rint(true_rate * bad).astype(int)
    allowed = np.flatnonzero(fps <= valid * budget // 100)
    index = max(allowed, key=lambda i: (failure_f2(tps[i], fps[i], bad - tps[i]), -fps[i]))
    return Cutoff(float(thresholds[index]), int(tps[index]), int(fps[index]),
                  failure_f2(tps[index], fps[index], bad - tps[index]))


@dataclass
class Trial:
    config: Config
    scores: np.ndarray
    ap: float
    cutoffs: dict[int, Cutoff]


def select_grid(kind, configs, train, inner, features):
    y = labels(train) == 2
    trials = []
    for cfg in configs:
        oof = oof_scores(kind, cfg, train, inner, features[cfg.features])
        if oof is not None:
            trials.append(Trial(cfg, oof, float(average_precision_score(y, oof)),
                                {budget: f2_cutoff(y, oof, budget) for budget in BUDGETS}))
    if not trials:
        raise ValueError(f"No fittable {kind} selection candidates")
    return trials


def select_gate(y, supervised, anomaly, budget):
    """Select a two-detector rule on matched inner validation predictions."""
    options = []
    for sup_budget in VALID_GATE_BUDGETS:
        sup_cut = valid_cutoff(supervised[~y], sup_budget)
        for if_budget in VALID_GATE_BUDGETS:
            if_cut = valid_cutoff(anomaly[~y], if_budget)
            for rule in ("and", "or"):
                op = np.logical_and if rule == "and" else np.logical_or
                tp, fp = rejection_counts(y, op(supervised >= sup_cut, anomaly >= if_cut))
                if fp <= (~y).sum() * budget // 100 and tp:
                    rank = (failure_f2(tp, fp, int(y.sum()) - tp), -fp)
                    options.append((rank, rule, sup_cut, if_cut, tp, fp))
    if not options:
        return {"rule": "disabled", "inner_tp": 0, "inner_fp": 0, "inner_f2": 0.0}
    rank, rule, sup_cut, if_cut, tp, fp = max(options, key=lambda item: item[0])
    return {"rule": rule, "threshold": sup_cut, "anomaly_threshold": if_cut,
            "inner_tp": tp, "inner_fp": fp, "inner_f2": rank[0]}


def predict_gate(sup, anomaly, gate):
    if gate["rule"] == "disabled":
        return np.zeros(len(sup), dtype=bool)
    op = np.logical_and if gate["rule"] == "and" else np.logical_or
    return op(sup >= gate["threshold"], anomaly >= gate["anomaly_threshold"])


def evaluate_fold(parts, features, train, test, groups, include_exploratory):
    """Lock thresholds, features and fit parameters without outer test labels."""
    cols = sorted(features["full"])
    cols = train_columns(train[cols], np.arange(len(train)))
    y = labels(train)
    bad = y == 2
    train_valid = train.loc[~bad]
    validate_no_primary_test_leakage(train, test)

    sup_method, sup_splits = inner_splits(train, groups)
    if_method, if_splits = inner_splits(train, groups, anomaly=True)
    split_info = {}
    for method, splits in ((sup_method, sup_splits), (if_method, if_splits)):
        split_info[method] = [
            {"fit_known_observation_ids": train.observation_id.iloc[tr].tolist(),
             "validation_observation_ids": train.observation_id.iloc[va].tolist()}
            for tr, va in splits
        ]
    inner_if = [(train.iloc[tr], va) for tr, va in if_splits]
    inner_sup = [(train.iloc[tr], va) for tr, va in sup_splits]
    params = grids()
    trial_rows, choices, fitted = [], [], {}
    scenarios = (PRIMARY, IMPORTED) if include_exploratory else (PRIMARY,)
    expanded_train = {PRIMARY: train}
    if include_exploratory:
        expanded_train[IMPORTED] = append_imports(parts, train, test)
        split_info[IMPORTED] = {
            "outer_fit_imported_count": len(expanded_train[IMPORTED]) - len(train),
            "inner_fit_imported_counts": [],
        }
        inner_imported = []
        for fit_rows, val in inner_sup:
            expanded = append_imports(parts, fit_rows, test, train.iloc[val])
            inner_imported.append((expanded, val))
            split_info[IMPORTED]["inner_fit_imported_counts"].append(len(expanded) - len(fit_rows))

    def get_fit(scenario, kind, cfg):
        key = scenario, kind, cfg.key()
        if key not in fitted:
            fitted[key] = fit_config(kind, cfg, expanded_train[scenario], features[cfg.features])
        fit = fitted[key]
        if fit is None:
            raise AssertionError("Selected setting has no varying columns in outer training")
        return fit

    def add_choice(scenario, policy, kind, trial, method, budget, cutoff):
        fit = get_fit(scenario, kind, trial.config)
        tag = {"scenario": scenario, "policy": policy, "model": kind, "inner_method": method,
               "budget_percent": budget, "config": trial.config.key(), "columns": fit.columns}
        choices.append((tag | cutoff.record(), fit, None))
        return fit

    anomaly_trials = select_grid(ANOMALY, params[ANOMALY], train, inner_if, features)
    base_if = next(trial for trial in anomaly_trials if trial.config == Config())
    for budget in BUDGETS:
        threshold = valid_cutoff(base_if.scores[~bad], budget)
        add_choice(PRIMARY, f"iforest_valid_calibration_{budget}", ANOMALY, base_if, if_method,
                   budget, cutoff_result(bad, base_if.scores >= threshold, threshold))

    matched_if = base_if.scores
    if sup_method != if_method:
        matched_if = oof_scores(ANOMALY, Config(), train, inner_sup, features["full"])
    base_if_fit = get_fit(PRIMARY, ANOMALY, Config())

    def add_grid_choices(scenario, kind, trials, method):
        winners = {}
        for budget in BUDGETS:
            winner = max(trials, key=lambda trial: (*trial.cutoffs[budget].rank, trial.ap))
            winners[budget] = winner
            name = "iforest" if kind == ANOMALY else kind
            add_choice(scenario, f"{name}_tuned_{budget}", kind, winner, method, budget,
                       winner.cutoffs[budget])
            for trial in trials:
                trial_rows.append({
                    "scenario": scenario, "model": kind, "inner_method": method,
                    "budget_percent": budget, "config": trial.config.key(),
                    "inner_failure_ap": trial.ap, "selected": trial is winner,
                    **trial.cutoffs[budget].record(),
                })
        return winners

    add_grid_choices(PRIMARY, ANOMALY, anomaly_trials, if_method)
    for scenario in scenarios:
        inner = inner_sup if scenario == PRIMARY else inner_imported
        for kind in SUPERVISED:
            trials = select_grid(kind, params[kind], train, inner, features)
            winners = add_grid_choices(scenario, kind, trials, sup_method)
            if scenario == PRIMARY:
                base = next(trial for trial in trials if trial.config == Config())
                add_choice(scenario, f"{kind}_threshold_only_20", kind, base, sup_method, 20,
                           base.cutoffs[20])
                winner = winners[20]
                gate = select_gate(bad, winner.scores, matched_if, 20)
                fit = get_fit(scenario, kind, winner.config)
                choices.append(({
                    "scenario": scenario, "policy": f"{kind}_iforest_gate_20",
                    "model": kind, "config": winner.config.key(), "inner_method": sup_method,
                    "budget_percent": 20, "columns": fit.columns,
                    "anomaly_columns": base_if_fit.columns,
                    **gate,
                }, fit, base_if_fit))

    # Choices are now locked. Score the held-out site and combine with the shared second stage.
    partial = (_logistic(train_valid[cols].to_numpy(float), y[~bad], SEED)
               .predict_proba(test[cols].to_numpy(float))[:, 1] >= 0.5).astype(int)
    scores, selections, predictions = {}, [], {}
    for tag, fit, anomaly in choices:
        key = tag["scenario"], tag["policy"]
        score = fit.score(test)
        if anomaly is None:
            threshold = tag["threshold"] if tag["threshold"] is not None else np.inf
            reject = score >= threshold
            scores[key] = {"stage1_score": score}
        else:
            anomaly_score = anomaly.score(test)
            reject = predict_gate(score, anomaly_score, tag)
            scores[key] = {"stage1_score": score, "anomaly_score": anomaly_score}
        predictions[key] = np.where(reject, 2, partial)
        selections.append(tag)

    xtr, xte = train[cols].to_numpy(float), test[cols].to_numpy(float)
    for policy in REFERENCE:
        if policy in ("two_stage_iforest_q90", "two_stage_iforest_q95",
                      "two_stage_iforest_robust_q90", "two_stage_logistic_oof",
                      "two_stage_xgboost_oof"):
            predicted, _ = predict_refined(policy, xtr, y, xte, SEED)
        else:
            predicted = predict_policy(policy, xtr, y, xte, SEED)
        predictions[PRIMARY, policy] = predicted
    for feature_name in ("full", *ABLATIONS):
        fit = fit_config(ANOMALY, Config(feature_name), train, features[feature_name],
                         reference_screen=True)
        if fit is not None:
            raw = -fit.model.decision_function(test[fit.columns].to_numpy(float))
            if feature_name == "full":
                key = (PRIMARY, "two_stage_isolation_forest")
                np.testing.assert_array_equal(predictions[key], np.where(raw >= 0, 2, partial))
            else:
                key = (PRIMARY, f"iforest_ablation_{feature_name}")
                predictions[key] = np.where(raw >= 0, 2, partial)
            scores[key] = {"stage1_score": raw}
    return predictions, scores, selections, trial_rows, split_info


def metrics(y, predicted):
    result = evaluate(y, predicted)
    cm = np.array(result["confusion_matrix"])
    tp = int(cm[2, 2])
    fp = int(cm[:2, 2].sum())
    fn = int(cm[2, :2].sum())
    return {
        **result,
        "failure_f2": failure_f2(tp, fp, fn),
        "true_rejections": tp,
        "false_rejections": fp,
        "missed_failures": fn,
        "false_rejections_usable": int(cm[0, 2]),
        "false_rejections_partially_usable": int(cm[1, 2]),
    }


def compare_features(site, features, train, test):
    """Summarize held-out feature ranges against the corresponding valid fit population."""
    train_valid = train.loc[train.label.ne("not-usable")]
    test_valid = test.loc[test.label.ne("not-usable")]
    rows = []
    for subset, reference, heldout in (
        ("all_valid", train_valid, test_valid),
        ("partially_usable", train_valid.loc[train_valid.label.eq("partially-usable")],
         test_valid.loc[test_valid.label.eq("partially-usable")]),
    ):
        if heldout.empty:
            continue
        for feature in features:
            x, z = reference[feature].dropna(), heldout[feature].dropna()
            rows.append({
                "heldout_site": site, "subset": subset, "feature": feature,
                "train_observed": len(x), "heldout_observed": len(z),
                "train_missing": len(reference) - len(x), "heldout_missing": len(heldout) - len(z),
                "train_min": x.min(), "train_median": x.median(), "train_max": x.max(),
                "heldout_min": z.min(), "heldout_median": z.median(), "heldout_max": z.max(),
                "heldout_below_train_min": int(z.lt(x.min()).sum()),
                "heldout_above_train_max": int(z.gt(x.max()).sum()),
            })
    return rows


def evaluate_augmented(parts, features, include_exploratory=False):
    known = parts["known"]
    if known.training_only.eq(True).any():
        raise ValueError("Confirmed held-out records cannot be training-only")
    groups = site_groups(known)
    selections, trials, splits, diagnostics, predictions = [], [], [], [], []
    for site in sorted(set(groups)):
        mask = groups == site
        test, train = known.loc[mask], known.loc[~mask]
        print(f"Holding out {site}", flush=True)
        decisions, scores, choices, validation, inner = evaluate_fold(
            parts, features, train, test, groups[~mask], include_exploratory,
        )
        splits.append({
            "heldout_site": site,
            "test_observation_ids": test.observation_id.tolist(),
            "fit_known_observation_ids": train.observation_id.tolist(),
            "train_confirmed_failure_sites": sorted(set(groups[~mask][labels(train) == 2])),
            "train_confirmed_failures": int(train.label.eq("not-usable").sum()),
            "inner": inner,
        })
        for (scenario, policy), predicted in decisions.items():
            predictions.append(pd.DataFrame({
                "scenario": scenario, "policy": policy, "heldout_site": site,
                "observation_id": test.observation_id, "true_label": test.label,
                "predicted_label": np.asarray(CLASSES)[predicted],
                **scores.get((scenario, policy), {}),
            }))
        selections.extend(row | {"heldout_site": site} for row in choices)
        trials.extend(row | {"heldout_site": site} for row in validation)
        diagnostics.extend(compare_features(site, features["full"], train, test))

    predictions = pd.concat(predictions, ignore_index=True)
    cases = ["scenario", "policy"]
    summary, per_site, confusions, unavailable = [], [], {}, []
    for key, rows in predictions.groupby(cases, sort=False):
        if len(rows) != len(known) or rows.observation_id.duplicated().any():
            if key[1].startswith("iforest_ablation_"):
                unavailable.append(key[1])
                continue
            raise AssertionError(f"Incomplete confirmed test coverage for {key}")
        tags = dict(zip(cases, key, strict=True))
        result = metrics(rows.true_label.map(LABEL_TO_INT).to_numpy(int),
                         rows.predicted_label.map(LABEL_TO_INT).to_numpy(int))
        confusions.setdefault(key[0], {})[key[1]] = result.pop("confusion_matrix")
        result.pop("support")
        summary.append(tags | result)
        for site, sub in rows.groupby("heldout_site", sort=True):
            y = sub.true_label.map(LABEL_TO_INT).to_numpy(int)
            result = metrics(y, sub.predicted_label.map(LABEL_TO_INT).to_numpy(int))
            support = result.pop("support")
            result["confusion_matrix"] = json.dumps(result["confusion_matrix"])
            if not support[2]:
                result["not_usable_recall"] = None
            per_site.append(tags | {
                "heldout_site": site,
                **{f"actual_{label}": count for label, count in zip(CLASSES, support, strict=True)},
            } | result)
    predictions = predictions.loc[~predictions.policy.isin(unavailable)]
    tables = {
        "model_metrics": pd.DataFrame(summary),
        "per_site_metrics": pd.DataFrame(per_site),
        "predictions": predictions,
        "feature_diagnostics_by_site": pd.DataFrame(diagnostics),
        "validation_trials": pd.DataFrame(trials),
    }
    return tables, {"splits": splits, "confusion_matrices": confusions,
                    "selections": selections}, unavailable


def aggregate_figures(out, summary, sites, confusions):
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.ticker import MaxNLocator

    figures = {
        "two_stage_isolation_forest": ("Reference Isolation Forest", "#3b4964", "s"),
        "iforest_valid_calibration_10": ("IF valid-only 10%", "#32958d", "o"),
        "iforest_valid_calibration_20": ("IF valid-only 20%", "#32958d", "s"),
        "iforest_tuned_10": ("IF tuned 10%", "#146d65", "^"),
        "iforest_tuned_20": ("IF tuned 20%", "#146d65", "D"),
        "logistic_tuned_20": ("Logistic tuned 20%", "#b06d22", "o"),
        "xgboost_tuned_20": ("XGBoost tuned 20%", "#b6553b", "o"),
        "logistic_iforest_gate_20": ("Logistic + IF 20%", "#75549e", "v"),
        "xgboost_iforest_gate_20": ("XGBoost + IF 20%", "#75549e", "P"),
        "iforest_ablation_without_amplitude_power": ("IF without amplitude/power", "#798b36", "o"),
        "iforest_ablation_without_frequency_bandwidth": ("IF without frequency/bandwidth",
                                                        "#798b36", "s"),
        "iforest_ablation_without_amplitude_frequency": ("IF without both families", "#798b36", "D"),
        "iforest_ablation_continuity_acquisition": ("IF continuity only", "#798b36", "v"),
    }
    primary = summary.loc[summary.scenario.eq(PRIMARY)].set_index("policy")
    reference_cm = np.array(confusions[PRIMARY]["two_stage_isolation_forest"])
    valid, failed = int(reference_cm[:2].sum()), int(reference_cm[2].sum())

    fig, ax = plt.subplots(figsize=(9.4, 4.4), layout="constrained")
    for policy, (name, color, marker) in figures.items():
        if policy not in primary.index:
            continue
        row = primary.loc[policy]
        ax.scatter(row.false_rejections, row.true_rejections, c=color, marker=marker, s=62,
                   label=name, alpha=0.85)
    ax.set(xlabel=f"Valid observations rejected (out of {valid})",
           ylabel=f"Failures detected (out of {failed})", ylim=(-0.5, failed + 0.6),
           title="Confirmed 10 MHz performance on held-out sites")
    ax.set_yticks(range(0, failed + 1, max(1, failed // 6)))
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.grid(alpha=0.22)
    ax.legend(loc="center left", bbox_to_anchor=(1, 0.5), fontsize=8, frameon=False)
    fig.savefig(out / "failure_tradeoff.png", dpi=150)
    plt.close(fig)

    policies = ("two_stage_isolation_forest", "iforest_valid_calibration_20", "iforest_tuned_20",
                "logistic_tuned_20", "xgboost_tuned_20", "logistic_iforest_gate_20")
    fig, axes = plt.subplots(2, 3, figsize=(10.2, 6), layout="constrained")
    class_names = ("Usable", "Partial", "Not usable")
    limit = int(np.max([confusions[PRIMARY][policy] for policy in policies]))
    for ax, policy in zip(axes.flat, policies, strict=True):
        cm = np.array(confusions[PRIMARY][policy])
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=limit)
        for (i, j), value in np.ndenumerate(cm):
            ax.text(j, i, str(value), ha="center", va="center",
                    color="white" if value > limit * 0.56 else "#212d42")
        ax.set_xticks(range(3), class_names, rotation=18)
        ax.set_yticks(range(3), class_names)
        ax.set_title(figures[policy][0], fontsize=10)
    fig.supxlabel("Predicted class")
    fig.supylabel("Observed class")
    fig.savefig(out / "confusion_matrices.png", dpi=150)
    plt.close(fig)

    sites = sites.loc[sites.scenario.eq(PRIMARY)]
    wi6p = sites.heldout_site.str.startswith("WI6P")
    if wi6p.any():
        focus = [policy for policy in figures if policy in primary.index and (
            policy.startswith("iforest_") or policy == "two_stage_isolation_forest"
        )]
        wi6p_counts = sites.loc[wi6p].groupby("policy").false_rejections.sum().reindex(focus)
        other_counts = (primary.loc[focus].false_rejections - wi6p_counts)
        positions = np.arange(len(focus))[::-1]
        fig, ax = plt.subplots(figsize=(8.1, 4.5), layout="constrained")
        ax.barh(positions, wi6p_counts, color="#8358a4", label="WI6P")
        ax.barh(positions, other_counts, left=wi6p_counts, color="#8eabb8", label="Other sites")
        ax.set_yticks(positions, [figures[policy][0] for policy in focus], fontsize=9)
        ax.set_xlabel("False rejections of usable or partially usable observations")
        ax.set_title("False rejections at WI6P and other confirmed sites")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.legend(frameon=False)
        fig.savefig(out / "wi6p_false_rejections.png", dpi=150)
        plt.close(fig)


def run_augmented(csv, out, shared_sets, include_exploratory=False):
    if out.exists():
        raise FileExistsError(f"Study output already exists: {out}")
    data, available, sha = read_augmented(csv)
    parts = partitions(data)
    features = {name: sorted(set(available) & columns)
                for name, columns in feature_options(shared_sets).items()}
    tables, records, unavailable = evaluate_augmented(parts, features, include_exploratory)
    root = Path(__file__).resolve().parents[1]
    sources = (
        "scripts/benchmark_dashboard_optimization.py", "scripts/_dashboard_augmented_optimization.py",
        "scripts/benchmark_dashboard_augmented.py", "scripts/benchmark_dashboard_v2.py",
        "scripts/benchmark_dashboard_ablation.py", "src/rf_quality/dashboard_features.py", "uv.lock",
    )
    records["study_manifest"] = {
        "audit": build_audit(data, parts, available, sha),
        "seed": SEED,
        "class_order": CLASSES,
        "source_sha256": {path: sha256_file(root / path) for path in sources},
        "python": platform.python_version(),
        "package_versions": {name: version(name) for name in (
            "numpy", "pandas", "scikit-learn", "xgboost", "matplotlib",
        )},
        "threads": {key: os.environ.get(key) for key in (
            "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
        )},
        "outer_protocol": "Leave one confirmed 10 MHz physical site out; pool test predictions",
        "inner_protocol": {
            "supervised": "Physical-site LOSO with two failure sites; stratified with one",
            "anomaly": "Physical-site LOSO with valid-only fits and RF column screening",
            "hybrid": "Matched supervised inner folds, with full-feature valid-only Isolation Forest",
        },
        "stage2": "Reference balanced logistic regression on confirmed valid training rows",
        "budgets_percent": BUDGETS,
        "gate_component_budgets_percent": VALID_GATE_BUDGETS,
        "selection": "Max inner failure F2 under budget, then fewer false rejects, AP, grid order",
        "threshold_ties": "Higher cutoff for equal F2 and equal false rejects",
        "anomaly_score": "Negative decision function minus in-fit valid median, divided by "
                         "in-fit valid IQR (minimum 0.02)",
        "feature_candidates": features,
        "candidates_in_tie_order": {name: [asdict(cfg) for cfg in grid]
                                    for name, grid in grids().items()},
        "unavailable_ablations": unavailable,
        "exploratory_training": (
            "Imported human-folder training only, confirmed-only validation and test; "
            "physical-site and frequency overlap remain unresolved" if include_exploratory else None
        ),
    }
    out.mkdir(parents=True)
    for name, table in tables.items():
        table.to_csv(out / f"{name}.csv", index=False)
    for name, contents in records.items():
        (out / f"{name}.json").write_text(json.dumps(contents, indent=2, allow_nan=False) + "\n")
    aggregate_figures(out, tables["model_metrics"], tables["per_site_metrics"],
                      records["confusion_matrices"])
