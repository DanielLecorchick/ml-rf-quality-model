#!/usr/bin/env python3
"""Optimize observation classifiers on the audited v1 or augmented 10 MHz site splits."""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from _dashboard_evaluation import load_reference, summarize_splits
from benchmark_dashboard_ablation import feature_families, verify_full_result
from benchmark_dashboard_csv import fit_model, metrics, split_manifest, training_features
from sklearn.base import clone
from sklearn.metrics import average_precision_score
from sklearn.pipeline import Pipeline

from rf_quality.dashboard_features import FEATURE_SCHEMA
from rf_quality.feature_artifacts import score_estimator
from rf_quality.provenance import sha256_file

OBJECTIVES = ("f1_poor", "balanced_accuracy", "f0_5_poor", "f2_poor")
METRICS = ("precision_poor", "recall_poor", "specificity", *OBJECTIVES, "average_precision")
COUNTS = ("tn", "fp", "fn", "tp")
PAIRED_METRICS = ("f1_poor", "balanced_accuracy", "average_precision")
CONTROL = "isolation_forest"  # Highest v1 mean F1 and AP, fixed for the paired comparisons.
KEYS = ["model", "feature_policy", "parameter_policy", "threshold_objective"]
GRIDS = {
    "logistic": {
        "v1": {},
        "l2_c0.01": {"logisticregression__C": 0.01},
        "l2_c1": {"logisticregression__C": 1.0},
        "l1_c0.1": {"logisticregression__penalty": "l1", "logisticregression__solver": "liblinear"},
        "l1_c1": {"logisticregression__penalty": "l1", "logisticregression__solver": "liblinear",
                  "logisticregression__C": 1.0},
    },
    "xgboost": {
        "v1": {},
        "depth1": {"max_depth": 1},
        "depth3": {"max_depth": 3},
        "stronger_regularization": {"reg_lambda": 15, "min_child_weight": 2},
        "fewer_trees": {"n_estimators": 60},
    },
    "isolation_forest": {
        "v1": {},
        "fewer_trees": {"isolationforest__n_estimators": 80},
        "fewer_features": {"isolationforest__max_features": 0.6},
        "fewer_samples": {"isolationforest__max_samples": 0.65},
        "fewer_features_and_samples": {
            "isolationforest__max_features": 0.6, "isolationforest__max_samples": 0.65,
        },
    },
}


def feature_sets() -> dict[str, set[str]]:
    families = feature_families()
    full = set().union(*families.values())
    spectral = set(families["spectral_noise"])
    return {
        "full": full,
        "spectral_noise": spectral,
        "spectral_noise_plus_amplitude_power": spectral | set(families["amplitude_power"]),
        "without_frequency_bandwidth": full - set(families["frequency_bandwidth"]),
    }


def decision_metrics(tn, fp, fn, tp):
    """Compute hard-decision metrics for class-diverse targets and scalar or array counts."""
    precision = tp / np.maximum(tp + fp, 1)
    recall = tp / (tp + fn)
    specificity = tn / (tn + fp)
    return {
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        "precision_poor": precision, "recall_poor": recall, "specificity": specificity,
        "balanced_accuracy": (recall + specificity) / 2,
        "f1_poor": 2 * tp / (2 * tp + fp + fn),
        "f0_5_poor": 1.25 * tp / (1.25 * tp + 0.25 * fn + fp),
        "f2_poor": 5 * tp / (5 * tp + 4 * fn + fp),
    }


def validation_thresholds(y, scores):
    """Select from every distinct decision, including predicting all or no poor rows."""
    order = np.argsort(scores)
    cuts, first = np.unique(scores[order], return_index=True)
    cuts = np.r_[cuts, np.nextafter(cuts[-1], np.inf)]
    first = np.r_[first, len(scores)]
    poor_below = np.r_[0, np.cumsum(y[order])][first]
    usable_below = first - poor_below
    values = decision_metrics(usable_below, len(y) - y.sum() - usable_below,
                              poor_below, y.sum() - poor_below)
    ap = float(average_precision_score(y, scores))
    rows = {}
    for objective in OBJECTIVES:
        secondary = "f1_poor" if objective == "balanced_accuracy" else "balanced_accuracy"
        index = max(range(len(cuts)), key=lambda i: (values[objective][i], values[secondary][i]))
        rows[objective] = {
            "threshold": float(cuts[index]), "average_precision": ap,
            **{name: array[index].item() for name, array in values.items()},
        }
    return rows


@dataclass
class Candidate:
    features: str
    columns: list[str]
    parameters: str
    estimator: object
    validation: dict[str, dict]

    @property
    def average_precision(self):
        return self.validation["f1_poor"]["average_precision"]


def select_candidates(name, x_train, y_train, x_valid, y_valid, columns_by_set, seed):
    """Fit on training rows and lock all choices using validation rows."""
    policies, trials = {}, []
    defaults = None
    winners = []
    for features, columns in columns_by_set.items():
        x_fit = x_train.loc[:, columns].to_numpy()
        x_val = x_valid.loc[:, columns].to_numpy()
        if not columns or (name == CONTROL and np.isnan(x_fit[y_train == 0]).all()):
            for parameters in GRIDS[name]:
                for objective in OBJECTIVES:
                    trials.append({
                        "feature_set": features, "parameters": parameters,
                        "threshold_objective": objective, "status": "no_fittable_features",
                    })
            policies[features, "v1"] = policies[features, "validation"] = None
            continue
        default = fit_model(name, x_fit, y_train, seed)
        if defaults is None:
            if isinstance(default, Pipeline):
                defaults = {
                    step: estimator.get_params() for step, estimator in default.steps
                }
                defaults["simpleimputer"]["missing_values"] = "NaN"
            else:
                defaults = default.get_params()
                defaults.pop("missing")  # XGBoost uses its native NaN sentinel.
        candidates = []
        for parameters, overrides in GRIDS[name].items():
            if overrides:
                model = clone(default).set_params(**overrides)
                if name == "isolation_forest":
                    model.fit(x_fit[y_train == 0])
                else:
                    model.fit(x_fit, y_train)
            else:
                model = default
            validation = validation_thresholds(y_valid, score_estimator(name, model, x_val))
            candidates.append(Candidate(features, columns, parameters, model, validation))
        winner = max(candidates, key=lambda candidate: candidate.average_precision)
        winners.append(winner)
        policies[features, "v1"] = candidates[0]
        policies[features, "validation"] = winner
        for candidate in candidates:
            for objective, row in candidate.validation.items():
                trials.append({
                    "feature_set": features, "parameters": candidate.parameters,
                    "threshold_objective": objective, "status": "evaluated",
                    "parameters_selected": candidate is winner, **row,
                })
    policies["validation", "validation"] = max(
        winners, key=lambda c: (c.average_precision, -len(c.columns)),
    )
    return policies, trials, defaults


def prediction_metrics(y, scores, decisions):
    tn = int(((y == 0) & (decisions == 0)).sum())
    tp = int(((y == 1) & (decisions == 1)).sum())
    return {
        **decision_metrics(tn, int((y == 0).sum()) - tn, int((y == 1).sum()) - tp, tp),
        "average_precision": average_precision_score(y, scores),
    }


def evaluate(reference):
    rows, predictions, trials, splits = [], [], [], []
    x = reference.frame[reference.features]
    y = reference.frame.y_poor.to_numpy()
    feature_options = feature_sets()
    saved_metrics = reference.scores.set_index(["model", "seed"])
    saved_scores = reference.predictions.set_index(["model", "seed", "observation_id"]).score
    saved_scores = saved_scores.sort_index()
    for seed, (train, valid, test) in reference.splits.items():
        training_columns = training_features(x.iloc[train])
        columns_by_set = {
            key: [column for column in training_columns if column in allowed]
            for key, allowed in feature_options.items()
        }
        split = split_manifest(reference.frame, reference.frame.site.to_numpy(), seed,
                               (train, valid, test), training_columns)
        split.update(fitted_features=columns_by_set, v1_model_settings={})
        metadata = reference.frame.iloc[test][["observation_id", "site", "y_poor"]]
        for model in GRIDS:
            policies, validation_rows, defaults = select_candidates(
                model, x.iloc[train], y[train], x.iloc[valid], y[valid], columns_by_set, seed,
            )
            split["v1_model_settings"][model] = defaults
            trials.extend({"seed": seed, "model": model, **row} for row in validation_rows)
            scored = {}
            for (feature_policy, parameter_policy), candidate in policies.items():
                tags = {"seed": seed, "model": model, "feature_policy": feature_policy,
                        "parameter_policy": parameter_policy}
                if candidate is None:
                    rows.extend({
                        **tags, "threshold_objective": objective, "status": "no_fittable_features",
                    } for objective in OBJECTIVES)
                    continue
                candidate_key = (candidate.features, candidate.parameters)
                if candidate_key not in scored:
                    scored[candidate_key] = score_estimator(
                        model, candidate.estimator, x.iloc[test][candidate.columns].to_numpy(),
                    )
                scores = scored[candidate_key]
                if (feature_policy, parameter_policy) == ("full", "v1"):
                    cutoff = candidate.validation["f1_poor"]["threshold"]
                    verify_full_result(
                        saved_metrics.loc[model, seed],
                        saved_scores.loc[model, seed].reindex(metadata.observation_id).to_numpy(),
                        {"model": model, "seed": seed, "threshold": cutoff,
                         **metrics(y[test], scores, cutoff)}, scores,
                    )
                for objective, validation in candidate.validation.items():
                    cutoff = validation["threshold"]
                    decisions = (scores >= cutoff).astype(int)
                    labels = {**tags, "threshold_objective": objective,
                              "selected_features": candidate.features,
                              "selected_parameters": candidate.parameters}
                    rows.append({
                        **labels, "status": "evaluated", "threshold": cutoff,
                        "feature_count": len(candidate.columns), "n": len(test),
                        "bad": int(y[test].sum()), **prediction_metrics(y[test], scores, decisions),
                    })
                    predictions.append(metadata.assign(**labels, score=scores, pred_poor=decisions))
        splits.append(split)
    return pd.DataFrame(rows), pd.concat(predictions, ignore_index=True), pd.DataFrame(trials), splits


def compare(reference_scores, rows):
    baseline_decisions = decision_metrics(*(reference_scores[k] for k in COUNTS))
    reference_scores = reference_scores.assign(**baseline_decisions)
    common = reference_scores.loc[reference_scores.model.eq(CONTROL)].set_index("seed")
    own = reference_scores.set_index(["model", "seed"])
    compared = rows.join(own[list(PAIRED_METRICS)].add_suffix("_v1"), on=["model", "seed"],
                         validate="many_to_one")
    compared = compared.join(common[list(PAIRED_METRICS)].add_suffix("_v1_if"), on="seed",
                             validate="many_to_one")
    deltas = []
    for metric in PAIRED_METRICS:
        for control in ("v1", "v1_if"):
            column = f"{metric}_delta_{control}"
            compared[column] = compared[metric] - compared[f"{metric}_{control}"]
            for direction, sign in (("wins", 1), ("losses", -1)):
                compared[f"{column}_{direction}"] = (sign * compared[column] > 1e-12).where(
                    compared[column].notna(),
                )
            deltas.append(column)
    summary = summarize_splits(compared, KEYS, (*METRICS, *COUNTS, *deltas))
    tally = {
        f"{column}_{direction}": (f"{column}_{direction}", "sum")
        for column in deltas for direction in ("wins", "losses")
    }
    summary = summary.join(compared.groupby(KEYS).agg(**tally), on=KEYS)
    for column in deltas:
        summary[f"{column}_ties"] = (summary[f"{column}_count"] - summary[f"{column}_wins"]
                                     - summary[f"{column}_losses"])
    baseline = summarize_splits(reference_scores, ["model"], (*METRICS, *COUNTS))
    return compared, summary, baseline


def site_diagnostics(reference, predictions):
    """Drop one test site at a time with saved scores, keeping paired, two-class seeds."""
    frame = reference.frame
    primary = predictions.feature_policy.eq("validation") & predictions.threshold_objective.eq(
        "f1_poor",
    )
    threshold_only = predictions.feature_policy.eq("full") & predictions.parameter_policy.eq("v1")
    policies = predictions.loc[primary | threshold_only].groupby(["seed", *KEYS], sort=False)
    saved = reference.predictions.set_index(["model", "seed", "observation_id"]).sort_index()
    exposure, sensitivity = [], []
    for site, observations in frame.groupby("site", sort=True):
        test_seeds = [seed for seed, (_, _, test) in reference.splits.items()
                      if site in set(frame.site.iloc[test])]
        exposure.append({
            "site": site, "observations": len(observations),
            "poor_observations": int(observations.y_poor.sum()), "test_splits": len(test_seeds),
            "test_appearances": len(test_seeds) * len(observations),
        })
        for (seed, model, *policy), rows in policies:
            retained = rows.loc[rows.site.ne(site)]
            if retained.y_poor.nunique() != 2:
                continue
            keyed = saved.loc[(model, seed)].loc[retained.observation_id]
            control = saved.loc[(CONTROL, seed)].loc[retained.observation_id]
            y = retained.y_poor.to_numpy()
            result = prediction_metrics(y, retained.score.to_numpy(), retained.pred_poor.to_numpy())
            own = prediction_metrics(y, keyed.score.to_numpy(), keyed.pred_poor.to_numpy())
            common = prediction_metrics(y, control.score.to_numpy(), control.pred_poor.to_numpy())
            sensitivity.append({
                "omitted_test_site": site, "model": model, "seed": seed, "n": len(retained),
                **dict(zip(KEYS[1:], policy, strict=True)),
                **{f"{m}_delta_v1": result[m] - own[m] for m in PAIRED_METRICS},
                **{f"{m}_delta_v1_if": result[m] - common[m] for m in PAIRED_METRICS},
            })
    deltas = tuple(f"{m}_delta_{ref}" for m in PAIRED_METRICS for ref in ("v1", "v1_if"))
    splits = pd.DataFrame(sensitivity, columns=["omitted_test_site", *KEYS, "seed", "n", *deltas])
    summary = summarize_splits(splits, ["omitted_test_site", *KEYS], deltas)
    return pd.DataFrame(exposure), splits, summary


def run(csv, baseline, out, site_map=None):
    out, baseline = out.resolve(), baseline.resolve()
    if out.is_relative_to(baseline):
        raise ValueError("Use a separate output directory outside the v1 benchmark")
    if out.exists():
        raise FileExistsError(f"Study output already exists: {out}")
    reference = load_reference(csv, baseline, site_map)
    rows, predictions, trials, splits = evaluate(reference)
    compared, summary, v1 = compare(reference.scores, rows)
    exposure, omitted, omitted_summary = site_diagnostics(reference, predictions)
    root = Path(__file__).resolve().parents[1]
    sources = (
        "scripts/benchmark_dashboard_optimization.py", "scripts/_dashboard_evaluation.py",
        "scripts/benchmark_dashboard_csv.py", "scripts/benchmark_dashboard_ablation.py",
        "src/rf_quality/dashboard_features.py", "src/rf_quality/feature_artifacts.py", "uv.lock",
    )
    manifest = {
        **reference.provenance,
        "source_sha256": {path: sha256_file(root / path) for path in sources},
        "threads": {key: os.environ.get(key) for key in (
            "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
        )},
        "feature_schema": FEATURE_SCHEMA,
        "candidate_feature_sets": {key: sorted(values) for key, values in feature_sets().items()},
        "parameter_overrides_from_v1": GRIDS,
        "feature_tie_order": list(feature_sets()),
        "parameter_tie_order": {name: list(grid) for name, grid in GRIDS.items()},
        "parameter_selection": "Max validation AP, grid order breaks ties with v1 first",
        "feature_selection": "Max validation AP, fewer eligible training columns then set order",
        "threshold_selection": (
            "Max validation objective, then balanced accuracy (F1 for balanced accuracy), "
            "then lowest cutoff, poor when score >= cutoff"
        ),
        "threshold_objectives": OBJECTIVES,
        "scoring": {"logistic": "Poor probability", "xgboost": "Poor probability",
                    "isolation_forest": "Negative decision function"},
        "common_v1_control": CONTROL,
        "primary_policy": {
            "feature_policy": "validation", "parameter_policy": "validation",
            "threshold_objective": "f1_poor",
        },
        "confusion_matrix": [["tn", "fp"], ["fn", "tp"]],
        "v1_full_f1_refits_match": True,
    }
    out.mkdir(parents=True)
    for name, table in {
        "validation_trials": trials, "metrics_by_split": compared, "predictions_by_split": predictions,
        "study_summary": summary, "v1_summary": v1, "site_exposure": exposure,
        "site_omission_by_split": omitted, "site_omission_summary": omitted_summary,
    }.items():
        table.to_csv(out / f"{name}.csv", index=False)
    for name, data in (("study_manifest", manifest), ("splits", splits)):
        (out / f"{name}.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--protocol", choices=("v1", "augmented"), default="v1")
    parser.add_argument("--baseline", type=Path, help="Audited full-cohort v1 output")
    parser.add_argument("--out", type=Path, required=True, help="New study output directory")
    parser.add_argument("--site-map", type=Path, help="Original v1 site map, when used")
    parser.add_argument("--include-exploratory", action="store_true",
                        help="Include the augmented imported-training sensitivity analysis")
    args = parser.parse_args()
    try:
        if args.protocol == "augmented":
            from _dashboard_augmented_optimization import run_augmented

            if args.baseline or args.site_map:
                parser.error("--baseline and --site-map apply only to v1")
            run_augmented(args.csv, args.out, feature_sets(), args.include_exploratory)
        else:
            if not args.baseline or args.include_exploratory:
                parser.error("v1 requires --baseline and does not use --include-exploratory")
            run(args.csv, args.baseline, args.out, args.site_map)
    except (OSError, ValueError, TypeError, KeyError) as error:
        parser.error(str(error))
    print(args.out)


if __name__ == "__main__":
    main()
