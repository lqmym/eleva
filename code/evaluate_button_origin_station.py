#!/usr/bin/env python3
"""Evaluate button-reference distances using the frozen questionnaire folds.

This driver does not call previous experiment scripts. Only the simulator's
generic occupancy-grid path search is reused. All outcome labels remain inside
their assigned training/test layout groups. Queue experiments are unchanged.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import math
import os
from pathlib import Path
import sys
import warnings

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/station"
PREVIOUS = ROOT / "results/queue"
DISTANCE_MODE = "button-euclidean"
sys.path.insert(0, str(ROOT / "vendor"))

import joblib
from lightgbm import LGBMRanker
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import rankdata, wilcoxon
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.multitest import multipletests
from threadpoolctl import threadpool_limits

import simulate_integrated_elevator_benchmark as sim

SEED = 20261104
TERMS = ["move_cost", "social_cost", "context_cost"]
FEATURES = ["button_distance_grid", "max_button_distance_grid",
            "nearest_person_distance_grid", "passenger_count",
            "nearest_corner_distance_grid", "max_corner_distance_grid",
            "lateral_distance_to_centerline_grid"]
LEARNERS = ["ridge", "random_forest", "hist_gradient_boosting", "mlp",
            "pairwise_ltr", "lambdamart"]
CONTROLS = {"entry_path_control": "entry_move_cost",
            "via_button_control": "via_button_move_cost"}
LABELS = {"ours": "Ours", "ridge": "Ridge", "random_forest": "RF",
          "hist_gradient_boosting": "GBDT", "mlp": "MLP",
          "pairwise_ltr": "Linear LTR", "lambdamart": "LambdaMART",
          "entry_path_control": "Entry path", "via_button_control": "Via-button route",
          "button_euclidean_control": "Button Euclidean", "equal_weights": "Equal weights",
          "random": "Random"}
for term in range(1, 4):
    LABELS[f"without_t{term}"] = f"w/o T{term} (delete)"
    LABELS[f"retuned_without_t{term}"] = f"w/o T{term} (retuned)"
    LABELS[f"free_without_t{term}"] = f"w/o T{term} (free)"
    LABELS[f"t{term}_only"] = f"T{term} only"
LABELS.update({"without_t1": "w/o T1 (access tie)",
    "retuned_without_t1": "w/o T1 (retuned + access tie)",
    "free_without_t1": "w/o T1 (free + access tie)",
    "t2_only": "T2 + access tie", "t3_only": "T3 + access tie",
    "strict_without_t1": "w/o T1 (delete)",
    "strict_retuned_without_t1": "w/o T1 (retuned)",
    "strict_free_without_t1": "w/o T1 (free)",
    "strict_t2_only": "T2 only", "strict_t3_only": "T3 only"})


def configure_experiment(distance_mode):
    """Keep the prior path experiment reproducible and Euclidean outputs separate."""
    global DISTANCE_MODE, OUTPUT, FEATURES, CONTROLS
    DISTANCE_MODE = distance_mode
    OUTPUT = ROOT / ("results/station" if distance_mode == "button-euclidean"
                     else "results/station_path_control")
    FEATURES = (["button_distance_grid", "max_button_distance_grid"] if distance_mode == "button-euclidean"
                else ["access_path_length_grid", "max_access_path_length_grid"]) + [
        "nearest_person_distance_grid", "passenger_count", "nearest_corner_distance_grid",
        "max_corner_distance_grid", "lateral_distance_to_centerline_grid"]
    CONTROLS = {"entry_path_control": "entry_move_cost", "via_button_control": "via_button_move_cost"}
    if distance_mode == "button-path":
        CONTROLS["button_euclidean_control"] = "button_euclidean_move_cost"


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2,
        default=lambda obj: obj.item() if isinstance(obj, np.generic) else str(obj)), encoding="utf-8")


def button_shortest_paths(rows, cols, occupied):
    """Survey panel at x=cols-1 becomes x=0 in the mirrored simulator grid.

    This is the same virtual-boundary-node convention as the entry-path model;
    the internal graph has unit four-neighbour edges and blocked occupied cells.
    The connector is an idealized start projection, not proof of arm reach.
    """
    seeds = {sim.cell_to_position(0, col, cols): math.hypot(col, .5)
             for col in range(cols) if sim.cell_to_position(0, col, cols) not in occupied}
    minimum = min(seeds.values(), default=float("inf"))
    seeds = {candidate: distance for candidate, distance in seeds.items()
             if abs(distance - minimum) < 1e-10}
    distances, _, _ = sim.shortest_paths_from_initial(rows, cols, occupied, seeds)
    return distances


def prepare_frame():
    source = pd.read_csv(PREVIOUS / "station_recomputed_terms.csv")
    records, coverage = [], []
    for sid, group in source.groupby("scenario_id", sort=False):
        rows, cols = int(group.rows.iloc[0]), int(group.cols.iloc[0])
        occupied = set(ast.literal_eval(group.occupied_pos.iloc[0]))
        distances = button_shortest_paths(rows, cols, occupied)
        keep = (group.copy() if DISTANCE_MODE == "button-euclidean" else
                group[group.option_pos.map(lambda c: math.isfinite(distances.get(c, float("inf"))))].copy())
        if keep.empty or keep.survey_share.sum() <= 0:
            raise ValueError(f"No evaluable common reachable choices: {sid}")
        shares = keep.survey_share / keep.survey_share.sum()
        panel_paths = keep.option_pos.map(distances)
        panel_euclidean = keep.option_pos.map(
            lambda c: math.dist(sim.position_to_cell(int(c), cols), (-.5, 0.)))
        # Align asymmetric panel geometry with the original questionnaire, not
        # only a diagram's left/right wording. Reflection preserves this length.
        expected_legacy = (cols - 1) / 2 + panel_euclidean
        if not np.allclose(keep.legacy_path.to_numpy(float), expected_legacy.to_numpy(float), atol=1e-10):
            raise ValueError(f"Survey/simulator panel coordinates disagree: {sid}")
        entry_paths = keep.access_path_length_grid.copy()
        access_distance = panel_euclidean if DISTANCE_MODE == "button-euclidean" else panel_paths
        coverage.append(dict(scenario_id=sid, geometry_group=int(group.geometry_group.iloc[0]),
            grid_size=group.grid_size.iloc[0], entry_reachable_candidates=len(group),
            common_reachable_candidates=len(keep), removed_candidates=len(group) - len(keep),
            retained_original_vote_share=float(keep.original_survey_share.sum()),
            original_optimum_reachable=bool(keep.original_questionnaire_optimum.any()),
            removed_candidate_ids=json.dumps(sorted(set(group.option_pos) - set(keep.option_pos)))))
        for index, row in keep.iterrows():
            result = row.to_dict()
            result.update(survey_share=float(shares.loc[index]),
                entry_path_length_grid=float(entry_paths.loc[index]),
                button_path_length_grid=float(panel_paths.loc[index]),
                button_euclidean_length_grid=float(panel_euclidean.loc[index]),
                access_path_length_grid=float(access_distance.loc[index]),
                max_access_path_length_grid=float(access_distance.max()),
                button_distance_grid=float(panel_euclidean.loc[index]),
                max_button_distance_grid=float(panel_euclidean.max()),
                move_cost=float(access_distance.loc[index] / access_distance.max()),
                entry_move_cost=float(entry_paths.loc[index] / entry_paths.max()),
                via_button_move_cost=float(row.legacy_path / keep.legacy_path.max()),
                button_euclidean_move_cost=float(panel_euclidean.loc[index] / panel_euclidean.max()))
            result["move_utility"] = 1 - result["move_cost"]
            result["path_length_from_door"] = float(entry_paths.loc[index])
            result["button_x_grid"], result["button_y_grid"] = 0., -.5
            records.append(result)
    frame = pd.DataFrame(records)
    if frame.geometry_group.nunique() != 38 or frame.scenario_id.nunique() != 76:
        raise ValueError("The declared 38-layout, 76-scene population was not preserved")
    if not np.isfinite(frame[FEATURES].to_numpy(float)).all():
        raise ValueError("Nonfinite model input")
    frame.to_csv(OUTPUT / "station_terms.csv", index=False)
    pd.DataFrame(coverage).to_csv(OUTPUT / "candidate_coverage.csv", index=False)
    frame[["scenario_id", "option_pos", "geometry_group", *FEATURES]].to_csv(
        OUTPUT / "model_inputs.csv", index=False)
    return frame


def weight_grid(missing=None, free=False):
    if missing is None:
        return np.asarray([(i / 20, j / 20, (20 - i - j) / 20)
            for i in range(2, 17) for j in range(2, 19 - i) if 20 - i - j >= 2])
    active = [i for i in range(3) if i != missing]
    result = []
    for i in range(0 if free else 2, 21 if free else 19):
        weights = np.zeros(3)
        weights[active] = [i / 20, 1 - i / 20]
        result.append(weights)
    return np.asarray(result)


def station_metrics(frame, scores, accessibility_tie=True):
    result = []
    for _, group in frame.assign(_score=np.asarray(scores)).groupby("scenario_id", sort=False):
        rel = group.survey_share.to_numpy(float)
        tie_distance = np.round(group.move_cost.to_numpy(float), 10) if accessibility_tie else np.zeros(len(group))
        order = np.lexsort((group.option_pos.to_numpy(int), tie_distance,
                            np.round(-group._score.to_numpy(float), 10)))
        cutoff = min(3, len(group))
        discount = 1 / np.log2(np.arange(2, cutoff + 2))
        ideal = np.dot(np.sort(rel)[::-1][:cutoff], discount)
        ranks = np.empty(len(group), int)
        ranks[order] = np.arange(len(group))
        total = correct = 0.
        for i in range(len(group)):
            for j in range(i + 1, len(group)):
                gap = rel[i] - rel[j]
                if abs(gap) <= 1e-12:
                    continue
                total += abs(gap)
                correct += abs(gap) * int((ranks[i] < ranks[j]) == (gap > 0))
        result.append(dict(scenario_id=group.scenario_id.iloc[0], geometry_group=int(group.geometry_group.iloc[0]),
            grid_size=group.grid_size.iloc[0], candidate_count=len(group),
            ndcg_at_3=float(np.dot(rel[order[:cutoff]], discount) / ideal),
            top1_accuracy=float(abs(rel[order[0]] - rel.max()) <= 1e-12),
            choice_regret=float(rel.max() - rel[order[0]]),
            weighted_pairwise_accuracy=correct / total if total else 1.,
            original_top1_accuracy=float(group.original_questionnaire_optimum.iloc[order[0]])))
    return pd.DataFrame(result)


def station_search(frame, candidates, accessibility_tie=True):
    """Vectorized search with exactly the declared ranking/selection tie rules."""
    ndcg = np.zeros(len(candidates))
    regret = np.zeros(len(candidates))
    accuracy = np.zeros(len(candidates))
    scenes = 0
    for _, group in frame.groupby("scenario_id", sort=False):
        cost = np.round(candidates @ group[TERMS].to_numpy(float).T, 10)
        shape = cost.shape
        ids = np.broadcast_to(group.option_pos.to_numpy(int), shape)
        tie_distance = np.round(group.move_cost.to_numpy(float), 10) if accessibility_tie else np.zeros(len(group))
        movement = np.broadcast_to(tie_distance, shape)
        order = np.lexsort((ids, movement, cost), axis=1)
        rel = group.survey_share.to_numpy(float)
        cutoff = min(3, len(group))
        discount = 1 / np.log2(np.arange(2, cutoff + 2))
        ndcg += (rel[order[:, :cutoff]] * discount).sum(axis=1) / np.dot(np.sort(rel)[::-1][:cutoff], discount)
        regret += rel.max() - rel[order[:, 0]]
        ranks = np.argsort(order, axis=1)
        total = 0.
        correct = np.zeros(len(candidates))
        for i in range(len(group)):
            for j in range(i + 1, len(group)):
                gap = rel[i] - rel[j]
                if abs(gap) <= 1e-12:
                    continue
                total += abs(gap)
                correct += abs(gap) * ((ranks[:, i] < ranks[:, j]) == (gap > 0))
        accuracy += correct / total if total else 1.
        scenes += 1
    best = min(range(len(candidates)), key=lambda i: (-ndcg[i] / scenes, regret[i] / scenes,
        -accuracy[i] / scenes, float(((candidates[i] - 1 / 3) ** 2).sum()), tuple(candidates[i])))
    return candidates[best]


def formula_weights(train):
    weights = {"ours": station_search(train, weight_grid()), "equal_weights": np.ones(3) / 3}
    for i in range(3):
        value = weights["ours"].copy()
        value[i] = 0
        weights[f"without_t{i + 1}"] = value / value.sum()
        weights[f"retuned_without_t{i + 1}"] = station_search(train, weight_grid(i))
        weights[f"free_without_t{i + 1}"] = station_search(train, weight_grid(i, True))
        weights[f"t{i + 1}_only"] = np.eye(3)[i]
    return weights


def fold_data(repeat, fold):
    frame = pd.read_csv(OUTPUT / "station_terms.csv")
    archive = json.loads((ROOT / "data/splits/station" /
                          f"repeat_{repeat:02d}_fold_{fold}.json").read_text())
    train = frame[frame.geometry_group.isin(archive["train_groups"])].copy()
    test = frame[frame.geometry_group.isin(archive["test_groups"])].copy()
    if not set(train.geometry_group).isdisjoint(test.geometry_group):
        raise ValueError("Layout leakage")
    return train, test, archive


def formula_job(task):
    repeat, fold = task
    path = OUTPUT / "formula_folds" / f"repeat_{repeat:02d}_fold_{fold}.csv"
    if path.exists():
        return task
    train, test, archive = fold_data(repeat, fold)
    weights = formula_weights(train)
    rows = []
    for method, weight in weights.items():
        result = station_metrics(test, -test[TERMS].to_numpy(float) @ weight)
        result["method_key"] = method
        rows.append(result)
    controls = {}
    for method, column in CONTROLS.items():
        local_train, local_test = train.copy(), test.copy()
        local_train["move_cost"], local_test["move_cost"] = train[column], test[column]
        weight = station_search(local_train, weight_grid())
        result = station_metrics(local_test, -local_test[TERMS].to_numpy(float) @ weight)
        result["method_key"] = method
        rows.append(result)
        controls[method] = weight.tolist()
    random_rows = []
    for _, group in test.groupby("scenario_id", sort=False):
        rel = group.survey_share.to_numpy(float)
        cutoff = min(3, len(group))
        discount = 1 / np.log2(np.arange(2, cutoff + 2))
        row = station_metrics(group, np.zeros(len(group))).iloc[0].to_dict()
        row.update(ndcg_at_3=float(rel.mean() * discount.sum() / np.dot(np.sort(rel)[::-1][:cutoff], discount)),
            top1_accuracy=float(np.isclose(rel, rel.max()).mean()),
            choice_regret=float(rel.max() - rel.mean()),
            weighted_pairwise_accuracy=.5 if len(group) > 1 else 1.,
            original_top1_accuracy=float(group.original_questionnaire_optimum.mean()))
        random_rows.append(row)
    result = pd.DataFrame(random_rows)
    result["method_key"] = "random"
    rows.append(result)
    result = pd.concat(rows, ignore_index=True)
    result["repeat"], result["outer_fold"] = repeat, fold
    result.to_csv(path, index=False)
    dump(path.with_suffix(".json"), dict(train_groups=archive["train_groups"], test_groups=archive["test_groups"],
        weights={key: value.tolist() for key, value in weights.items()}, control_weights=controls))
    return task


def strict_formula_job(task):
    """Remove T1 from both the score and tie rule, including training search."""
    repeat, fold = task
    path = OUTPUT / "strict_folds" / f"repeat_{repeat:02d}_fold_{fold}.csv"
    if path.exists():
        return task
    train, test, archive = fold_data(repeat, fold)
    fitted = json.loads((OUTPUT / "formula_folds" / path.name).with_suffix(".json").read_text())
    weights = {
        "strict_without_t1": np.asarray(fitted["weights"]["without_t1"]),
        "strict_retuned_without_t1": station_search(train, weight_grid(0), accessibility_tie=False),
        "strict_free_without_t1": station_search(train, weight_grid(0, True), accessibility_tie=False),
        "strict_t2_only": np.array([0., 1., 0.]),
        "strict_t3_only": np.array([0., 0., 1.]),
    }
    rows = []
    for method, weight in weights.items():
        result = station_metrics(test, -test[TERMS].to_numpy(float) @ weight, accessibility_tie=False)
        result["method_key"] = method
        rows.append(result)
    result = pd.concat(rows, ignore_index=True)
    result["repeat"], result["outer_fold"] = repeat, fold
    result.to_csv(path, index=False)
    dump(path.with_suffix(".json"), dict(train_groups=archive["train_groups"], test_groups=archive["test_groups"],
        weights={key: value.tolist() for key, value in weights.items()},
        tie_rule="cost rounded to 10 decimals, fixed candidate ID; no access tie"))
    return task


def estimator_grid():
    return {
        "ridge": [dict(alpha=a) for a in [.01, .1, 1., 10., 100.]],
        "random_forest": [dict(max_depth=d, min_samples_leaf=l) for d in [4, 8, None] for l in [3, 8]],
        "hist_gradient_boosting": [dict(learning_rate=r, max_leaf_nodes=l, l2_regularization=a)
            for r in [.03, .08] for l in [7, 15] for a in [0., 1.]],
        "mlp": [dict(hidden_layer_sizes=l, alpha=a) for l in [(16,), (32, 16)] for a in [.001, .01]],
        "pairwise_ltr": [dict(C=c) for c in [.01, .1, 1., 10.]],
        "lambdamart": [dict(num_leaves=3, min_child_samples=5), dict(num_leaves=7, min_child_samples=5),
                       dict(num_leaves=7, min_child_samples=10)],
    }


def fit_model(method, frame, params, seed):
    if method == "lambdamart":
        frame = frame.sort_values("scenario_id").copy()
        frame["grade"] = frame.groupby("scenario_id").survey_share.transform(
            lambda values: rankdata(values, method="dense") - 1).astype(int)
        maximum = max(1, int(frame.grade.max()))
        model = LGBMRanker(objective="lambdarank", n_estimators=100, learning_rate=.05, reg_lambda=1.,
            label_gain=list(range(maximum + 1)), n_jobs=1, verbosity=-1, random_state=seed, **params)
        model.fit(frame[FEATURES], frame.grade, group=frame.groupby("scenario_id", sort=False).size().to_numpy())
        return model
    if method == "ridge":
        model = Pipeline([("scale", StandardScaler()), ("model", Ridge(**params))])
    elif method == "random_forest":
        model = RandomForestRegressor(n_estimators=400, max_features=.8, random_state=seed, n_jobs=1, **params)
    elif method == "hist_gradient_boosting":
        model = HistGradientBoostingRegressor(max_iter=300, random_state=seed, **params)
    elif method == "mlp":
        regressor = Pipeline([("scale", StandardScaler()), ("model", MLPRegressor(learning_rate_init=.003,
            max_iter=2000, early_stopping=True, validation_fraction=.15, n_iter_no_change=50,
            random_state=seed, **params))])
        model = TransformedTargetRegressor(regressor=regressor, transformer=StandardScaler())
    elif method == "pairwise_ltr":
        model = Pipeline([("scale", StandardScaler()), ("model", LogisticRegression(
            max_iter=3000, solver="lbfgs", random_state=seed, **params))])
    else:
        raise ValueError(method)
    if method == "pairwise_ltr":
        features, labels = [], []
        for _, group in frame.groupby("scenario_id", sort=False):
            x, y = group[FEATURES].to_numpy(float), group.survey_share.to_numpy(float)
            for i in range(len(group)):
                for j in range(i + 1, len(group)):
                    if abs(y[i] - y[j]) <= 1e-12:
                        continue
                    features.extend([x[i] - x[j], x[j] - x[i]])
                    labels.extend([int(y[i] > y[j]), int(y[j] > y[i])])
        features, labels = np.asarray(features), np.asarray(labels)
    else:
        features, labels = frame[FEATURES].to_numpy(float), frame.survey_share.to_numpy(float)
    with warnings.catch_warnings(), threadpool_limits(limits=1):
        warnings.simplefilter("ignore", ConvergenceWarning)
        model.fit(features, labels)
    return model


def predict(model, method, frame):
    if method == "lambdamart":
        return model.predict(frame[FEATURES])
    if method == "pairwise_ltr":
        return model.decision_function(frame[FEATURES].to_numpy(float))
    return model.predict(frame[FEATURES].to_numpy(float))


def model_job(task):
    repeat, fold = task
    path = OUTPUT / "model_folds" / f"repeat_{repeat:02d}_fold_{fold}.csv"
    if path.exists():
        return task
    train, test, archive = fold_data(repeat, fold)
    seed = 20261021 + repeat * 1000 + fold * 100
    metadata = train[["geometry_group", "grid_size"]].drop_duplicates().sort_values("geometry_group")
    inner = list(StratifiedKFold(3, shuffle=True, random_state=seed + 1).split(metadata, metadata.grid_size))
    models, selections, rows = {}, [], []
    for method in LEARNERS:
        trials = []
        for index, params in enumerate(estimator_grid()[method]):
            evaluations = []
            for inner_fold, (tr, va) in enumerate(inner):
                fit = train[train.geometry_group.isin(metadata.iloc[tr].geometry_group)]
                val = train[train.geometry_group.isin(metadata.iloc[va].geometry_group)]
                model = fit_model(method, fit, params, seed + 10 + inner_fold)
                evaluations.append(station_metrics(val, predict(model, method, val)))
            result = pd.concat(evaluations, ignore_index=True)
            trials.append(dict(index=index, params=params, ndcg=float(result.ndcg_at_3.mean()),
                               regret=float(result.choice_regret.mean())))
        best = min(trials, key=lambda row: (-row["ndcg"], row["regret"], row["index"]))
        model = fit_model(method, train, best["params"], seed + 50)
        models[method] = model
        selections.append(dict(method=method, selected=best, trials=trials))
        result = station_metrics(test, predict(model, method, test))
        result["method_key"] = method
        rows.append(result)
    result = pd.concat(rows, ignore_index=True)
    result["repeat"], result["outer_fold"] = repeat, fold
    result.to_csv(path, index=False)
    joblib.dump(dict(models=models, features=FEATURES), path.with_suffix(".joblib"), compress=3)
    dump(path.with_suffix(".json"), dict(train_groups=archive["train_groups"], test_groups=archive["test_groups"],
                                       selection=selections))
    return task


def summarize(rows, metrics=("ndcg_at_3", "top1_accuracy", "choice_regret", "weighted_pairwise_accuracy", "original_top1_accuracy")):
    grouped = rows.groupby(["method_key", "geometry_group"])[list(metrics)].mean()
    ours = grouped.loc["ours"].sort_index()
    draws = np.random.default_rng(SEED).integers(0, len(ours), size=(20000, len(ours)))
    summaries, pairs = [], []
    for method in rows.method_key.unique():
        local = grouped.loc[method].reindex(ours.index)
        for metric in metrics:
            values = local[metric].to_numpy(float)
            low, high = np.quantile(values[draws].mean(axis=1), [.025, .975])
            summaries.append(dict(method_key=method, method=LABELS.get(method, method), metric=metric,
                                  mean=float(values.mean()), ci_low=low, ci_high=high, independent_clusters=len(ours)))
            if method == "ours":
                continue
            difference = ours[metric].to_numpy(float) - values
            low, high = np.quantile(difference[draws].mean(axis=1), [.025, .975])
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                p = 1. if np.allclose(difference, 0) else float(wilcoxon(difference, method="approx").pvalue)
            pairs.append(dict(method_key=method, metric=metric, ours_minus_comparator=float(difference.mean()),
                              ci_low=low, ci_high=high, wilcoxon_p=p))
    paired = pd.DataFrame(pairs)
    paired["holm_p"] = paired.groupby("metric").wilcoxon_p.transform(
        lambda values: multipletests(values.to_numpy(), method="holm")[1])
    return pd.DataFrame(summaries), paired


def plot(summary, paired, methods, name, absolute=False):
    plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans", "pdf.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(7.16, max(2.1, .205 * len(methods) + .85)), sharey=True)
    for axis, metric in zip(axes, ["ndcg_at_3", "top1_accuracy"]):
        values = summary[summary.metric.eq(metric)].set_index("method_key")
        effects = paired[paired.metric.eq(metric)].set_index("method_key")
        bounds = []
        for y, method in enumerate(methods):
            if absolute:
                point, low, high = values.loc[method, ["mean", "ci_low", "ci_high"]]
            elif method == "ours":
                point = low = high = 0.
            else:
                point, low, high = effects.loc[method, ["ours_minus_comparator", "ci_low", "ci_high"]]
            color = "#B77C77" if method == "ours" else "#87A6B7" if method in LEARNERS else "#969CA2"
            if method == "ours":
                axis.axhspan(y - .42, y + .42, color="#F4EAE7")
            axis.errorbar(point, y, xerr=[[max(0, point - low)], [max(0, high - point)]], fmt="o",
                          color=color, markersize=3.1, elinewidth=.75, capsize=1.5)
            axis.text(1.03, y, f"{values.loc[method, 'mean']:.3f}",
                      transform=axis.get_yaxis_transform(), va="center", fontsize=7)
            bounds.extend([low, high])
        if not absolute:
            axis.axvline(0, color="#91979B", lw=.65, ls="--")
            bounds.append(0.)
        span = max(max(bounds) - min(bounds), .01)
        axis.set_xlim(min(bounds) - .05 * span, max(bounds) + .06 * span)
        axis.grid(axis="x", alpha=.17, lw=.5)
        axis.text(1.03, 1.035, "Mean", transform=axis.transAxes, fontsize=7)
        axis.set_xlabel(("" if absolute else "Ours gain in ") +
                        ("NDCG@3" if metric == "ndcg_at_3" else "Top-1"))
    axes[0].set_yticks(range(len(methods)), [LABELS.get(key, key) for key in methods])
    axes[0].invert_yaxis()
    fig.subplots_adjust(left=.22, right=.915, bottom=.20, top=.90, wspace=.64)
    for ext in ["pdf", "png"]:
        fig.savefig(OUTPUT / "figures" / f"{name}.{ext}", dpi=350, bbox_inches="tight")
    plt.close(fig)


def result_table(summary, methods):
    table = summary.pivot(index="method_key", columns="metric", values="mean").loc[methods, ["ndcg_at_3", "top1_accuracy"]]
    table.index = [LABELS.get(key, key) for key in table.index]
    return table.rename(columns={"ndcg_at_3": "NDCG@3", "top1_accuracy": "Top-1"}).to_markdown(floatfmt=".4f")


def write_report(frame, results, summary, paired):
    main = ["ours", *LEARNERS, "equal_weights", "random"]
    ablations = ["ours", "strict_without_t1", "without_t2", "without_t3",
                 "strict_retuned_without_t1", "retuned_without_t2", "retuned_without_t3",
                 "strict_free_without_t1", "free_without_t2", "free_without_t3",
                 "t1_only", "strict_t2_only", "strict_t3_only"]
    paths = ["ours", *CONTROLS]
    plot(summary, paired, main, "station_policy_comparison")
    plot(summary, paired, ablations, "station_term_ablation")
    plot(summary, paired, paths, "station_path_comparison", absolute=True)
    means = summary.pivot(index="method_key", columns="metric", values="mean")
    weights = Counter()
    for path in (OUTPUT / "formula_folds").glob("*.json"):
        weights[str(tuple(json.loads(path.read_text())["weights"]["ours"]))] += 1
    frozen = station_search(frame, weight_grid())
    dump(OUTPUT / "weights.json", dict(outer_fold_counts=dict(weights), all_data_deployment_weights=frozen.tolist(),
        all_data_weights_not_used_for_out_of_fold_predictions=True, eta_P=1, grid_step=.05))
    primary = means.loc["ours"]
    entry = means.loc["entry_path_control"]
    best_learner = max(LEARNERS, key=lambda method: means.loc[method, "ndcg_at_3"])
    nontrivial, _ = summarize(results[results.candidate_count.gt(1)], ("ndcg_at_3", "top1_accuracy"))
    nontrivial.to_csv(OUTPUT / "nontrivial_summary.csv", index=False)
    coverage = pd.read_csv(OUTPUT / "candidate_coverage.csv")
    difference = paired[paired.method_key.eq("entry_path_control") & paired.metric.isin(["ndcg_at_3", "top1_accuracy"])]
    report = fr'''# 按钮起点站位模型实验

第一项改为按钮到候选站位的避障最短网格路径，第二项和第三项不变。使用原38个布局、76个问卷场景和同一10次5折分组划分，外层测试布局不参与权重或模型超参数选择。排队任务和论文未修改。

## 主要结果

按钮路径Ours的NDCG@3为{primary.ndcg_at_3:.4f}，Top-1为{primary.top1_accuracy:.2%}；同一候选集上重新训练的入口路径对照为{entry.ndcg_at_3:.4f}和{entry.top1_accuracy:.2%}，差值分别为{primary.ndcg_at_3 - entry.ndcg_at_3:+.4f}和{(primary.top1_accuracy - entry.top1_accuracy) * 100:+.2f}个百分点。

相对旧经按钮路径，Ours的NDCG@3差值为{primary.ndcg_at_3-means.loc['via_button_control','ndcg_at_3']:+.4f}，Top-1差值为{(primary.top1_accuracy-means.loc['via_button_control','top1_accuracy'])*100:+.2f}个百分点；不能只凭排序均值提高就宣称首选准确率提高。排序均值最高的学习基线{LABELS[best_learner]}为{means.loc[best_learner,'ndcg_at_3']:.4f}、Top-1为{means.loc[best_learner,'top1_accuracy']:.2%}。模型间差异与不确定性见配对表，不将不显著解释为已经证明等效。

## 模型定义

$$\phi_1^P(c)=\frac{{d_{{\mathrm{{path}}}}(p_{{\mathrm{{button}}}},p_c)}}{{\max_{{j\in\mathcal C_P}}d_{{\mathrm{{path}}}}(p_{{\mathrm{{button}}}},p_j)}}.$$

$$\phi_2^P(c)=\frac{{d_0}}{{d_{{\mathrm{{near}}}}(c)+d_0}},\qquad
\phi_3^P(c)=\frac{{\delta_P(c)+I_P(c)}}{{2}},\qquad
J_P(c)=\sum_{{k=1}}^3 w_k^P\phi_k^P(c).$$

按钮参考点与原问卷的位置编号对应。原问卷坐标为$(x,y)=(n_{{\mathrm{{col}}}}-1,-0.5)$，但仿真的编号显示为987/654/321、横坐标左右镜像，因此同一个按钮在仿真坐标为$(0,-0.5)$格，靠近前排编号$n_{{\mathrm{{col}}}}$的位置。已逐候选确认镜像后的按钮欧氏距离加门到按钮常数，与旧数据中的路径字段一致。不能将原问卷的右端坐标直接代入镜像后的仿真坐标。

按钮虚拟节点连接最近的空闲前排格，连接边取欧氏长度，舱内采用单位边长的四邻接图，占用格不可穿越。这里没有包含“门到按钮”距离。若按钮前格被占用，起点会投影到最近空闲前排格；这是一种离散路径近似，不是对机械臂可触及按钮的验证。

最近人距、个人空间尺度$d_0=1.2$ m、网格边长0.8 m、角点距离和中央流线定义均与上次相同。所有模型共享第一项所需的地图路径预处理，学习模型使用7列几何输入，其中原入口路径两列替换为按钮路径及其候选集最大值，其余五列不变。输入不含问卷得票、布局ID、未来人流或调度信息。

## 候选集合和评估协议

上一轮入口可达候选为354个。本次同时要求从入口和按钮参考点可达，得到{len(frame)}个共同候选，仍保留全部76个场景、38个布局。额外改变{int(coverage.removed_candidates.gt(0).sum())}个场景的候选集合。全部对比、路径对照和消融均在这个共同候选集上重新训练和评估，归一化基准和问卷份额也在共同候选集内重算。不能把当前结果与上一轮354候选上的44.74%直接当作只改一个因素的比较。

当前有{int(frame.groupby('scenario_id').size().eq(1).sum())}个单候选场景，末节另报非平凡场景。{int((~coverage.original_optimum_reachable).sum())}个场景的原始问卷最高票选项已不可达；相对原始未过滤问卷最优选项的Ours Top-1为{primary.original_top1_accuracy:.2%}，与可达候选内的{primary.top1_accuracy:.2%}不能混淆。

外层重复10次5折，按布局分组、宫格尺寸尽量分层；同一布局的不同场景不跨训练与测试。完整权重每项至少0.10、和为1，网格步长0.05，内部混合系数固定为1。训练以NDCG@3为主目标，之后按选择regret、加权成对准确率和平衡权重打破平局。候选排名按总代价、当前路径可达性、固定编号，数值保留10位小数。学习模型在外层训练布局内进行3折分组调参，六类模型均重新拟合，没有复用旧模型预测。

NDCG@3评价前三名排序与问卷票数的匹配，Top-1评价首选是否为当前可达候选中的最高票选项，两个指标均越高越好。原始问卷最优选项的一致性另存CSV。先在布局内部平均场景和训练重复，再以38个布局做20000次bootstrap；区间条件于既定训练过程，不包含重新抽样所有受试者的误差。配对Wilcoxon按指标进行Holm校正，不显著不代表等效。该路径选择是在已查看问卷结果后提出的探索性复评，不是新增独立确认集。

## 路径定义对照

{result_table(summary, paths)}

![路径定义对照](figures/station_path_comparison.png)

所有路径版本各自在训练折重新搜索三个外权重。Entry path是入口避障最短路径；Via-button route是旧“门到按钮欧氏距离＋按钮到候选欧氏距离”；Button Euclidean只保留按钮到候选的欧氏距离，用于区分删除固定前段和更改路径度量的影响。不能将旧两段欧氏长度称为避障最短路径。

按钮路径减入口路径的布局配对差值如下。均值差bootstrap区间和Wilcoxon检验针对不同统计量，不能只选择有利的一种报告。

{difference.to_markdown(index=False, floatfmt=".6f")}

## 学习模型对比

{result_table(summary, main)}

![站位策略比较](figures/station_policy_comparison.png)

图中横轴为Ours减对比方法的配对差值，正值表示Ours更好，右侧列出绝对均值。Random为均匀随机排序的解析期望，而不是一次随机选点。

## 完整消融

{result_table(summary, ablations)}

![站位完整消融](figures/station_term_ablation.png)

delete只删项、保留其余权重比例；retuned重新搜索剩余两项、每项至少0.10；free允许剩余项为0。单项三组均保留。上表真正去除T1时，还在训练搜索和测试排名中移除了“按可达性打破平局”，只按总代价和固定编号；否则所谓仅T2或仅T3仍间接使用T1，不能算纯单项。完整模型和保留T1的消融维持原来的可达性平局规则。

为保留与原协议的对照，下面另外列出“只把T1系数置零、但平局仍按可达性”的结果。它们与上表的严格删除不能混为一谈。

{result_table(summary, ['ours','without_t1','retuned_without_t1','free_without_t1','t2_only','t3_only'])}

## 权重和非平凡场景

50个外层训练折的完整权重计数为：{dict(weights)}。全部数据拟合的部署向量为{frozen.tolist()}，没有用于交叉验证测试预测，也不是泛化成绩。

排除单候选场景后的完整对比如下：

{result_table(nontrivial, main)}

## 文件

- [逐折场景结果](out_of_fold_metrics.csv)、[均值和区间](summary.csv)、[配对比较](paired.csv)
- [共同候选覆盖](candidate_coverage.csv)、[公式项](station_terms.csv)、[模型输入](model_inputs.csv)
- [冻结权重与计数](weights.json)、[实验协议](protocol.json)
- [独立脚本](../evaluate_button_origin_station.py)
'''
    if DISTANCE_MODE == "button-euclidean":
        report = report.replace("# 按钮起点站位模型实验", "# 按钮欧氏距离站位模型实验", 1)
        report = report.replace("第一项改为按钮到候选站位的避障最短网格路径，第二项和第三项不变。",
            "正式采用按钮到候选站位的欧氏距离作为第一项，不包含门到按钮常数，不使用避障路径长度；第二项和第三项不变。", 1)
        report = report.replace("按钮路径Ours", "按钮欧氏距离Ours")
        report = report.replace("d_{\\mathrm{path}}", "d_{\\mathrm E}")
        report = report.replace(
            "按钮虚拟节点连接最近的空闲前排格，连接边取欧氏长度，舱内采用单位边长的四邻接图，占用格不可穿越。这里没有包含“门到按钮”距离。若按钮前格被占用，起点会投影到最近空闲前排格；这是一种离散路径近似，不是对机械臂可触及按钮的验证。",
            "第一项直接计算地图上按钮参考点与候选格中心的欧氏距离，不将按钮投影到空闲格，也不计算从按钮绕开乘客的路径。入口避障路径仅用于过滤不可达候选和执行导航，不参与第一项数值。该成本是任务参考点的几何接近代价，不等于实际行驶距离或时间；真实按钮操作可达性需单独验证。")
        report = report.replace("其中原入口路径两列替换为按钮路径及其候选集最大值，", "其中前两列明确为按钮欧氏距离及其候选集最大值，")
        report = report.replace("地图路径预处理", "地图几何与可达性预处理")
        report = report.replace(
            f"上一轮入口可达候选为354个。本次同时要求从入口和按钮参考点可达，得到{len(frame)}个共同候选，仍保留全部76个场景、38个布局。额外改变{int(coverage.removed_candidates.gt(0).sum())}个场景的候选集合。全部对比、路径对照和消融均在这个共同候选集上重新训练和评估，归一化基准和问卷份额也在共同候选集内重算。不能把当前结果与上一轮354候选上的44.74%直接当作只改一个因素的比较。",
            "保留全部354个入口可达候选、76个场景和38个布局，不再要求额外的按钮网格路径可达。上轮按钮路径实验采用344个候选，本次恢复其中因该额外条件被删除的10个位置，恢复候选不等于增加新的问卷场景。此前按钮欧氏对照的83.55%属于344候选协议，不能直接移用；本报告的三种距离版本、学习模型和消融均在同一354候选集上重新训练和评估。")
        report = report.replace(
            "所有路径版本各自在训练折重新搜索三个外权重。Entry path是入口避障最短路径；Via-button route是旧“门到按钮欧氏距离＋按钮到候选欧氏距离”；Button Euclidean只保留按钮到候选的欧氏距离，用于区分删除固定前段和更改路径度量的影响。不能将旧两段欧氏长度称为避障最短路径。",
            "Ours为按钮到候选的直接欧氏距离，Entry path为入口避障最短路径，Via-button route为旧“门到按钮欧氏距离＋按钮到候选欧氏距离”。三者各自在训练折重新搜索三个权重；同一场景内门到按钮虽为常数，但加入常数后再按最大值归一化，会压缩第一项的候选差异。当前正式模型删除了这个常数。")
        report = report.replace("按钮路径减入口路径", "按钮欧氏距离减入口路径")
        report += "\n正式模型定义和实现说明见[MODEL.md](MODEL.md)。\n"
    (OUTPUT / "REPORT.md").write_text(report, encoding="utf-8")
    print(result_table(summary, paths), flush=True)
    print(result_table(summary, main), flush=True)


def run_jobs(function, workers, label):
    tasks = [(repeat, fold) for repeat in range(10) for fold in range(5)]
    with ProcessPoolExecutor(max_workers=workers, initializer=configure_experiment,
                             initargs=(DISTANCE_MODE,)) as pool:
        futures = [pool.submit(function, task) for task in tasks]
        for count, future in enumerate(as_completed(futures), 1):
            repeat, fold = future.result()
            print(f"{label} {count}/50: repeat {repeat + 1}, fold {fold + 1}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=["formula", "models", "report", "all"], default="all")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--distance-mode", choices=["button-path", "button-euclidean"], default="button-euclidean")
    args = parser.parse_args()
    configure_experiment(args.distance_mode)
    for folder in [OUTPUT, OUTPUT / "formula_folds", OUTPUT / "strict_folds", OUTPUT / "model_folds", OUTPUT / "figures"]:
        folder.mkdir(parents=True, exist_ok=True)
    frame = prepare_frame()
    dump(OUTPUT / "protocol.json", dict(station_layouts=38, station_scenes=76,
        entry_reachable_candidates=354, common_reachable_candidates=len(frame),
        outer_repeats=10, outer_folds=5, inner_folds=3, reused_original_fold_groups=True,
        path_origin="button", distance_mode=DISTANCE_MODE,
        button_xy_grid="(0,-0.5) in mirrored simulator coordinates",
        original_survey_button_xy="(cols-1,-0.5)", survey_geometry_verified_against_legacy_distances=True,
        panel_connector="none" if DISTANCE_MODE == "button-euclidean" else "nearest free front-row cell",
        path_metric="Euclidean distance" if DISTANCE_MODE == "button-euclidean" else "four-neighbour shortest grid path",
        extra_button_path_reachability_filter=DISTANCE_MODE == "button-path",
        eta_P=1, full_weight_minimum=.10, grid_step=.05, features=FEATURES,
        primary_weight_objective="NDCG@3", queue_unchanged=True, paper_unchanged=True,
        exploratory_reanalysis=True, common_candidate_controls_refitted=True,
        strict_ablation_removes_access_tie_when_t1_removed=True,
        original_prescribed_tie_ablations_retained_separately=True))
    if args.phase in ["formula", "all"]:
        run_jobs(formula_job, args.workers, "Formula fits")
        rows = pd.concat([pd.read_csv(path) for path in sorted((OUTPUT / "formula_folds").glob("*.csv"))], ignore_index=True)
        summary, paired = summarize(rows)
        rows.to_csv(OUTPUT / "formula_out_of_fold_metrics.csv", index=False)
        summary.to_csv(OUTPUT / "formula_summary.csv", index=False)
        paired.to_csv(OUTPUT / "formula_paired.csv", index=False)
        print(result_table(summary, ["ours", *CONTROLS]), flush=True)
        run_jobs(strict_formula_job, args.workers, "Strict ablations")
    if args.phase in ["models", "all"]:
        run_jobs(model_job, args.workers, "Learning fits")
    if args.phase in ["report", "all"]:
        files = [*sorted((OUTPUT / "formula_folds").glob("*.csv")),
                 *sorted((OUTPUT / "strict_folds").glob("*.csv")),
                 *sorted((OUTPUT / "model_folds").glob("*.csv"))]
        if len(files) != 150:
            raise ValueError("Expected 50 formula, 50 strict-ablation, and 50 learning fold outputs")
        rows = pd.concat([pd.read_csv(path) for path in files], ignore_index=True)
        rows.to_csv(OUTPUT / "out_of_fold_metrics.csv", index=False)
        summary, paired = summarize(rows)
        summary.to_csv(OUTPUT / "summary.csv", index=False)
        paired.to_csv(OUTPUT / "paired.csv", index=False)
        write_report(frame, rows, summary, paired)


if __name__ == "__main__":
    main()
