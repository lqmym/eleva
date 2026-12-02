#!/usr/bin/env python3
"""Current-observation paper assets, frozen transfer and nested data fractions.

Reads physical outcome banks and fitted models; never edits old experiments or
the user's existing LaTeX project. No experiment-driver imports are needed.
"""
from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from decimal import Decimal, ROUND_HALF_UP
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
import warnings

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/evaluation"
QUEUE = ROOT / "results/queue"
STATION = ROOT / "results/station"
sys.path.insert(0, str(ROOT / "vendor"))
import joblib
import lightgbm
from lightgbm import LGBMRanker
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, Circle
import numpy as np
import pandas as pd
from scipy.stats import rankdata, t as student_t, wilcoxon
import sklearn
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

SEED, CASE_SEED = 20261104, 20261023
FEATURES = ["current_floor", "target_floor", "door_distance_m", "visible_queue_count",
            "elevator_floor", "elevator_direction"]
TERMS = ["move_cost", "social_cost", "context_cost"]
LEARNERS = ["ridge", "random_forest", "hist_gradient_boosting", "mlp", "pairwise_ltr", "lambdamart"]
TRAINABLE = ["ours", *LEARNERS]
TARGETS = ["K1", "K2", "O1", "M1", "M2"]
LABELS = {"ours": "Ours", "ridge": "Ridge", "random_forest": "RF",
          "hist_gradient_boosting": "GBDT", "mlp": "MLP", "pairwise_ltr": "Linear LTR",
          "lambdamart": "LambdaMART", "equal_weights": "Equal weights", "minimax": "Minimax",
          "nearest_car": "Nearest car", "random_50": "Random", "random": "Random", "oracle": "Oracle",
          "entry_path_control": "Entry path", "via_button_control": "Via-button route"}
for i in range(1, 4):
    LABELS[f"without_t{i}"] = f"No T{i}, delete"
    LABELS[f"retuned_without_t{i}"] = f"No T{i}, refit"
    LABELS[f"free_without_t{i}"] = f"No T{i}, free"
    LABELS[f"t{i}_only"] = f"T{i} only"
LABELS.update({"strict_without_t1": "No T1, delete", "strict_retuned_without_t1": "No T1, refit",
    "strict_free_without_t1": "No T1, free", "strict_t2_only": "T2 only", "strict_t3_only": "T3 only"})
MAIN_Q = ["ours", *LEARNERS, "t1_only", "t2_only", "t3_only", "nearest_car", "minimax", "equal_weights", "random_50", "oracle"]
MAIN_P = ["ours", *LEARNERS, "equal_weights", "random"]
ABLATIONS = ["ours", "strict_without_t1", "without_t2", "without_t3",
    "strict_retuned_without_t1", "retuned_without_t2", "retuned_without_t3",
    "strict_free_without_t1", "free_without_t2", "free_without_t3", "t1_only", "strict_t2_only", "strict_t3_only"]
PALETTE = ["#B77C77", "#86A6B9", "#94B3A4", "#B2A4C0", "#C6B386", "#99B9C0", "#BBA2AE"]


def dump(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2,
        default=lambda x: x.item() if isinstance(x, np.generic) else str(x)), encoding="utf-8")


def seed(*parts):
    # Reproduce archived RNG keys, not a file-content hash audit.
    return int.from_bytes(hashlib.sha256(":".join(map(str, parts)).encode()).digest()[:8], "little") % (2**63 - 1)


def weight_grid(missing=None, free=False):
    if missing is None:
        return np.asarray([(i/20, j/20, (20-i-j)/20) for i in range(2, 17)
                           for j in range(2, 19-i) if 20-i-j >= 2])
    result = []
    for i in range(0 if free else 2, 21 if free else 19):
        weights = np.zeros(3)
        weights[[j for j in range(3) if j != missing]] = [i/20, 1-i/20]
        result.append(weights)
    return np.asarray(result)


def selected(frame, scores, access_tie=True):
    count = int(frame.elevator_count.iloc[0]) if "elevator_count" in frame else 3
    costs = -np.round(np.asarray(scores).reshape(-1, count), 10)
    ids = frame.candidate_elevator.to_numpy(int).reshape(-1, count)
    access = np.round(frame.move_cost.to_numpy(float).reshape(-1, count), 10) if access_tie else np.zeros_like(costs)
    choices = np.lexsort((ids, access, costs), axis=1)[:, 0]
    return frame.iloc[np.arange(len(choices))*count + choices].copy()


def search_weights(frame, weights, access_tie=True):
    costs = np.round(np.einsum("nck,wk->nwc", frame[TERMS].to_numpy(float).reshape(-1, 3, 3), weights), 10)
    ids = np.broadcast_to(frame.candidate_elevator.to_numpy(int).reshape(-1, 1, 3), costs.shape)
    access = (np.broadcast_to(np.round(frame.move_cost.to_numpy(float).reshape(-1, 1, 3), 10), costs.shape)
              if access_tie else np.zeros_like(costs))
    choices = np.lexsort((ids, access, costs), axis=2)[:, :, 0]
    indices = np.arange(len(choices))[:, None]
    trip = frame.realized_total_trip_time.to_numpy(float).reshape(-1, 3)[indices, choices].mean(axis=0)
    exposure = frame.realized_social_exposure.to_numpy(float).reshape(-1, 3)[indices, choices].mean(axis=0)
    best = min(range(len(weights)), key=lambda i: (round(trip[i], 10), round(exposure[i], 10),
                ((weights[i]-1/3)**2).sum(), tuple(weights[i])))
    return weights[best]


def reconstruct_bank():
    bank = pd.read_csv(ROOT / "data/queue/counterfactual_bank.csv")
    bank = bank[bank.split.eq("test") & bank.profile.isin(["K1", "K2", "O1", "M1", "M2", "M3"])].copy()
    count = bank.elevator_count.to_numpy(int)
    spacing = bank.door_spacing.to_numpy(float)
    center = (count-1)/2
    door_x = (bank.candidate_elevator.to_numpy(int)-center)*spacing
    observation_x = np.where(count >= 3, (1.5-center)*spacing, 0.)
    bank["door_distance_m"] = np.hypot(observation_x-door_x, 3.)
    bank["current_floor"] = bank.origin_floor.astype(int)
    bank["target_floor"] = bank.destination_floor.astype(int)
    bank["visible_queue_count"] = bank.visible_queue_length.astype(int)
    bank["elevator_floor"] = (1 + 11*bank.car_floor_rank_norm).round().astype(int)
    bank["elevator_direction"] = bank.car_direction.astype(int)
    for old, new in zip(["formula_movement_cost", "formula_occupancy_cost", "formula_context_cost"], TERMS):
        bank[new] = bank[old]
    bank = bank.sort_values(["profile", "elevator_count", "scenario_id", "candidate_elevator"]).reset_index(drop=True)
    current = pd.read_csv(QUEUE / "queue_counterfactual_bank.csv")
    check = bank[bank.profile.eq("M3") & bank.elevator_count.eq(3)].merge(
        current[current.split.eq("test")], on=["scenario_id", "candidate_elevator"], suffixes=("_derived", "_current"))
    for column in [*FEATURES, *TERMS, "realized_total_trip_time", "realized_social_exposure"]:
        if not np.allclose(check[column+"_derived"], check[column+"_current"], atol=1e-9):
            raise ValueError("Archived observable reconstruction disagrees: " + column)
    bank[["scenario_id", "profile", "elevator_count", "door_spacing", "candidate_elevator", *FEATURES, *TERMS,
          "realized_total_trip_time", "realized_social_exposure"]].to_csv(OUT / "analysis/transfer_input_bank.csv", index=False)
    return bank


def record(frame, method, repeat, scope, fraction=1.):
    out = frame[["scenario_id", "matched_case", "candidate_elevator"]].copy()
    for column in ["profile", "elevator_count", "door_spacing"]:
        out[column] = frame[column].to_numpy() if column in frame else ("M3" if column == "profile" else 3 if column == "elevator_count" else 3.0226)
    out["method_key"], out["repeat"], out["scope"], out["fraction"] = method, repeat, scope, fraction
    out["trip_time"] = frame.realized_total_trip_time.to_numpy(float)
    out["social_exposure"] = frame.realized_social_exposure.to_numpy(float)
    return out


def predict(model, method, frame):
    if method == "lambdamart":
        return model.predict(frame[FEATURES])
    if method == "pairwise_ltr":
        return model.decision_function(frame[FEATURES].to_numpy(float))
    return -model.predict(frame[FEATURES].to_numpy(float))


def fit_model(method, frame, repeat, params=None):
    params = params or {}
    old_keys = {"ridge": "ridge_observable", "random_forest": "rf_observable",
                "hist_gradient_boosting": "gradient_boosting_observable", "mlp": "mlp_observable",
                "pairwise_ltr": "pairwise_ltr_observable"}
    random_state = int(seed(CASE_SEED, "model", repeat, old_keys.get(method, method)) % (2**32-1))
    if method == "lambdamart":
        ordered = frame.sort_values("scenario_id").copy()
        ordered["grade"] = ordered.groupby("scenario_id").realized_total_trip_time.transform(
            lambda v: rankdata(-v, method="dense")-1).astype(int)
        maximum = max(1, int(ordered.grade.max()))
        model = LGBMRanker(objective="lambdarank", n_estimators=100, learning_rate=.05, reg_lambda=1.,
            label_gain=list(range(maximum+1)), n_jobs=1, verbosity=-1, random_state=SEED+repeat*100+50, **params)
        model.fit(ordered[FEATURES], ordered.grade, group=ordered.groupby("scenario_id", sort=False).size().to_numpy())
        return model
    if method == "ridge":
        model = Pipeline([("scale", StandardScaler()), ("model", Ridge(alpha=.01))])
    elif method == "random_forest":
        model = RandomForestRegressor(n_estimators=300, max_depth=5, min_samples_leaf=3,
            max_features=.8, n_jobs=1, random_state=random_state)
    elif method == "hist_gradient_boosting":
        model = HistGradientBoostingRegressor(max_iter=300, learning_rate=.03,
            max_leaf_nodes=15, l2_regularization=0., random_state=random_state)
    elif method == "mlp":
        regressor = Pipeline([("scale", StandardScaler()), ("model", MLPRegressor(hidden_layer_sizes=(32,16),
            alpha=.01, learning_rate_init=.003, max_iter=2000, early_stopping=True,
            validation_fraction=.15, n_iter_no_change=50, random_state=random_state))])
        model = TransformedTargetRegressor(regressor=regressor, transformer=StandardScaler())
    elif method == "pairwise_ltr":
        model = Pipeline([("scale", StandardScaler()), ("model", LogisticRegression(C=10.,
            max_iter=3000, solver="lbfgs", random_state=random_state))])
    else:
        raise ValueError(method)
    if method == "pairwise_ltr":
        xs, ys = [], []
        for _, group in frame.groupby("scenario_id", sort=False):
            values = group[FEATURES].to_numpy(float)
            labels = group.realized_total_trip_time.to_numpy(float)
            for i in range(len(group)):
                for j in range(i+1, len(group)):
                    if abs(labels[i]-labels[j]) < 1e-12:
                        continue
                    better = int(labels[i] < labels[j])
                    xs.extend([values[i]-values[j], values[j]-values[i]])
                    ys.extend([better, 1-better])
        xs, ys = np.asarray(xs), np.asarray(ys)
    else:
        xs, ys = frame[FEATURES].to_numpy(float), frame.realized_total_trip_time.to_numpy(float)
    with warnings.catch_warnings(), threadpool_limits(limits=1):
        warnings.simplefilter("ignore", ConvergenceWarning)
        model.fit(xs, ys)
    return model


def tune_lambda(frame, repeat):
    metadata = frame.drop_duplicates("scenario_id")
    strata = metadata.load_level + "_" + metadata.robot_direction.astype(str)
    # At 12 scenes rare load-direction cells can contain only one case.
    # Preserve direction stratification when joint strata cannot support 3 folds.
    if strata.value_counts().min() < 3:
        strata = metadata.robot_direction.astype(str)
    splits = list(StratifiedKFold(3, shuffle=True, random_state=SEED+repeat).split(metadata, strata))
    grid = [dict(num_leaves=3, min_child_samples=5), dict(num_leaves=7, min_child_samples=5),
            dict(num_leaves=7, min_child_samples=10)]
    trials = []
    for index, params in enumerate(grid):
        rows = []
        for tr, va in splits:
            fit = frame[frame.scenario_id.isin(metadata.iloc[tr].scenario_id)]
            val = frame[frame.scenario_id.isin(metadata.iloc[va].scenario_id)].sort_values(["scenario_id", "candidate_elevator"])
            model = fit_model("lambdamart", fit, repeat, params)
            rows.append(selected(val, predict(model, "lambdamart", val)))
        scores = pd.concat(rows, ignore_index=True)
        trials.append(dict(index=index, params=params, mean_time=float(scores.realized_total_trip_time.mean()),
                           mean_exposure=float(scores.realized_social_exposure.mean())))
    best = min(trials, key=lambda row: (row["mean_time"], row["mean_exposure"], row["index"]))
    return fit_model("lambdamart", frame, repeat, best["params"]), trials


def strict_weights(training, fitted):
    return {"strict_without_t1": fitted["without_t1"],
        "strict_retuned_without_t1": search_weights(training, weight_grid(0), False),
        "strict_free_without_t1": search_weights(training, weight_grid(0, True), False),
        "strict_t2_only": np.array([0., 1., 0.]), "strict_t3_only": np.array([0., 0., 1.])}


def evaluate_repeat(repeat):
    checkpoint = OUT / "analysis/repeats" / f"repeat_{repeat:02d}.csv.gz"
    if checkpoint.exists():
        return repeat
    physical = pd.read_csv(QUEUE / "queue_counterfactual_bank.csv")
    bundle = joblib.load(QUEUE / "queue_models" / f"repeat_{repeat:02d}.joblib")
    training = physical[physical.split.eq("training_pool") & physical.matched_case.isin(bundle["training_matched_cases"])].copy()
    training = training.sort_values(["scenario_id", "candidate_elevator"]).reset_index(drop=True)
    strict = strict_weights(training, bundle["weights"])
    bank = pd.read_csv(OUT / "analysis/transfer_input_bank.csv")
    # Add metadata not used as predictors; required for result grouping only.
    metadata = pd.read_csv(ROOT / "data/queue/counterfactual_bank.csv",
        usecols=["scenario_id", "candidate_elevator", "matched_case", "load_level", "robot_direction", "split"])
    bank = bank.merge(metadata, on=["scenario_id", "candidate_elevator"], validate="one_to_one")
    parts = []
    for (profile, count), frame in bank.groupby(["profile", "elevator_count"], sort=False):
        frame = frame.sort_values(["scenario_id", "candidate_elevator"]).reset_index(drop=True)
        scope = "same_layout" if profile == "M3" and count == 3 else "spacing_transfer" if count == 3 else "different_count"
        if scope == "spacing_transfer" and profile not in TARGETS:
            continue
        scores = {key: -frame[TERMS].to_numpy(float) @ weight for key, weight in bundle["weights"].items()}
        scores.update({key: -frame[TERMS].to_numpy(float) @ weight for key, weight in strict.items()})
        scores.update(minimax=-frame[TERMS].max(axis=1).to_numpy(),
            nearest_car=-abs(frame.elevator_floor-frame.current_floor).to_numpy(),
            oracle=-frame.realized_total_trip_time.to_numpy())
        scores.update({key: predict(model, key, frame) for key, model in bundle["models"].items()})
        for method, score in scores.items():
            parts.append(record(selected(frame, score, not method.startswith("strict_")), method, repeat, scope))
        random = []
        for _, group in frame.groupby("scenario_id", sort=False):
            case = int(group.matched_case.iloc[0])
            indices = [int(np.random.default_rng(seed(CASE_SEED, "random", repeat, case, k)).integers(0, count)) for k in range(50)]
            row = group.iloc[0].copy()
            for metric in ["realized_total_trip_time", "realized_social_exposure"]:
                row[metric] = group.iloc[indices][metric].mean()
            row["candidate_elevator"] = -1
            random.append(row)
        parts.append(record(pd.DataFrame(random), "random_50", repeat, scope))
    assignment = pd.read_csv(ROOT / "data/splits/queue/fractions" / f"repeat_{repeat:02d}.csv")
    for fraction in [.10, .20, .50]:
        ids = assignment[assignment.fraction.eq(fraction)].matched_case.unique()
        if len(ids) != round(120*fraction) or not set(ids).issubset(training.matched_case):
            raise ValueError("Nested subset does not match the original training subset")
        fit = training[training.matched_case.isin(ids)].copy().reset_index(drop=True)
        path = OUT / "models" / f"fraction_{fraction:.2f}_repeat_{repeat:02d}.joblib"
        if path.exists():
            local = joblib.load(path)
        else:
            weights = search_weights(fit, weight_grid())
            models = {key: fit_model(key, fit, repeat) for key in LEARNERS if key != "lambdamart"}
            models["lambdamart"], trials = tune_lambda(fit, repeat)
            local = dict(weights=weights, models=models, features=FEATURES, training_matched_cases=ids.tolist(),
                         lambdamart_trials=trials)
            joblib.dump(local, path, compress=3)
        for (profile, count), frame in bank.groupby(["profile", "elevator_count"], sort=False):
            if count != 3 or profile not in ["M3", *TARGETS]:
                continue
            frame = frame.sort_values(["scenario_id", "candidate_elevator"]).reset_index(drop=True)
            scope = "same_layout" if profile == "M3" else "spacing_transfer"
            scores = {"ours": -frame[TERMS].to_numpy(float) @ local["weights"]}
            scores.update({key: predict(model, key, frame) for key, model in local["models"].items()})
            for method, score in scores.items():
                parts.append(record(selected(frame, score), method, repeat, scope, fraction))
    pd.concat(parts, ignore_index=True).to_csv(checkpoint, index=False)
    dump(OUT / "analysis/repeats" / f"repeat_{repeat:02d}.json",
        dict(strict_weights={key: np.asarray(value).tolist() for key, value in strict.items()},
             full_training_cases=bundle["training_matched_cases"], original_subset_assignments_reused=True))
    return repeat


def stats(rows, metrics, cluster, stratify_count=False):
    grouped = rows.groupby(["method_key", cluster])[metrics].mean()
    ours = grouped.loc["ours"].sort_index()
    rng = np.random.default_rng(SEED)
    if stratify_count:
        counts = rows.groupby(cluster).elevator_count.first().reindex(ours.index)
        draws = np.concatenate([rng.choice(np.flatnonzero(counts.to_numpy() == count),
            size=(20000, int((counts == count).sum()))) for count in sorted(counts.unique())], axis=1)
    else:
        draws = rng.integers(0, len(ours), size=(20000, len(ours)))
    summary, pairs = [], []
    for method in rows.method_key.unique():
        local = grouped.loc[method].reindex(ours.index)
        for metric in metrics:
            values = local[metric].to_numpy(float)
            low, high = np.quantile(values[draws].mean(axis=1), [.025, .975])
            summary.append(dict(method_key=method, metric=metric, mean=float(values.mean()), ci_low=low, ci_high=high,
                                independent_clusters=len(ours)))
            if method == "ours":
                continue
            difference = ours[metric].to_numpy(float)-values
            low, high = np.quantile(difference[draws].mean(axis=1), [.025, .975])
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                p = 1. if np.allclose(difference, 0) else float(wilcoxon(difference, method="approx").pvalue)
            pairs.append(dict(method_key=method, metric=metric, ours_minus_comparator=float(difference.mean()),
                              ci_low=low, ci_high=high, wilcoxon_p=p))
    pairs = pd.DataFrame(pairs)
    pairs["holm_p"] = pairs.groupby("metric").wilcoxon_p.transform(lambda values: multipletests(values, method="holm")[1])
    return pd.DataFrame(summary), pairs


def collect():
    parts = []
    pitches = {"K1":1.8, "K2":1.95, "O1":2.25, "M1":2.3876, "M2":2.6924, "M3":3.0226}
    for r in range(10):
        path = OUT / "analysis/repeats" / f"repeat_{r:02d}.csv.gz"
        local = pd.read_csv(path)
        mapped = local.profile.map(pitches)
        if not np.allclose(local.door_spacing, mapped):
            local["door_spacing"] = mapped
            local.to_csv(path, index=False)
        parts.append(local)
    rows = pd.concat(parts, ignore_index=True)
    # Geometry is metadata, never an additional learner input. Normalize it
    # from the documented profile so older partial checkpoints stay readable.
    rows["door_spacing"] = rows.profile.map(pitches)
    rows.to_csv(OUT / "analysis/queue_all_outcomes.csv.gz", index=False)
    current = pd.read_csv(QUEUE / "queue_outcomes.csv")
    main = rows[rows.scope.eq("same_layout") & rows.fraction.eq(1) & rows.method_key.isin(current.method_key)]
    compare = main.merge(current, on=["repeat", "scenario_id", "method_key"], suffixes=("_new", "_current"))
    if len(compare) != len(current) or not np.allclose(compare.trip_time_new, compare.trip_time_current, atol=1e-9):
        raise ValueError("Current source-layout means did not reproduce")
    summaries, pairs = {}, {}
    for scope in ["same_layout", "spacing_transfer", "different_count"]:
        subset = rows[rows.scope.eq(scope) & rows.fraction.eq(1)]
        summaries[scope], pairs[scope] = stats(subset, ["trip_time", "social_exposure"], "matched_case", scope == "different_count")
        summaries[scope].to_csv(OUT / "analysis" / f"{scope}_summary.csv", index=False)
        pairs[scope].to_csv(OUT / "analysis" / f"{scope}_paired.csv", index=False)
    station = pd.read_csv(STATION / "out_of_fold_metrics.csv")
    summaries["station"], pairs["station"] = stats(station,
        ["ndcg_at_3", "top1_accuracy", "original_top1_accuracy"], "geometry_group")
    summaries["station"].to_csv(OUT / "analysis/station_summary.csv", index=False)
    pairs["station"].to_csv(OUT / "analysis/station_paired.csv", index=False)
    curves = []
    for (scope, fraction, method), group in rows[rows.method_key.isin(TRAINABLE) & rows.scope.ne("different_count")].groupby(
            ["scope", "fraction", "method_key"]):
        for metric in ["trip_time", "social_exposure"]:
            repeats = group.groupby("repeat")[metric].mean()
            std = repeats.std(ddof=1)
            half = student_t.ppf(.975, 9)*std/np.sqrt(10)
            curves.append(dict(scope=scope, fraction=fraction, method_key=method, metric=metric,
                mean=float(repeats.mean()), repeat_std=float(std), ci_low=float(repeats.mean()-half),
                ci_high=float(repeats.mean()+half)))
    pd.DataFrame(curves).to_csv(OUT / "analysis/training_fraction_summary.csv", index=False)
    per_layout = rows[rows.fraction.eq(1)].groupby(["scope", "profile", "elevator_count", "door_spacing", "method_key"])[
        ["trip_time", "social_exposure"]].mean().reset_index()
    per_layout.to_csv(OUT / "analysis/per_layout_summary.csv", index=False)
    return summaries, pairs


def benchmark():
    test = pd.read_csv(QUEUE / "queue_counterfactual_bank.csv")
    test = test[test.split.eq("test")].sort_values(["scenario_id", "candidate_elevator"])
    terms = test[TERMS].to_numpy(float).reshape(-1, 3, 3)
    inputs = test[FEATURES].to_numpy(float).reshape(-1, 3, 6)
    access = terms[:, :, 0]
    ids = np.arange(3)
    records = []
    def pick(score, index):
        return int(np.lexsort((ids, np.round(access[index], 10), -np.round(score, 10)))[0])
    with threadpool_limits(limits=1):
        for repeat in range(10):
            fitted = joblib.load(QUEUE / "queue_models" / f"repeat_{repeat:02d}.joblib")
            functions = {"ours": lambda index: pick(-terms[index] @ fitted["weights"]["ours"], index)}
            for method, model in fitted["models"].items():
                if method == "lambdamart":
                    frames = [pd.DataFrame(values, columns=FEATURES) for values in inputs]
                    functions[method] = lambda index, model=model, frames=frames: pick(model.predict(frames[index]), index)
                elif method == "pairwise_ltr":
                    functions[method] = lambda index, model=model: pick(model.decision_function(inputs[index]), index)
                else:
                    functions[method] = lambda index, model=model: pick(-model.predict(inputs[index]), index)
            for function in functions.values():
                for _ in range(5):
                    function(0)
            rng = np.random.default_rng(SEED+repeat)
            for trial in range(60):
                for method in rng.permutation(list(functions)):
                    start = time.perf_counter_ns()
                    functions[method](trial)
                    elapsed = time.perf_counter_ns()-start
                    records.append(dict(repeat=repeat, trial=trial, method_key=method, microseconds=elapsed/1000))
    raw = pd.DataFrame(records)
    raw.to_csv(OUT / "analysis/scoring_latency_raw.csv", index=False)
    summary = raw.groupby("method_key").microseconds.agg(median_us="median",
        p95_us=lambda v: v.quantile(.95), samples="count").reset_index()
    summary.to_csv(OUT / "analysis/scoring_latency_summary.csv", index=False)
    cpu = platform.processor()
    for line in subprocess.check_output(["lscpu"], text=True, env={**os.environ, "LC_ALL": "C"}).splitlines():
        if line.startswith("Model name:"):
            cpu = line.split(":", 1)[1].strip()
    dump(OUT / "analysis/runtime_environment.json", dict(cpu=cpu, python=platform.python_version(),
        numpy=np.__version__, sklearn=sklearn.__version__, lightgbm=lightgbm.__version__, threads=1,
        measured_versions=10, measured_decisions_per_version=60, warmup_per_version=5,
        includes="scoring and deterministic tie-breaking", excludes="perception, feature extraction, loading, planning, control"))


def save(fig, name):
    for ext in ["pdf", "png", "svg"]:
        fig.savefig(OUT / "figures" / f"{name}.{ext}", dpi=350, bbox_inches="tight")
    plt.close(fig)


def forest(summary, paired, methods, name, cabin=False, ablation=False):
    fig, axes = plt.subplots(1, 2, figsize=(7.16, max(2.05, .165*len(methods)+.67)), sharey=True)
    metrics = ["ndcg_at_3", "top1_accuracy"] if cabin else ["trip_time", "social_exposure"]
    for ax, metric in zip(axes, metrics):
        table = summary[summary.metric.eq(metric)].set_index("method_key")
        effects = paired[paired.metric.eq(metric)].set_index("method_key")
        bounds = [0.]
        for y, method in enumerate(methods):
            if method == "ours":
                point = low = high = 0.
                ax.axhspan(y-.43, y+.43, color="#F4EAE7")
            else:
                point, low, high = effects.loc[method, ["ours_minus_comparator", "ci_low", "ci_high"]]
                if not cabin:
                    point, low, high = -point, -high, -low
            color = PALETTE[0] if method == "ours" else "#87A6B7" if method in LEARNERS else "#969CA2"
            ax.errorbar(point, y, xerr=[[max(0, point-low)], [max(0, high-point)]], fmt="o",
                color=color, markersize=3, elinewidth=.72, capsize=1.4)
            mean = table.loc[method, "mean"]
            # Round away from binary accumulation noise at exact half units so
            # the numeric columns match manuscript values (e.g. 62.8375).
            value = Decimal(str(round(float(mean*100 if metric == "top1_accuracy" else mean), 10)))
            precision = Decimal(".01") if metric == "top1_accuracy" else Decimal(".0001") if cabin else Decimal(".001")
            label = str(value.quantize(precision, rounding=ROUND_HALF_UP)) + ("%" if metric == "top1_accuracy" else "")
            ax.text(1.025, y, label, transform=ax.get_yaxis_transform(), va="center", fontsize=6.8)
            bounds.extend([low, high])
        extent = max(max(bounds)-min(bounds), .01)
        ax.set_xlim(min(bounds)-.05*extent, max(bounds)+.06*extent)
        ax.axvline(0, color="#8D9399", lw=.65, ls=(0, (3, 3)))
        ax.text(1.025, 1.04, "Mean", transform=ax.transAxes, fontsize=6.8)
        ax.grid(axis="x", alpha=.17, lw=.5)
        ax.tick_params(axis="y", length=0)
        ax.set_xlabel({"trip_time": r"$\Delta$ task time (s)", "social_exposure": r"$\Delta$ exposure (s)",
                       "ndcg_at_3": "Ours gain in NDCG@3", "top1_accuracy": "Ours gain in Top-1"}[metric])
    labels = [LABELS.get(key, key) for key in methods]
    if not ablation and not cabin:
        labels = [{"t1_only": "Nearest door", "t2_only": "Shortest queue", "t3_only": "Min. context"}.get(key, label)
                  for key, label in zip(methods, labels)]
    axes[0].set_yticks(range(len(methods)), labels)
    axes[0].invert_yaxis()
    fig.subplots_adjust(left=.18 if not ablation else .205, right=.91, top=.91, bottom=.16, wspace=.64)
    save(fig, name)


def training_curve():
    data = pd.read_csv(OUT / "analysis/training_fraction_summary.csv")
    data = data[data.scope.eq("same_layout") & data.metric.eq("trip_time")]
    fig, ax = plt.subplots(figsize=(7.16, 2.3))
    for method, color, marker in zip(TRAINABLE, PALETTE, ["o", "s", "^", "D", "P", "X", "v"]):
        group = data[data.method_key.eq(method)].sort_values("fraction")
        x = group.fraction.to_numpy(float)*100
        ax.plot(x, group["mean"], color=color, lw=.85, marker=marker, markersize=3.2, label=LABELS[method])
        ax.fill_between(x, group.ci_low, group.ci_high, color=color, alpha=.055, lw=0)
    ax.set_xticks([10, 20, 50, 100], ["10%", "20%", "50%", "100%"])
    ax.set_xlabel("Training data fraction")
    ax.set_ylabel("Mean task time (s)")
    ax.grid(axis="y", alpha=.17, lw=.5)
    ax.margins(x=.025, y=.06)
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(.5, 1.30), fontsize=7,
              frameon=False, columnspacing=1.4)
    fig.subplots_adjust(left=.08, right=.985, top=.82, bottom=.21)
    save(fig, "training_data_sensitivity")


def overview():
    fig, ax = plt.subplots(figsize=(7.16, 2.25))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 3.2)
    ax.axis("off")
    def box(x, y, w, h, color, text, size=7.2):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=.045,rounding_size=.07",
            edgecolor="#B8C0C6", facecolor=color, linewidth=.65))
        ax.text(x+w/2, y+h/2, text, ha="center", va="center", fontsize=size, linespacing=1.55)
    box(.05, 1.85, 2.25, 1.12, "#EEF3F6", "Lobby observation\nDoor geometry, queues\nDisplayed floors and arrows\nKnown origin and target")
    box(.05, .15, 2.25, 1.12, "#F6F0EC", "Cabin observation\nButton and cabin geometry\nCurrent passenger positions")
    ax.text(4.55, 3.13, "Shared dimensionless responses", ha="center", fontsize=8)
    box(3.0, 2.15, 3.15, .62, "#EEF3F6", r"T1  Reference proximity   $d/d_{\max}$")
    box(3.0, 1.25, 3.15, .62, "#EFF3EF", r"T2  Occupancy pressure   $\rho/(1+\rho)$")
    box(3.0, .35, 3.15, .62, "#F6F0EC", r"T3  Context conflict   $(\delta+I)/2$")
    box(6.85, .95, 2.95, 1.32, "#F5EFEC", "Stage-specific frozen weights\n" + r"$J_s(c)=\sum_{k=1}^{3}w_k^s\phi_k^s(c)$" + "\n" + r"$c_s^*=\arg\min_c J_s(c)$", 7.3)
    ax.text(8.33, .45, "Choose door, then cabin cell", ha="center", fontsize=7.3)
    for origin in [(2.35, 2.40), (2.35, .71)]:
        ax.plot([origin[0], 2.65], [origin[1], origin[1]], color="#9DA9B2", lw=.8)
    ax.plot([2.65, 2.65], [.66, 2.45], color="#9DA9B2", lw=.8)
    for y in [2.46, 1.56, .66]:
        ax.add_patch(FancyArrowPatch((2.65, y), (2.98, y), arrowstyle="-|>", mutation_scale=7, lw=.8, color="#9DA9B2"))
        ax.plot([6.2, 6.5], [y, y], color="#9DA9B2", lw=.8)
    ax.plot([6.5, 6.5], [.66, 2.46], color="#9DA9B2", lw=.8)
    ax.add_patch(FancyArrowPatch((6.5, 1.56), (6.82, 1.56), arrowstyle="-|>", mutation_scale=7, lw=.8, color="#9DA9B2"))
    fig.subplots_adjust(left=.01, right=.99, top=.97, bottom=.04)
    save(fig, "system_overview")


def geometry():
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.15), gridspec_kw={"width_ratios": [1.25, 1]})
    ax = axes[0]
    pitch = 3.0226
    for index, x in enumerate([-pitch, 0., pitch]):
        ax.add_patch(Rectangle((x-.5, -.08), 1., .16, facecolor="#91AABB", edgecolor="#627E91", lw=.6))
        ax.text(x, .25, f"E{index+1}", ha="center", fontsize=7)
    ax.plot([-pitch-.65, pitch+.65], [0, 0], color="#ADB5BB", lw=.6, zorder=0)
    for left, right in [(-pitch, 0.), (0., pitch)]:
        ax.annotate("", xy=(left, .78), xytext=(right, .78), arrowprops=dict(arrowstyle="<->", lw=.65, color="#69747D"))
        ax.text((left+right)/2, .94, "3.0226 m", ha="center", fontsize=6.8)
    obs = pitch/2
    ax.plot(obs, -3, "*", color=PALETTE[0], markersize=7)
    ax.text(obs-.1, -3.3, "Observation", ha="right", fontsize=7)
    ax.plot([obs, obs], [-3, 0], color="#B5A5A0", lw=.7, ls="--")
    ax.annotate("", xy=(obs+.35, 0), xytext=(obs+.35, -3), arrowprops=dict(arrowstyle="<->", lw=.65, color="#69747D"))
    ax.text(obs+.48, -1.5, "3.0 m", va="center", fontsize=7)
    ax.set_aspect("equal")
    ax.set_xlim(-pitch-.8, pitch+.8)
    ax.set_ylim(-3.6, 1.4)
    ax.axis("off")
    ax.set_title("(a) Lobby observation geometry", loc="left", fontsize=8)
    ax = axes[1]
    ax.add_patch(Rectangle((.5, -.5), 1, 3, facecolor="#F6F0E7", edgecolor="none", zorder=0))
    for row in range(3):
        for col in range(3):
            position = row*3+(3-col)
            ax.add_patch(Rectangle((col-.5, row-.5), 1, 1, fill=False, edgecolor="#B8C0C6", lw=.6))
            if position in [5, 7]:
                ax.add_patch(Circle((col, row), .20, color="#AEB8BF"))
            ax.text(col-.35, row+.27, str(position), fontsize=6.8, color="#525B62")
    ax.plot(0, -.5, "s", color=PALETTE[0], markersize=4)
    ax.text(-.05, -.88, "Button", ha="center", fontsize=6.7)
    ax.plot([.5, 1.5], [-.5, -.5], color="#7895AA", lw=2)
    ax.text(1.45, -.88, "Entry", fontsize=6.7)
    ax.plot([0, 0], [-.5, 2], color=PALETTE[0], lw=.8, ls="--")
    ax.plot(0, 2, "o", mfc="white", mec=PALETTE[0], markersize=5)
    ax.text(.12, 1.3, r"$d_{\mathrm{E}}$", color="#96625E", fontsize=8)
    ax.annotate("", xy=(1, 2.4), xytext=(1, -.25), arrowprops=dict(arrowstyle="->", color="#C1AD8D", lw=.85))
    ax.set_aspect("equal")
    ax.set_xlim(-.65, 2.6)
    ax.set_ylim(-1.05, 2.7)
    ax.axis("off")
    ax.set_title("(b) Cabin reference and flow prior", loc="left", fontsize=8)
    fig.subplots_adjust(left=.02, right=.98, bottom=.08, top=.86, wspace=.25)
    save(fig, "decision_geometry")


def figures(summaries, paired):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5, "axes.labelsize": 7.5,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .65,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "pdf.fonttype": 42, "ps.fonttype": 42})
    forest(summaries["same_layout"], paired["same_layout"], MAIN_Q, "lobby_policy_comparison")
    forest(summaries["same_layout"], paired["same_layout"], ABLATIONS, "lobby_term_ablation", ablation=True)
    forest(summaries["spacing_transfer"], paired["spacing_transfer"], MAIN_Q, "lobby_spacing_transfer")
    forest(summaries["station"], paired["station"], MAIN_P, "cabin_policy_comparison", cabin=True)
    forest(summaries["station"], paired["station"], ABLATIONS, "cabin_term_ablation", cabin=True, ablation=True)
    training_curve()
    overview()
    geometry()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=["analysis", "figures", "all"], default="all")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    for path in [OUT, OUT / "analysis", OUT / "analysis/repeats", OUT / "models", OUT / "figures", OUT / "build"]:
        path.mkdir(parents=True, exist_ok=True)
    if args.phase in ["analysis", "all"]:
        reconstruct_bank()
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for future in as_completed([pool.submit(evaluate_repeat, r) for r in range(10)]):
                print(f"Updated fractions and frozen transfer: repeat {future.result()+1}/10", flush=True)
        summaries, pairs = collect()
        benchmark()
        dump(OUT / "analysis/protocol.json", dict(queue_inputs=FEATURES, station_inputs=json.loads((STATION/"protocol.json").read_text())["features"],
            source="M3", source_pitch=3.0226, queue_training_pool=150, training_per_repeat=120,
            test_conditions=60, repeats=10, fractions=[.1,.2,.5,1.], source_subsets_reused=True,
            spacing_targets=TARGETS, transfer_uses_frozen_current_six_input_models=True,
            bootstrap_resamples=20000, paired_p_adjustment="Holm within metric and evaluation scope",
            lambda_tuning_restricted_to_each_fraction=True, original_results_preserved=True,
            scoring_latency_remeasured=True, strict_ablation_removes_access_ties=True))
    else:
        summaries = {scope: pd.read_csv(OUT/"analysis"/f"{scope}_summary.csv") for scope in ["same_layout", "spacing_transfer", "different_count", "station"]}
        pairs = {scope: pd.read_csv(OUT/"analysis"/f"{scope}_paired.csv") for scope in summaries}
    if args.phase in ["figures", "all"]:
        figures(summaries, pairs)
    for scope, summary in summaries.items():
        print(scope, flush=True)
        print(summary[summary.method_key.isin(TRAINABLE)].pivot(index="method_key", columns="metric", values="mean").to_string(), flush=True)


if __name__ == "__main__":
    main()
