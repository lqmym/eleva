#!/usr/bin/env python3
"""Target-layout adaptation using development traffic, never test-time tuning.

Uses only trip time as a label/objective. No old driver imports or LaTeX edits.
The context-only heuristic is not included in this experiment.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from decimal import Decimal, ROUND_HALF_UP
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import sys
import warnings

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/adaptation"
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

FEATURES = ["current_floor", "target_floor", "door_distance_m", "visible_queue_count",
            "elevator_floor", "elevator_direction"]
TERMS = ["move_cost", "social_cost", "context_cost"]
LEARNERS = ["ridge", "random_forest", "hist_gradient_boosting", "mlp", "pairwise_ltr", "lambdamart"]
TRAINABLE = ["ours", *LEARNERS]
REFERENCES = ["nearest_door", "shortest_queue", "nearest_car", "minimax", "equal_weights", "random_50", "oracle"]
METHODS = [*TRAINABLE, *REFERENCES]
LABELS = dict(zip(METHODS, ["Ours", "Ridge", "RF", "GBDT", "MLP", "Linear LTR", "LambdaMART",
    "Nearest door", "Shortest queue", "Nearest car", "Minimax", "Equal weights", "Random", "Oracle"]))
PROFILES = ["K1", "K2", "O1", "M1", "M2", "M3"]


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2,
        default=lambda x: x.item() if isinstance(x, np.generic) else str(x)), encoding="utf-8")


def number(value):
    return str(Decimal(str(round(float(value), 10))).quantize(Decimal(".001"), rounding=ROUND_HALF_UP))


def seed(*parts):
    return int.from_bytes(hashlib.sha256(":".join(map(str, parts)).encode()).digest()[:8], "little") % (2**63-1)


def load_bank():
    columns = ["scenario_id", "matched_case", "profile", "split", "elevator_count", "door_spacing",
        "candidate_elevator", "origin_floor", "destination_floor", "visible_queue_length", "car_floor_rank_norm",
        "car_direction", "load_level", "traffic_regime", "robot_direction", "realized_total_trip_time", "completed"]
    bank = pd.read_csv(ROOT / "data/queue/counterfactual_bank.csv", usecols=columns)
    bank = bank[bank.split.isin(["validation", "test"]) & bank.elevator_count.isin([2, 4]) & bank.profile.isin(PROFILES)].copy()
    bank["layout"] = bank.profile + "_" + bank.elevator_count.astype(str) + "cars"
    count, pitch = bank.elevator_count.to_numpy(int), bank.door_spacing.to_numpy(float)
    center = (count-1)/2
    door_x = (bank.candidate_elevator.to_numpy(int)-center)*pitch
    observation_x = np.where(count >= 3, (1.5-center)*pitch, 0.)
    bank["current_floor"] = bank.origin_floor.astype(int)
    bank["target_floor"] = bank.destination_floor.astype(int)
    bank["door_distance_m"] = np.hypot(door_x-observation_x, 3.)
    bank["visible_queue_count"] = bank.visible_queue_length.astype(int)
    bank["elevator_floor"] = (1+11*bank.car_floor_rank_norm).round().astype(int)
    bank["elevator_direction"] = bank.car_direction.astype(int)
    bank["move_cost"] = bank.door_distance_m / bank.groupby("scenario_id").door_distance_m.transform("max")
    bank["social_cost"] = bank.visible_queue_count / (bank.visible_queue_count+9.)
    direction = np.sign(bank.target_floor-bank.current_floor)
    compatible = ((bank.current_floor-bank.elevator_floor)*direction >= 0) & (
        bank.elevator_direction.eq(0) | bank.elevator_direction.eq(direction))
    bank["floor_gap"] = abs(bank.elevator_floor-bank.current_floor)
    bank["context_cost"] = (bank.floor_gap/np.maximum(bank.current_floor-1, 12-bank.current_floor) + (~compatible).astype(int))/2
    if not bank.completed.all():
        raise ValueError("Incomplete executions require explicit censoring")
    for layout, frame in bank.groupby("layout"):
        train = frame[frame.split.eq("validation")].matched_case.unique()
        test = frame[frame.split.eq("test")].matched_case.unique()
        if len(train) != 40 or len(test) != 60 or set(train) & set(test):
            raise ValueError("Development/test split mismatch: " + layout)
    return bank.sort_values(["layout", "scenario_id", "candidate_elevator"]).reset_index(drop=True)


def select(frame, score):
    count = int(frame.elevator_count.iloc[0])
    cost = -np.round(np.asarray(score).reshape(-1, count), 10)
    access = np.round(frame.move_cost.to_numpy().reshape(-1, count), 10)
    ids = frame.candidate_elevator.to_numpy().reshape(-1, count)
    position = np.lexsort((ids, access, cost), axis=1)[:, 0]
    return frame.iloc[np.arange(len(position))*count+position].copy()


def search_weights(frame):
    grid = np.asarray([(i/20, j/20, (20-i-j)/20) for i in range(2, 17) for j in range(2, 19-i)])
    count = int(frame.elevator_count.iloc[0])
    terms = frame[TERMS].to_numpy().reshape(-1, count, 3)
    costs = np.round(np.einsum("nck,wk->nwc", terms, grid), 10)
    access = np.broadcast_to(np.round(terms[:, None, :, 0], 10), costs.shape)
    ids = np.broadcast_to(frame.candidate_elevator.to_numpy().reshape(-1, 1, count), costs.shape)
    choices = np.lexsort((ids, access, costs), axis=2)[:, :, 0]
    times = frame.realized_total_trip_time.to_numpy().reshape(-1, count)
    means = times[np.arange(len(times))[:, None], choices].mean(axis=0)
    best = min(range(len(grid)), key=lambda k: (round(means[k], 10), ((grid[k]-1/3)**2).sum(), tuple(grid[k])))
    table = pd.DataFrame(grid, columns=["w1", "w2", "w3"])
    table["development_mean_time"] = means
    table["selected"] = np.arange(len(grid)) == best
    table["tied_development_minimum"] = np.isclose(np.round(means, 10), round(means[best], 10), atol=0, rtol=0)
    return grid[best], table


def fit_model(method, frame, random_state, params=None):
    if method == "lambdamart":
        ordered = frame.sort_values(["scenario_id", "candidate_elevator"]).copy()
        grades = ordered.groupby("scenario_id").realized_total_trip_time.transform(lambda x: rankdata(-x, method="dense")-1).astype(int)
        model = LGBMRanker(objective="lambdarank", n_estimators=100, learning_rate=.05, reg_lambda=1.,
            label_gain=list(range(max(1, int(grades.max()))+1)), n_jobs=1, verbosity=-1,
            random_state=random_state, **(params or {}))
        model.fit(ordered[FEATURES], grades, group=ordered.groupby("scenario_id", sort=False).size().to_numpy())
        return model
    if method == "ridge":
        model = Pipeline([("scale", StandardScaler()), ("model", Ridge(alpha=.01))])
    elif method == "random_forest":
        model = RandomForestRegressor(n_estimators=300, max_depth=5, min_samples_leaf=3,
            max_features=.8, n_jobs=1, random_state=random_state)
    elif method == "hist_gradient_boosting":
        model = HistGradientBoostingRegressor(max_iter=300, learning_rate=.03, max_leaf_nodes=15,
            l2_regularization=0., random_state=random_state)
    elif method == "mlp":
        regressor = Pipeline([("scale", StandardScaler()), ("model", MLPRegressor(hidden_layer_sizes=(32, 16),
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
            features, times = group[FEATURES].to_numpy(float), group.realized_total_trip_time.to_numpy(float)
            for i in range(len(group)):
                for j in range(i+1, len(group)):
                    if abs(times[i]-times[j]) < 1e-12:
                        continue
                    better = int(times[i] < times[j])
                    xs.extend([features[i]-features[j], features[j]-features[i]])
                    ys.extend([better, 1-better])
        x, y = np.asarray(xs), np.asarray(ys)
    else:
        x, y = frame[FEATURES].to_numpy(float), frame.realized_total_trip_time.to_numpy(float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        model.fit(x, y)
    return model


def predict(model, method, frame):
    if method == "lambdamart":
        return model.predict(frame[FEATURES])
    if method == "pairwise_ltr":
        return model.decision_function(frame[FEATURES].to_numpy(float))
    return -model.predict(frame[FEATURES].to_numpy(float))


def tune_lambda(frame, random_state):
    metadata = frame.drop_duplicates("scenario_id").reset_index(drop=True)
    strata = metadata.load_level + "_" + metadata.robot_direction.astype(str)
    if strata.value_counts().min() < 3:
        strata = metadata.robot_direction.astype(str)
    splits = list(StratifiedKFold(3, shuffle=True, random_state=random_state).split(metadata, strata))
    grid = [dict(num_leaves=3, min_child_samples=5), dict(num_leaves=7, min_child_samples=5),
            dict(num_leaves=7, min_child_samples=10)]
    trials = []
    for index, params in enumerate(grid):
        selected_times = []
        for tr, va in splits:
            train = frame[frame.scenario_id.isin(metadata.iloc[tr].scenario_id)].copy()
            validation = frame[frame.scenario_id.isin(metadata.iloc[va].scenario_id)].copy()
            model = fit_model("lambdamart", train, random_state, params)
            selected_times.extend(select(validation, predict(model, "lambdamart", validation)).realized_total_trip_time)
        trials.append(dict(index=index, params=params, validation_mean_time=float(np.mean(selected_times))))
    best = min(trials, key=lambda x: (round(x["validation_mean_time"], 10), x["index"]))
    return fit_model("lambdamart", frame, random_state, best["params"]), trials


def record(frame, method, regime, repeat):
    out = frame[["layout", "profile", "elevator_count", "door_spacing", "scenario_id", "matched_case",
                 "candidate_elevator", "load_level", "robot_direction", "traffic_regime"]].copy()
    out["method_key"], out["regime"], out["repeat"] = method, regime, repeat
    out["trip_time"] = frame.realized_total_trip_time.to_numpy(float)
    return out


def evaluate_job(task):
    layout, repeat = task
    prediction_path = OUT / "predictions" / f"{layout}_{repeat:02d}.csv.gz"
    if prediction_path.exists():
        return layout, repeat
    bank = pd.read_csv(OUT / "input_bank.csv")
    frame = bank[bank.layout.eq(layout)].copy().reset_index(drop=True)
    train = frame[frame.split.eq("validation")].copy().reset_index(drop=True)
    test = frame[frame.split.eq("test")].copy().reset_index(drop=True)
    weights = np.asarray(json.loads((OUT / "weights" / f"{layout}.json").read_text())["weights"])
    source = joblib.load(ROOT / "results/queue/queue_models" / f"repeat_{repeat:02d}.joblib")
    if source["features"] != FEATURES:
        raise ValueError("Source input protocol mismatch")
    model_path = OUT / "models" / f"{layout}_{repeat:02d}.joblib"
    with threadpool_limits(limits=1):
        if model_path.exists():
            adapted = joblib.load(model_path)
        else:
            models = {}
            for method in LEARNERS:
                random_state = int(seed(20261127, layout, repeat, method) % (2**32-1))
                if method == "lambdamart":
                    models[method], trials = tune_lambda(train, random_state)
                else:
                    models[method] = fit_model(method, train, random_state)
            adapted = dict(models=models, features=FEATURES, weights=weights.tolist(),
                development_matched_cases=sorted(train.matched_case.unique().tolist()), lambdamart_trials=trials)
            joblib.dump(adapted, model_path, compress=3)
        parts = []
        for regime, bundle, vector in [("source_frozen", source, source["weights"]["ours"]),
                                       ("target_refit", adapted, weights)]:
            scores = {"ours": -test[TERMS].to_numpy() @ np.asarray(vector)}
            scores.update({method: predict(model, method, test) for method, model in bundle["models"].items()})
            for method, score in scores.items():
                parts.append(record(select(test, score), method, regime, repeat))
        terms = test[TERMS].to_numpy()
        scores = dict(nearest_door=-terms[:, 0], shortest_queue=-terms[:, 1],
            nearest_car=-test.floor_gap.to_numpy(), minimax=-terms.max(axis=1),
            equal_weights=-terms.mean(axis=1), oracle=-test.realized_total_trip_time.to_numpy())
        for method, score in scores.items():
            parts.append(record(select(test, score), method, "reference", repeat))
        count = int(test.elevator_count.iloc[0])
        random_rows = []
        for _, group in test.groupby("scenario_id", sort=False):
            case = int(group.matched_case.iloc[0])
            ids = [int(np.random.default_rng(seed(20261023, "random", repeat, case, k)).integers(0, count)) for k in range(50)]
            row = group.iloc[0].copy()
            row["candidate_elevator"] = -1
            row["realized_total_trip_time"] = group.iloc[ids].realized_total_trip_time.mean()
            random_rows.append(row)
        parts.append(record(pd.DataFrame(random_rows), "random_50", "reference", repeat))
    pd.concat(parts, ignore_index=True).to_csv(prediction_path, index=False)
    return layout, repeat


def statistics(rows):
    summaries, pairs, effects = [], [], []
    scopes = {layout: group for layout, group in rows.groupby("layout")}
    scopes.update({f"{count}_cars": group for count, group in rows.groupby("elevator_count")})
    for scope, group in scopes.items():
        grouped = group.groupby(["method_key", "regime", "matched_case"]).trip_time.mean()
        ours = grouped.loc[("ours", "target_refit")].sort_index()
        rng = np.random.default_rng(20261127)
        draws = rng.integers(0, len(ours), size=(20000, len(ours)))
        for (method, regime), local in grouped.groupby(level=[0, 1]):
            values = local.droplevel([0, 1]).reindex(ours.index).to_numpy()
            low, high = np.quantile(values[draws].mean(axis=1), [.025, .975])
            summaries.append(dict(scope=scope, method_key=method, regime=regime, mean_time=values.mean(),
                ci_low=low, ci_high=high, independent_conditions=len(values)))
            if regime == "source_frozen" or method == "ours":
                continue
            delta = ours.to_numpy()-values
            low, high = np.quantile(delta[draws].mean(axis=1), [.025, .975])
            p = 1. if np.allclose(delta, 0) else float(wilcoxon(delta, method="approx").pvalue)
            pairs.append(dict(scope=scope, method_key=method, regime=regime, ours_minus_comparator=delta.mean(),
                ci_low=low, ci_high=high, wilcoxon_p=p))
        for method in TRAINABLE:
            frozen = grouped.loc[(method, "source_frozen")].reindex(ours.index).to_numpy()
            adapted = grouped.loc[(method, "target_refit")].reindex(ours.index).to_numpy()
            delta = frozen-adapted
            low, high = np.quantile(delta[draws].mean(axis=1), [.025, .975])
            effects.append(dict(scope=scope, method_key=method, frozen_time=frozen.mean(),
                refit_time=adapted.mean(), time_saved=delta.mean(), ci_low=low, ci_high=high))
    pairs = pd.DataFrame(pairs)
    pairs["holm_p"] = pairs.groupby("scope").wilcoxon_p.transform(lambda x: multipletests(x, method="holm")[1])
    return pd.DataFrame(summaries), pairs, pd.DataFrame(effects)


def figures(summary, effects, layout_table):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8,
        "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.8), sharey=True)
    for ax, count in zip(axes, [2, 4]):
        data = summary[summary.scope.eq(f"{count}_cars") & summary.regime.ne("source_frozen")].set_index("method_key")
        for y, method in enumerate(METHODS):
            row = data.loc[method]
            color = "#B77C77" if method == "ours" else "#86A6B9" if method in LEARNERS else "#969DA5"
            if method == "ours":
                ax.axhspan(y-.35, y+.35, color="#F3E8E5", zorder=-2)
            ax.plot([row.ci_low, row.ci_high], [y, y], color=color, lw=1.)
            ax.plot(row.mean_time, y, "o", ms=3.6, color=color)
            ax.text(1.02, y, number(row.mean_time), va="center", transform=ax.get_yaxis_transform(), fontsize=8)
        ax.set_title(f"{count} cars")
        ax.set_xlabel("Mean target-floor arrival time (s)")
        ax.xaxis.grid(True, alpha=.2, lw=.5)
        ax.set_axisbelow(True)
        ax.text(1.02, 1.02, "Mean", transform=ax.transAxes)
    axes[0].set_yticks(range(len(METHODS)), [LABELS[m] for m in METHODS])
    axes[0].set_ylim(len(METHODS)-.35, -.65)
    fig.subplots_adjust(left=.15, right=.91, top=.92, bottom=.12, wspace=.42)
    save(fig, "target_layout_policy_comparison")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.2), sharey=True)
    for ax, count in zip(axes, [2, 4]):
        data = effects[effects.scope.eq(f"{count}_cars")].set_index("method_key")
        for y, method in enumerate(TRAINABLE):
            row = data.loc[method]
            color = "#B77C77" if method == "ours" else "#86A6B9"
            ax.plot([row.ci_low, row.ci_high], [y, y], color=color, lw=1.)
            ax.plot(row.time_saved, y, "o", color=color, ms=3.6)
            ax.text(1.02, y, number(row.frozen_time)+" → "+number(row.refit_time), va="center",
                transform=ax.get_yaxis_transform(), fontsize=7.4)
        ax.axvline(0, ls="--", lw=.7, color="#969DA5")
        ax.set_title(f"{count} cars")
        ax.set_xlabel("Time saved after target refit (s)")
        ax.xaxis.grid(True, alpha=.2, lw=.5)
        ax.set_axisbelow(True)
        ax.text(1.02, 1.03, "Frozen → refit", transform=ax.transAxes, fontsize=8)
    axes[0].set_yticks(range(len(TRAINABLE)), [LABELS[m] for m in TRAINABLE])
    axes[0].set_ylim(len(TRAINABLE)-.4, -.6)
    fig.subplots_adjust(left=.13, right=.81, top=.86, bottom=.2, wspace=1.13)
    save(fig, "adaptation_effect")
    layouts = layout_table.sort_values(["elevator_count", "door_spacing"]).layout.tolist()
    adapted = summary[summary.scope.isin(layouts) & summary.regime.ne("source_frozen")].pivot(index="method_key", columns="scope", values="mean_time").reindex(index=METHODS, columns=layouts)
    fig, ax = plt.subplots(figsize=(10.2, 5.1))
    ax.imshow(adapted.to_numpy(), cmap="YlGnBu", alpha=.32, aspect="auto")
    for y in range(len(METHODS)):
        for x in range(len(layouts)):
            ax.text(x, y, number(adapted.iloc[y, x]), ha="center", va="center", fontsize=7.1)
    meta = layout_table.set_index("layout")
    ax.set_xticks(range(len(layouts)), [f"{meta.loc[k, 'elevator_count']} / {meta.loc[k, 'door_spacing']:.4f}" for k in layouts], rotation=42, ha="right")
    ax.set_yticks(range(len(METHODS)), [LABELS[m] for m in METHODS])
    ax.axvline(5.5, color="white", lw=2)
    ax.set_xlabel("Car count / door-center spacing (m)")
    ax.set_title("Target-layout refit: mean arrival time (s)")
    fig.tight_layout()
    save(fig, "layout_trip_times")


def save(fig, name):
    for extension in ["png", "pdf"]:
        fig.savefig(OUT / "figures" / f"{name}.{extension}", bbox_inches="tight", dpi=240)
    plt.close(fig)


def collect():
    rows = pd.concat([pd.read_csv(p) for p in sorted((OUT / "predictions").glob("*.csv.gz"))], ignore_index=True)
    rows.to_csv(OUT / "policy_outcomes.csv.gz", index=False)
    summary, paired, effects = statistics(rows)
    summary.to_csv(OUT / "summary.csv", index=False)
    paired.to_csv(OUT / "paired.csv", index=False)
    effects.to_csv(OUT / "adaptation_effect.csv", index=False)
    layouts = []
    for path in sorted((OUT / "weights").glob("*.json")):
        data = json.loads(path.read_text())
        row = {k: v for k, v in data.items() if k not in ["weights", "development_matched_cases"]}
        row.update(zip(["w1", "w2", "w3"], data["weights"]))
        local = summary[summary.scope.eq(data["layout"])]
        row["ours_frozen"] = local[local.method_key.eq("ours") & local.regime.eq("source_frozen")].mean_time.iloc[0]
        row["ours_refit"] = local[local.method_key.eq("ours") & local.regime.eq("target_refit")].mean_time.iloc[0]
        row["time_saved"] = row["ours_frozen"]-row["ours_refit"]
        learning = local[local.regime.eq("target_refit") & local.method_key.isin(LEARNERS)].sort_values("mean_time")
        row["best_refit_learner"] = learning.method_key.iloc[0]
        row["best_refit_learner_time"] = learning.mean_time.iloc[0]
        row["ours_minus_best_learner"] = row["ours_refit"]-row["best_refit_learner_time"]
        layouts.append(row)
    layouts = pd.DataFrame(layouts).sort_values(["elevator_count", "door_spacing"])
    layouts.to_csv(OUT / "weights_and_test_times.csv", index=False)
    main = summary[summary.scope.isin(["2_cars", "4_cars"]) & summary.regime.ne("source_frozen")].pivot(index="method_key", columns="scope", values="mean_time").reindex(METHODS)
    main.to_csv(OUT / "all_policy_times.csv")
    test = rows[rows.regime.eq("target_refit") & rows.method_key.eq("ours")].groupby(["layout", "repeat"]).trip_time.mean()
    if not np.allclose(test.groupby(level=0).max(), test.groupby(level=0).min(), atol=1e-10, rtol=0):
        raise ValueError("Ours should be deterministic on the full development pool")
    load = rows.groupby(["elevator_count", "load_level", "method_key", "regime"]).trip_time.mean().reset_index()
    load.to_csv(OUT / "load_breakdown.csv", index=False)
    figures(summary, effects, layouts)
    print("\nTarget weights and held-out times:\n" + layouts.round(4).to_string(index=False), flush=True)
    print("\nAll adapted policy times:\n" + main.round(4).to_string(), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--collect-only", action="store_true")
    args = parser.parse_args()
    for name in ["models", "predictions", "weights", "figures"]:
        (OUT / name).mkdir(parents=True, exist_ok=True)
    if args.collect_only:
        collect()
        return
    bank = load_bank()
    bank.to_csv(OUT / "input_bank.csv", index=False)
    searches = []
    for layout, frame in bank.groupby("layout", sort=False):
        development = frame[frame.split.eq("validation")].copy().reset_index(drop=True)
        weights, table = search_weights(development)
        table["layout"] = layout
        searches.append(table)
        dump(OUT / "weights" / f"{layout}.json", dict(layout=layout, elevator_count=int(frame.elevator_count.iloc[0]),
            door_spacing=float(frame.door_spacing.iloc[0]), weights=weights.tolist(),
            development_mean_time=float(table.loc[table.selected, "development_mean_time"].iloc[0]),
            tied_optimal_grid_weights=int(table.tied_development_minimum.sum()),
            development_matched_cases=sorted(development.matched_case.unique().tolist())))
    pd.concat(searches, ignore_index=True).to_csv(OUT / "weight_search_development.csv", index=False)
    bank.drop_duplicates("scenario_id")[["layout", "profile", "elevator_count", "door_spacing", "split", "scenario_id",
        "matched_case", "load_level", "traffic_regime", "robot_direction"]].to_csv(OUT / "scenario_design.csv", index=False)
    dump(OUT / "protocol.json", dict(development_conditions_per_count=40, test_conditions_per_count=60,
        original_development_split="validation", objective="mean target-floor arrival time only",
        retained_three_terms=True, weight_minimum=.10, grid_step=.05,
        weight_ties=["distance to equal weights", "fixed weight order"],
        candidate_ties=["score rounded to 10 decimals", "accessibility", "candidate ID"],
        training_inputs=FEATURES, reference_policies=REFERENCES, trainable_methods=TRAINABLE,
        learner_fitting_repeats=10, repeats_change="initialization and LambdaMART inner splits, not development membership",
        lambda_tuning="3-fold condition-grouped training-only validation, 3 configurations; trip-time objective",
        target_layouts=sorted(bank.layout.unique().tolist()), fitting_protocol="separate target-layout refit for Ours and all six learners",
        source_reference="frozen three-car 3.0226 m models trained on their original 120-condition subsets",
        physical_outcomes_reused=True, prospectively_unseen_test=False, latex_modified=False))
    tasks = [(layout, repeat) for layout in sorted(bank.layout.unique()) for repeat in range(10)]
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")) as executor:
        futures = {executor.submit(evaluate_job, task): task for task in tasks}
        for index, future in enumerate(as_completed(futures), 1):
            layout, repeat = future.result()
            if index % 5 == 0 or index == len(tasks):
                print(f"Target fits {index}/{len(tasks)}; completed {layout}, repeat {repeat}", flush=True)
    collect()


if __name__ == "__main__":
    main()
