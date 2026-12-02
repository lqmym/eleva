#!/usr/bin/env python3
"""Re-evaluate frozen, six-observable lobby policies across car counts.

No experiment-driver imports, fitting, traffic regeneration, or LaTeX writes.
Archived counterfactual executions supply realized time and exposure labels.
"""
from __future__ import annotations

import argparse
from decimal import Decimal, ROUND_HALF_UP
import hashlib
import json
import os
from pathlib import Path
import sys

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "vendor"))
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests
from threadpoolctl import threadpool_limits

FEATURES = ["current_floor", "target_floor", "door_distance_m",
            "visible_queue_count", "elevator_floor", "elevator_direction"]
TERMS = ["move_cost", "social_cost", "context_cost"]
LEARNERS = ["ridge", "random_forest", "hist_gradient_boosting", "mlp",
            "pairwise_ltr", "lambdamart"]
METHODS = ["ours", *LEARNERS, "nearest_door", "shortest_queue", "min_context",
           "nearest_car", "minimax", "equal_weights", "random_50", "oracle"]
LABELS = dict(zip(METHODS, ["Ours", "Ridge", "RF", "GBDT", "MLP", "Linear LTR",
    "LambdaMART", "Nearest door", "Shortest queue", "Min. context", "Nearest car",
    "Minimax", "Equal weights", "Random", "Oracle"]))
METRICS = ["trip_time", "social_exposure"]
PROFILES = ["K1", "K2", "O1", "M1", "M2", "M3"]


def display_mean(value, digits=3):
    return str(Decimal(str(round(float(value), 10))).quantize(
        Decimal(10) ** -digits, rounding=ROUND_HALF_UP))


def stable_seed(*parts):
    # Reproduces the archived random-choice keys; not a content-hash audit.
    return int.from_bytes(hashlib.sha256(":".join(map(str, parts)).encode()).digest()[:8],
                          "little") % (2**63 - 1)


def load_bank():
    bank = pd.read_csv(ROOT / "data/queue/counterfactual_bank.csv")
    bank = bank[bank.split.eq("test") & bank.profile.isin(PROFILES)].copy()
    count = bank.elevator_count.to_numpy(int)
    center = (count - 1) / 2
    pitch = bank.door_spacing.to_numpy(float)
    door_x = (bank.candidate_elevator.to_numpy(int) - center) * pitch
    obs_x = np.where(count >= 3, (1.5 - center) * pitch, 0.)
    bank["door_distance_m"] = np.hypot(door_x - obs_x, 3.)
    bank["current_floor"] = bank.origin_floor.astype(int)
    bank["target_floor"] = bank.destination_floor.astype(int)
    bank["visible_queue_count"] = bank.visible_queue_length.astype(int)
    bank["elevator_floor"] = (1 + 11 * bank.car_floor_rank_norm).round().astype(int)
    bank["elevator_direction"] = bank.car_direction.astype(int)
    bank["move_cost"] = bank.door_distance_m / bank.groupby("scenario_id").door_distance_m.transform("max")
    bank["social_cost"] = bank.visible_queue_count / (bank.visible_queue_count + 9.)
    robot_direction = np.sign(bank.target_floor - bank.current_floor)
    bank["floor_gap"] = abs(bank.elevator_floor - bank.current_floor)
    compatible = ((bank.current_floor - bank.elevator_floor) * robot_direction >= 0) & (
        bank.elevator_direction.eq(0) | bank.elevator_direction.eq(robot_direction))
    bank["direction_conflict"] = (~compatible).astype(int)
    normalizer = np.maximum(bank.current_floor - 1, 12 - bank.current_floor)
    bank["context_cost"] = (bank.floor_gap / normalizer + bank.direction_conflict) / 2
    for original, current in zip(["formula_movement_cost", "formula_occupancy_cost", "formula_context_cost"], TERMS):
        if not np.allclose(bank[original], bank[current], atol=1e-10, rtol=0):
            raise ValueError(f"Current formula differs from archived execution inputs: {current}")
    if not bank.completed.all():
        raise ValueError("Incomplete archived executions need explicit censoring handling")
    bank["oracle_time"] = bank.groupby("scenario_id").realized_total_trip_time.transform("min")
    return bank.sort_values(["profile", "elevator_count", "scenario_id", "candidate_elevator"]).reset_index(drop=True)


def pick(frame, scores):
    count = int(frame.elevator_count.iloc[0])
    cost = -np.round(np.asarray(scores).reshape(-1, count), 10)
    access = np.round(frame.move_cost.to_numpy().reshape(-1, count), 10)
    ids = frame.candidate_elevator.to_numpy().reshape(-1, count)
    pos = np.lexsort((ids, access, cost), axis=1)[:, 0]
    return frame.iloc[np.arange(len(pos)) * count + pos].copy()


def record(chosen, method, repeat):
    columns = ["scenario_id", "matched_case", "profile", "elevator_count", "door_spacing",
        "candidate_elevator", "load_level", "traffic_regime", "robot_direction",
        "current_floor", "target_floor", "door_distance_m", "visible_queue_count",
        "floor_gap", "direction_conflict", "oracle_time"]
    result = chosen[columns].copy()
    result["trip_time"] = chosen.realized_total_trip_time.to_numpy()
    result["social_exposure"] = chosen.realized_social_exposure.to_numpy()
    result["oracle_regret"] = result.trip_time - result.oracle_time
    result["oracle_hit"] = np.isclose(result.trip_time, result.oracle_time, atol=1e-10, rtol=0).astype(float)
    result["method_key"], result["repeat"] = method, repeat
    return result


def evaluate(bank):
    records, weights = [], []
    for repeat in range(10):
        bundle = joblib.load(ROOT / "results/queue/queue_models" / f"repeat_{repeat:02d}.joblib")
        if bundle["features"] != FEATURES or set(bundle["models"]) != set(LEARNERS):
            raise ValueError("Frozen model protocol mismatch")
        weight = np.asarray(bundle["weights"]["ours"])
        weights.append(dict(repeat=repeat, weights=weight.tolist()))
        for (profile, count), frame in bank.groupby(["profile", "elevator_count"], sort=False):
            frame = frame.reset_index(drop=True)
            terms = frame[TERMS].to_numpy(float)
            scores = {"ours": -terms @ weight, "equal_weights": -terms.mean(axis=1),
                "nearest_door": -terms[:, 0], "shortest_queue": -terms[:, 1],
                "min_context": -terms[:, 2], "nearest_car": -frame.floor_gap.to_numpy(),
                "minimax": -terms.max(axis=1), "oracle": -frame.realized_total_trip_time.to_numpy()}
            with threadpool_limits(limits=1):
                for key, model in bundle["models"].items():
                    if key == "lambdamart":
                        scores[key] = model.predict(frame[FEATURES])
                    elif key == "pairwise_ltr":
                        scores[key] = model.decision_function(frame[FEATURES].to_numpy(float))
                    else:
                        scores[key] = -model.predict(frame[FEATURES].to_numpy(float))
            for method, score in scores.items():
                records.append(record(pick(frame, score), method, repeat))
            random_rows = []
            random_hits = []
            for _, group in frame.groupby("scenario_id", sort=False):
                case = int(group.matched_case.iloc[0])
                draws = [int(np.random.default_rng(stable_seed(20261023, "random", repeat, case, k)).integers(0, count))
                         for k in range(50)]
                row = group.iloc[0].copy()
                for column in ["realized_total_trip_time", "realized_social_exposure"]:
                    row[column] = group.iloc[draws][column].mean()
                row["candidate_elevator"] = -1
                random_rows.append(row)
                random_hits.append(np.isclose(group.iloc[draws].realized_total_trip_time,
                    group.oracle_time.iloc[0], atol=1e-10, rtol=0).mean())
            random = record(pd.DataFrame(random_rows), "random_50", repeat)
            # A random mean is not itself an executed choice; average its hit indicator.
            random["oracle_hit"] = random_hits
            random[["door_distance_m", "visible_queue_count", "floor_gap", "direction_conflict"]] = np.nan
            records.append(random)
        print(f"Frozen repeat {repeat + 1}/10 evaluated", flush=True)
    return pd.concat(records, ignore_index=True), weights


def summarize(rows):
    summary, pairs = [], []
    scopes = {f"{count}_cars": group for count, group in rows.groupby("elevator_count")}
    scopes["3_cars_source"] = rows[rows.elevator_count.eq(3) & rows.profile.eq("M3")]
    for scope, subset in scopes.items():
        # Average model versions and geometry replicas before resampling traffic.
        clustered = subset.groupby(["method_key", "matched_case"])[[*METRICS, "oracle_regret", "oracle_hit"]].mean()
        ours = clustered.loc["ours"].sort_index()
        rng = np.random.default_rng(20261104)
        draws = rng.integers(0, len(ours), size=(20000, len(ours)))
        for method in METHODS:
            local = clustered.loc[method].reindex(ours.index)
            for metric in [*METRICS, "oracle_regret", "oracle_hit"]:
                value = local[metric].to_numpy()
                lo, hi = np.quantile(value[draws].mean(axis=1), [.025, .975])
                summary.append(dict(scope=scope, method_key=method, metric=metric,
                    mean=value.mean(), ci_low=lo, ci_high=hi, independent_conditions=len(value)))
                if method == "ours" or metric not in METRICS:
                    continue
                delta = ours[metric].to_numpy() - value
                lo, hi = np.quantile(delta[draws].mean(axis=1), [.025, .975])
                p = 1. if np.allclose(delta, 0) else float(wilcoxon(delta, method="approx").pvalue)
                pairs.append(dict(scope=scope, method_key=method, metric=metric,
                    ours_minus_comparator=delta.mean(), ci_low=lo, ci_high=hi, wilcoxon_p=p))
    pairs = pd.DataFrame(pairs)
    pairs["holm_p"] = pairs.groupby(["scope", "metric"]).wilcoxon_p.transform(
        lambda p: multipletests(p, method="holm")[1])
    return pd.DataFrame(summary), pairs


def plot(summary, pairs, layouts, output):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8,
        "axes.spines.top": False, "axes.spines.right": False,
        "pdf.fonttype": 42, "ps.fonttype": 42})
    for count in [2, 4]:
        fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.9), sharey=True)
        local = summary[summary.scope.eq(f"{count}_cars")]
        contrast = pairs[pairs.scope.eq(f"{count}_cars")]
        for ax, metric, label in zip(axes, METRICS, [r"$\Delta$ task time (s)", r"$\Delta$ exposure (s)"]):
            for y, method in enumerate(METHODS):
                color = "#B77C77" if method == "ours" else "#86A6B9" if method in LEARNERS else "#969DA5"
                row = local[local.method_key.eq(method) & local.metric.eq(metric)].iloc[0]
                if method == "ours":
                    value = 0.
                    ax.axhspan(y - .36, y + .36, color="#F3E8E5", zorder=-2)
                else:
                    pair = contrast[contrast.method_key.eq(method) & contrast.metric.eq(metric)].iloc[0]
                    value = -pair.ours_minus_comparator
                    ax.plot([-pair.ci_high, -pair.ci_low], [y, y], color=color, lw=1.1)
                ax.plot(value, y, "o", color=color, ms=3.5)
                ax.text(1.02, y, display_mean(row["mean"]), transform=ax.get_yaxis_transform(), va="center", fontsize=7.8)
            ax.axvline(0, ls="--", lw=.7, color="#929AA0")
            ax.set_xlabel(label)
            ax.xaxis.grid(True, lw=.4, alpha=.25)
            ax.set_axisbelow(True)
            ax.text(1.02, 1.025, "Mean", transform=ax.transAxes, fontsize=8)
        axes[0].set_yticks(range(len(METHODS)), [LABELS[m] for m in METHODS])
        axes[0].set_ylim(len(METHODS) - .4, -.7)
        fig.suptitle(f"{count} cars: frozen-policy transfer", fontsize=10, y=.985)
        fig.subplots_adjust(left=.16, right=.90, bottom=.105, top=.91, wspace=.54)
        for extension in ["png", "pdf"]:
            fig.savefig(output / "figures" / f"policy_comparison_{count}_cars.{extension}", dpi=240, bbox_inches="tight")
        plt.close(fig)
    view = layouts[layouts.elevator_count.isin([2, 4])].copy()
    keys = view[["profile", "elevator_count", "door_spacing"]].drop_duplicates().sort_values(["elevator_count", "door_spacing"])
    order = [(r.profile, r.elevator_count) for r in keys.itertuples()]
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 6.2), sharey=True)
    for ax, metric, title in zip(axes, METRICS, ["Mean task time (s)", "Mean social exposure (s)"]):
        matrix = view.pivot(index="method_key", columns=["profile", "elevator_count"], values=metric).reindex(index=METHODS, columns=order)
        ax.imshow(matrix.to_numpy(), cmap="YlGnBu", aspect="auto", alpha=.35)
        for y in range(len(METHODS)):
            for x in range(len(order)):
                ax.text(x, y, f"{matrix.iloc[y, x]:.1f}" if metric == "trip_time" else f"{matrix.iloc[y, x]:.2f}",
                        ha="center", va="center", fontsize=7.3, color="#18252E")
        ax.set_xticks(range(len(order)), [f"{r.elevator_count} / {r.door_spacing:.3f}" for r in keys.itertuples()], rotation=48, ha="right")
        ax.set_title(title)
        ax.set_xlabel("Car count / door-center spacing (m)")
        ax.axvline(5.5, color="white", lw=2)
    axes[0].set_yticks(range(len(METHODS)), [LABELS[m] for m in METHODS])
    fig.tight_layout()
    for extension in ["png", "pdf"]:
        fig.savefig(output / "figures" / f"layout_metric_breakdown.{extension}", dpi=240, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "results/transfer")
    args = parser.parse_args()
    output = args.output
    (output / "figures").mkdir(parents=True, exist_ok=True)
    bank = load_bank()
    rows, weights = evaluate(bank)
    rows.to_csv(output / "policy_outcomes.csv.gz", index=False)
    summary, pairs = summarize(rows)
    summary.to_csv(output / "summary_by_count.csv", index=False)
    pairs.to_csv(output / "paired_by_count.csv", index=False)
    layouts = rows.groupby(["profile", "elevator_count", "door_spacing", "method_key"])[
        [*METRICS, "oracle_regret", "oracle_hit"]].mean().reset_index()
    layouts.to_csv(output / "per_layout_summary.csv", index=False)
    table = summary[summary.scope.isin(["2_cars", "4_cars"]) & summary.metric.isin(METRICS)].pivot(
        index="method_key", columns=["scope", "metric"], values="mean").reindex(METHODS)
    table = table.reindex(columns=pd.MultiIndex.from_product([["2_cars", "4_cars"], METRICS], names=["scope", "metric"]))
    table.to_csv(output / "all_policy_metrics.csv")
    metadata = bank.drop_duplicates("scenario_id")
    metadata[["scenario_id", "matched_case", "profile", "elevator_count", "door_spacing",
        "load_level", "traffic_regime", "robot_direction", "current_floor", "target_floor"]].to_csv(
            output / "scenario_design.csv", index=False)
    load = rows.groupby(["elevator_count", "load_level", "method_key"])[METRICS].mean().reset_index()
    load.to_csv(output / "load_breakdown.csv", index=False)
    movement = bank.groupby(["profile", "elevator_count", "door_spacing", "scenario_id"]).move_cost.agg(
        lambda v: v.max() - v.min()).groupby(level=[0, 1, 2]).agg(["mean", "min", "max"])
    movement.to_csv(output / "accessibility_candidate_spread.csv")
    source = rows[rows.elevator_count.eq(3) & rows.profile.eq("M3") & rows.method_key.eq("ours")]
    if not np.isclose(source.trip_time.mean(), 71.94666666666664, atol=1e-9):
        raise ValueError("Source result no longer reproduces the current model")
    previous = pd.read_csv(ROOT / "results/evaluation/analysis/queue_all_outcomes.csv.gz")
    previous = previous[previous.fraction.eq(1) & previous.elevator_count.isin([2, 4])]
    aliases = {"nearest_door": "t1_only", "shortest_queue": "t2_only", "min_context": "t3_only"}
    current = rows[rows.elevator_count.isin([2, 4])].copy()
    current["method_key"] = current.method_key.replace(aliases)
    matched = current.merge(previous, on=["scenario_id", "repeat", "method_key"], suffixes=("_new", "_old"), validate="one_to_one")
    if len(matched) != len(current) or not np.allclose(matched.trip_time_new, matched.trip_time_old, atol=1e-9):
        raise ValueError("Frozen-policy re-evaluation differs from the archived current predictions")
    protocol = dict(source_count=3, source_spacing_m=3.0226, current_inputs=FEATURES,
        frozen_repeats=10, refit=False, weights=weights, physical_outcomes_reused=True,
        outcome_bank="data/queue/counterfactual_bank.csv",
        count_targets={"2": [1.8, 1.95, 2.25, 2.3876, 2.6924, 3.0226], "4": [1.8, 1.95, 2.25]},
        independent_traffic_conditions_per_count=60, random_seeds_per_repeat=50,
        uncertainty="20000 traffic-cluster bootstrap draws after averaging model repeats and same-count layouts",
        cross_count_traffic_matched=False, latex_modified=False, old_results_modified=False)
    (output / "protocol.json").write_text(json.dumps(protocol, ensure_ascii=False, indent=2), encoding="utf-8")
    plot(summary, pairs, layouts, output)
    print("\nTime and exposure by car count (lower is better):\n" + table.round(4).to_string(), flush=True)
    print("\nSaved results to " + str(output), flush=True)


if __name__ == "__main__":
    main()
