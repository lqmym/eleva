#!/usr/bin/env python3
"""Queue-only small-data and layout-generalization benchmark.

Training scenes always use the canonical layout: three elevators with 2.5 m
door-centre spacing.  Evaluation is reported separately for held-out canonical
scenes and for eight unseen combinations of 2/3/4 elevators and 2.0/2.5/3.0 m
spacing.  No previous experiment script is imported.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from itertools import product
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
from scipy.stats import t as student_t
from sklearn.ensemble import RandomForestRegressor

import simulate_integrated_elevator_benchmark as sim

sim.FLOOR_LEVELS = tuple(range(1, 13))

matplotlib.use("Agg")
import matplotlib.pyplot as plt


EPS = 1e-12
SEED = 20260917
REPEATS = 10
FRACTIONS = (0.10, 0.20, 0.50, 1.00)
ELEVATOR_COUNTS = (2, 3, 4)
DOOR_SPACINGS = (2.0, 2.5, 3.0)
LAYOUTS = tuple(product(ELEVATOR_COUNTS, DOOR_SPACINGS))
CANONICAL_LAYOUT = (3, 2.5)
CANONICAL_SCENES = 40
GENERALIZATION_SCENES_PER_LAYOUT = 5
CANONICAL_TRAIN_POOL = 30
CANONICAL_TEST_SIZE = 10
GENERALIZATION_TEST_SIZE = 40

TERM_FEATURES = [
    "formula_movement_cost",
    "formula_occupancy_cost",
    "formula_context_cost",
]
OBSERVABLE_FEATURES = [
    "origin_rank_norm",
    "destination_rank_norm",
    "robot_trip_distance_norm",
    "door_distance_norm",
    "visible_queue_length_norm",
    "car_floor_rank_norm",
    "car_signed_offset_norm",
    "car_floor_distance_norm",
    "car_direction",
    "robot_direction",
    "direction_alignment",
    "correct_approach_side",
    "elevator_count_norm",
    "door_spacing_norm",
    "candidate_door_x_norm",
    *TERM_FEATURES,
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("queue_canonical_generalization_results_v1"),
    )
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--canonical-scenes", type=int, default=CANONICAL_SCENES)
    parser.add_argument(
        "--generalization-scenes-per-layout",
        type=int,
        default=GENERALIZATION_SCENES_PER_LAYOUT,
    )
    parser.add_argument("--canonical-train-pool", type=int, default=CANONICAL_TRAIN_POOL)
    parser.add_argument("--canonical-test-size", type=int, default=CANONICAL_TEST_SIZE)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def stable_seed(*parts: Any) -> int:
    digest = hashlib.sha256(":".join(map(str, parts)).encode()).digest()
    return int.from_bytes(digest[:8], "little") % (2**63 - 1)


def jsonable(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [jsonable(item) for item in value]
    return value


def balanced_cycles(
    values: list[Any], count: int, rng: np.random.Generator
) -> list[Any]:
    output: list[Any] = []
    while len(output) < count:
        cycle = list(values)
        rng.shuffle(cycle)
        output.extend(cycle)
    return output[:count]


def generate_tasks() -> list[tuple[sim.Scenario, sim.SimulationConfig]]:
    tasks = []
    scenario_id = 1
    for elevator_count, spacing in LAYOUTS:
        count = (
            CANONICAL_SCENES
            if (elevator_count, spacing) == CANONICAL_LAYOUT
            else GENERALIZATION_SCENES_PER_LAYOUT
        )
        rng = np.random.default_rng(
            stable_seed(SEED, "layout", elevator_count, spacing)
        )
        origins = balanced_cycles(list(range(2, 12)), count, rng)
        middle_count = sum(origin not in (2, 11) for origin in origins)
        middle_directions = iter(balanced_cycles([-1, 1], middle_count, rng))
        directions = [
            1 if origin == 2 else -1 if origin == 11 else next(middle_directions)
            for origin in origins
        ]
        loads = balanced_cycles(
            ["low", "low", "medium", "medium", "high"], count, rng
        )
        traffic = balanced_cycles(
            ["balanced", "balanced", "up_peak", "down_peak"], count, rng
        )
        compatibility = balanced_cycles(list(range(2**elevator_count)), count, rng)
        moving = balanced_cycles(list(range(1, 2**elevator_count)), count, rng)
        for local_index in range(count):
            config = replace(
                sim.SimulationConfig(),
                elevator_count=elevator_count,
                door_center_spacing=spacing,
                robot_origin_floor=int(origins[local_index]),
            )
            design = sim.ScenarioDesign(
                load_level=str(loads[local_index]),
                first_robot_direction=int(directions[local_index]),
                traffic_regime=str(traffic[local_index]),
                compatibility_mask=int(compatibility[local_index]),
                moving_mask=int(moving[local_index]),
            )
            scene_seed = stable_seed(
                SEED, "physical", elevator_count, spacing, local_index
            )
            scenario = sim.generate_scenario(
                scenario_id, scene_seed, config, design
            )
            tasks.append((scenario, config))
            scenario_id += 1
    expected = CANONICAL_SCENES + (len(LAYOUTS) - 1) * GENERALIZATION_SCENES_PER_LAYOUT
    if len(tasks) != expected:
        raise RuntimeError(f"Expected {expected} scenes, got {len(tasks)}")
    return tasks


def candidate_rows(
    task: tuple[sim.Scenario, sim.SimulationConfig]
) -> list[dict[str, Any]]:
    scenario, config = task
    candidates = sim.candidate_features(scenario, config)
    total_rank_gap = len(config.floor_levels) - 1
    maximum_door_distance = max(candidate.door_distance for candidate in candidates)
    maximum_abs_door_x = max(1.0, max(abs(value) for value in config.door_x))
    rows = []
    for candidate in candidates:
        outcome, _ = sim.run_given_choice(
            scenario,
            candidate.elevator_id,
            candidate,
            config,
            include_future=True,
        )
        origin_rank = sim.floor_rank(scenario.robot_origin)
        destination_rank = sim.floor_rank(scenario.robot_destination)
        car_rank = sim.floor_rank(candidate.initial_car_floor)
        signed_offset = car_rank - origin_rank
        layout_key = f"{config.elevator_count}cars_{config.door_center_spacing:.1f}m"
        rows.append(
            {
                "scenario_id": scenario.scenario_id,
                "scenario_seed": scenario.seed,
                "scenario_content_hash": sim.scenario_content_hash(scenario),
                "elevator_count": config.elevator_count,
                "door_spacing": config.door_center_spacing,
                "layout_key": layout_key,
                "is_canonical_layout": int(
                    (config.elevator_count, config.door_center_spacing)
                    == CANONICAL_LAYOUT
                ),
                "origin_floor": scenario.robot_origin,
                "destination_floor": scenario.robot_destination,
                "load_level": scenario.load_level,
                "traffic_regime": scenario.traffic_regime,
                "robot_direction": scenario.robot_direction,
                "direction_pattern": scenario.direction_pattern,
                "phase_pattern": scenario.phase_pattern,
                "candidate_elevator": candidate.elevator_id,
                "origin_rank_norm": origin_rank / total_rank_gap,
                "destination_rank_norm": destination_rank / total_rank_gap,
                "robot_trip_distance_norm": abs(destination_rank - origin_rank)
                / total_rank_gap,
                "door_distance_norm": candidate.door_distance / maximum_door_distance,
                "visible_queue_length": candidate.queue_length,
                "visible_queue_length_norm": candidate.queue_length
                / config.elevator_capacity,
                "car_floor_rank_norm": car_rank / total_rank_gap,
                "car_signed_offset_norm": signed_offset / total_rank_gap,
                "car_floor_distance_norm": abs(signed_offset) / total_rank_gap,
                "car_direction": candidate.initial_car_direction,
                "direction_alignment": int(
                    candidate.initial_car_direction == scenario.robot_direction
                ),
                "correct_approach_side": int(
                    signed_offset * scenario.robot_direction <= 0
                ),
                "elevator_count_norm": (config.elevator_count - 2) / 2.0,
                "door_spacing_norm": config.door_center_spacing - 2.0,
                "candidate_door_x_norm": config.door_x[candidate.elevator_id]
                / maximum_abs_door_x,
                "formula_movement_cost": candidate.move_cost,
                "formula_occupancy_cost": candidate.social_cost,
                "formula_context_cost": candidate.future_cost,
                "realized_total_trip_time": float(outcome["total_trip_time"]),
                "realized_social_exposure": float(
                    outcome["social_exposure_until_boarding"]
                ),
                "completed": bool(outcome["completed"]),
            }
        )
    return rows


def build_bank(path: Path, workers: int, force: bool) -> pd.DataFrame:
    if path.exists() and not force:
        return pd.read_csv(path)
    tasks = generate_tasks()
    rows: list[dict[str, Any]] = []
    if workers <= 1:
        for index, task in enumerate(tasks, start=1):
            rows.extend(candidate_rows(task))
            if index % 20 == 0 or index == len(tasks):
                print(f"Physical scenes {index}/{len(tasks)}", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            for index, local in enumerate(
                executor.map(candidate_rows, tasks, chunksize=2), start=1
            ):
                rows.extend(local)
                if index % 20 == 0 or index == len(tasks):
                    print(f"Physical scenes {index}/{len(tasks)}", flush=True)
    frame = pd.DataFrame(rows).sort_values(
        ["scenario_id", "candidate_elevator"]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    return frame


def allocate_counts(
    sizes: pd.Series, target: int, rng: np.random.Generator
) -> dict[Any, int]:
    raw = sizes.astype(float) / sizes.sum() * target
    allocation = np.minimum(np.floor(raw).astype(int), sizes.astype(int))
    remaining = target - int(allocation.sum())
    priorities = (
        raw - allocation + pd.Series(rng.random(len(sizes)) * 1e-6, index=sizes.index)
    ).sort_values(ascending=False)
    while remaining:
        for key in priorities.index:
            if allocation.loc[key] < sizes.loc[key]:
                allocation.loc[key] += 1
                remaining -= 1
                if remaining == 0:
                    break
    return {key: int(value) for key, value in allocation.items()}


def stratified_ids(
    metadata: pd.DataFrame, target: int, seed: int
) -> list[int]:
    rng = np.random.default_rng(seed)
    sizes = metadata.groupby("training_stratum").size()
    allocation = allocate_counts(sizes, target, rng)
    selected = []
    for key, group in metadata.groupby("training_stratum", sort=True):
        ids = group.scenario_id.to_numpy(dtype=int)
        rng.shuffle(ids)
        selected.extend(ids[: allocation[key]].tolist())
    rng.shuffle(selected)
    return selected


def repeated_splits(
    metadata: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    canonical = metadata[metadata.is_canonical_layout == 1].copy()
    canonical["training_stratum"] = (
        canonical.load_level.astype(str)
        + "_"
        + canonical.robot_direction.astype(str)
    )
    split_rows = []
    subset_rows = []
    for repeat in range(REPEATS):
        train_ids = stratified_ids(
            canonical,
            CANONICAL_TRAIN_POOL,
            stable_seed(SEED, "canonical-outer", repeat),
        )
        train_set = set(train_ids)
        test_ids = [
            int(value)
            for value in canonical.scenario_id
            if int(value) not in train_set
        ]
        for scenario_id in train_ids:
            split_rows.append(
                {"repeat": repeat, "scenario_id": scenario_id, "split": "train"}
            )
        for scenario_id in test_ids:
            split_rows.append(
                {"repeat": repeat, "scenario_id": scenario_id, "split": "test"}
            )
        local_meta = canonical[canonical.scenario_id.isin(train_ids)]
        for fraction in FRACTIONS:
            target = int(round(CANONICAL_TRAIN_POOL * fraction))
            selected = stratified_ids(
                local_meta,
                target,
                stable_seed(SEED, "canonical-subset", repeat, fraction),
            )
            for scenario_id in selected:
                subset_rows.append(
                    {
                        "repeat": repeat,
                        "training_fraction": fraction,
                        "scenario_id": scenario_id,
                    }
                )
    return pd.DataFrame(split_rows), pd.DataFrame(subset_rows)


def weight_grid() -> list[tuple[float, float, float]]:
    output = []
    for first in range(2, 21):
        for second in range(2, 21 - first):
            third = 20 - first - second
            if third >= 2:
                output.append((first / 20, second / 20, third / 20))
    return output


def select_rows(
    frame: pd.DataFrame,
    scores: np.ndarray,
    method_key: str,
    method: str,
) -> pd.DataFrame:
    scored = frame.copy()
    scored["_score"] = np.asarray(scores, dtype=float)
    indices = []
    for scenario_id, group in scored.groupby("scenario_id", sort=False):
        values = group._score.to_numpy(dtype=float)
        tied = np.flatnonzero(
            np.isclose(values, values.min(), atol=1e-10, rtol=1e-10)
        )
        rng = np.random.default_rng(stable_seed(SEED, "tie", scenario_id, method_key))
        indices.append(group.index[tied[int(rng.integers(0, len(tied)))]])
    chosen = scored.loc[indices].copy().reset_index(drop=True)
    oracle = frame.groupby("scenario_id").realized_total_trip_time.min()
    chosen["oracle_trip_time"] = chosen.scenario_id.map(oracle)
    chosen["trip_time_regret"] = (
        chosen.realized_total_trip_time - chosen.oracle_trip_time
    )
    chosen["oracle_choice"] = chosen.trip_time_regret <= EPS
    chosen["method_key"] = method_key
    chosen["method"] = method
    return chosen


def train_formula(training: pd.DataFrame) -> tuple[float, float, float]:
    values = training[TERM_FEATURES].to_numpy(dtype=float)
    candidates = []
    for weights in weight_grid():
        selected = select_rows(
            training, values @ np.asarray(weights), "candidate", "candidate"
        )
        candidates.append(
            (
                selected.realized_total_trip_time.mean(),
                selected.realized_social_exposure.mean(),
                sum((value - 1 / 3) ** 2 for value in weights),
                weights,
            )
        )
    return min(candidates)[-1]


def train_rf(
    training: pd.DataFrame, features: list[str], seed: int
) -> RandomForestRegressor:
    model = RandomForestRegressor(
        n_estimators=300,
        max_depth=5,
        min_samples_leaf=3,
        max_features=0.8,
        random_state=int(seed % (2**32 - 1)),
        n_jobs=-1,
    )
    model.fit(
        training[features].to_numpy(dtype=float),
        training.realized_total_trip_time.to_numpy(dtype=float),
    )
    return model


def random_selection(test: pd.DataFrame, repeat: int, scope: str) -> pd.DataFrame:
    parts = []
    for random_repeat in range(50):
        rows = []
        for scenario_id, group in test.groupby("scenario_id", sort=False):
            rng = np.random.default_rng(
                stable_seed(SEED, "random", repeat, scope, random_repeat, scenario_id)
            )
            rows.append(group.iloc[int(rng.integers(0, len(group)))])
        parts.append(pd.DataFrame(rows))
    combined = pd.concat(parts, ignore_index=True)
    chosen = combined.groupby("scenario_id", as_index=False).agg(
        realized_total_trip_time=("realized_total_trip_time", "mean"),
        realized_social_exposure=("realized_social_exposure", "mean"),
    )
    oracle = test.groupby("scenario_id").realized_total_trip_time.min()
    chosen["oracle_trip_time"] = chosen.scenario_id.map(oracle)
    chosen["trip_time_regret"] = chosen.realized_total_trip_time - chosen.oracle_trip_time
    chosen["oracle_choice"] = np.nan
    chosen["method_key"] = "random_50"
    chosen["method"] = "Random choice (50-seed mean)"
    return chosen


def evaluate_models(
    test: pd.DataFrame,
    weights: tuple[float, float, float],
    rf_terms: RandomForestRegressor,
    rf_observable: RandomForestRegressor,
) -> list[pd.DataFrame]:
    return [
        select_rows(
            test,
            test[TERM_FEATURES].to_numpy(dtype=float) @ np.asarray(weights),
            "ours_three_term",
            "Ours: unified three-term formula",
        ),
        select_rows(
            test,
            rf_terms.predict(test[TERM_FEATURES].to_numpy(dtype=float)),
            "rf_terms",
            "Random Forest (three formula terms)",
        ),
        select_rows(
            test,
            rf_observable.predict(test[OBSERVABLE_FEATURES].to_numpy(dtype=float)),
            "rf_observable",
            "Random Forest (all one-frame observables)",
        ),
    ]


def metric_record(
    selected: pd.DataFrame,
    repeat: int,
    fraction: float,
    scope: str,
    training_scenarios: int,
) -> dict[str, Any]:
    return {
        "repeat": repeat,
        "training_fraction": fraction,
        "training_scenarios": training_scenarios,
        "test_scope": scope,
        "test_scenarios": selected.scenario_id.nunique(),
        "method_key": selected.method_key.iloc[0],
        "method": selected.method.iloc[0],
        "mean_total_trip_time": selected.realized_total_trip_time.mean(),
        "mean_social_exposure": selected.realized_social_exposure.mean(),
        "mean_oracle_regret": selected.trip_time_regret.mean(),
        "oracle_choice_accuracy": selected.oracle_choice.mean(),
    }


def run_experiment(
    bank: pd.DataFrame,
    splits: pd.DataFrame,
    subsets: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    metric_rows = []
    weight_rows = []
    layout_rows = []
    unseen = bank[bank.is_canonical_layout == 0].copy()
    for repeat in range(REPEATS):
        same_ids = splits[
            (splits.repeat == repeat) & (splits.split == "test")
        ].scenario_id
        same_test = bank[bank.scenario_id.isin(same_ids)].copy()
        for fraction in FRACTIONS:
            train_ids = subsets[
                (subsets.repeat == repeat)
                & np.isclose(subsets.training_fraction, fraction)
            ].scenario_id
            training = bank[bank.scenario_id.isin(train_ids)].copy()
            weights = train_formula(training)
            weight_rows.append(
                {
                    "repeat": repeat,
                    "training_fraction": fraction,
                    "training_scenarios": train_ids.nunique(),
                    "w_movement": weights[0],
                    "w_occupancy": weights[1],
                    "w_context": weights[2],
                }
            )
            rf_terms = train_rf(
                training,
                TERM_FEATURES,
                stable_seed(SEED, "rf-terms", repeat, fraction),
            )
            rf_observable = train_rf(
                training,
                OBSERVABLE_FEATURES,
                stable_seed(SEED, "rf-observable", repeat, fraction),
            )
            for scope, test in (
                ("same_layout", same_test),
                ("unseen_layouts", unseen),
            ):
                outputs = evaluate_models(test, weights, rf_terms, rf_observable)
                if np.isclose(fraction, 1.0):
                    outputs.extend(
                        [
                            random_selection(test, repeat, scope),
                            select_rows(
                                test,
                                test.realized_total_trip_time.to_numpy(dtype=float),
                                "oracle",
                                "Full-information one-step oracle",
                            ),
                        ]
                    )
                metric_rows.extend(
                    metric_record(
                        selected,
                        repeat,
                        fraction,
                        scope,
                        train_ids.nunique(),
                    )
                    for selected in outputs
                )
            if np.isclose(fraction, 1.0):
                for layout_key, layout_test in bank.groupby("layout_key", sort=True):
                    if layout_key == "3cars_2.5m":
                        layout_test = same_test
                    for selected in evaluate_models(
                        layout_test, weights, rf_terms, rf_observable
                    ):
                        record = metric_record(
                            selected,
                            repeat,
                            fraction,
                            "layout",
                            train_ids.nunique(),
                        )
                        record["layout_key"] = layout_key
                        record["elevator_count"] = int(
                            layout_test.elevator_count.iloc[0]
                        )
                        record["door_spacing"] = float(
                            layout_test.door_spacing.iloc[0]
                        )
                        record["layout_seen_in_training"] = int(
                            layout_key == "3cars_2.5m"
                        )
                        layout_rows.append(record)
        print(f"Repeated canonical split {repeat + 1}/{REPEATS}", flush=True)
    return pd.DataFrame(metric_rows), pd.DataFrame(weight_rows), pd.DataFrame(layout_rows)


def mean_ci(values: pd.Series) -> tuple[float, float, float, float]:
    array = values.to_numpy(dtype=float)
    mean = float(array.mean())
    std = float(array.std(ddof=1)) if len(array) > 1 else 0.0
    if len(array) <= 1 or std <= EPS:
        return mean, std, mean, mean
    half = float(student_t.ppf(0.975, len(array) - 1) * std / math.sqrt(len(array)))
    return mean, std, mean - half, mean + half


def aggregate(
    frame: pd.DataFrame,
    group_columns: list[str],
    metrics: list[str],
) -> pd.DataFrame:
    rows = []
    for keys, group in frame.groupby(group_columns, sort=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        record = dict(zip(group_columns, keys))
        record["repeats"] = group.repeat.nunique()
        record["training_scenarios"] = group.training_scenarios.mean()
        record["test_scenarios"] = group.test_scenarios.mean()
        for metric in metrics:
            mean, std, low, high = mean_ci(group[metric])
            record[f"{metric}_mean"] = mean
            record[f"{metric}_std"] = std
            record[f"{metric}_ci_low"] = low
            record[f"{metric}_ci_high"] = high
        rows.append(record)
    return pd.DataFrame(rows)


def paired_comparisons(metrics: pd.DataFrame) -> pd.DataFrame:
    rows = []
    core = metrics[metrics.method_key.isin(
        ["ours_three_term", "rf_terms", "rf_observable"]
    )]
    for (scope, fraction), local in core.groupby(
        ["test_scope", "training_fraction"]
    ):
        pivot = local.pivot(
            index="repeat", columns="method_key", values="mean_total_trip_time"
        )
        for comparator in ("rf_terms", "rf_observable"):
            delta = pivot[comparator] - pivot.ours_three_term
            mean, std, low, high = mean_ci(delta)
            rows.append(
                {
                    "test_scope": scope,
                    "training_fraction": fraction,
                    "comparison": f"ours_favorable_vs_{comparator}",
                    "mean_delta_seconds": mean,
                    "std_delta_seconds": std,
                    "ci_low": low,
                    "ci_high": high,
                    "repeats": len(delta),
                }
            )
    return pd.DataFrame(rows)


def generalization_gaps(metrics: pd.DataFrame) -> pd.DataFrame:
    core = metrics[metrics.method_key.isin(
        ["ours_three_term", "rf_terms", "rf_observable"]
    )]
    pivot = core.pivot_table(
        index=["repeat", "training_fraction", "method_key", "method"],
        columns="test_scope",
        values="mean_total_trip_time",
    ).reset_index()
    pivot["unseen_minus_same_seconds"] = (
        pivot.unseen_layouts - pivot.same_layout
    )
    return aggregate(
        pivot.rename(columns={"unseen_minus_same_seconds": "gap"}).assign(
            training_scenarios=np.nan,
            test_scenarios=np.nan,
        ),
        ["training_fraction", "method_key", "method"],
        ["gap"],
    )


def save_figures(
    output_dir: Path,
    summary: pd.DataFrame,
    layout_summary: pd.DataFrame,
    gaps: pd.DataFrame,
) -> None:
    figures = output_dir / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    colors = {
        "ours_three_term": "#0072B2",
        "rf_terms": "#009E73",
        "rf_observable": "#D55E00",
    }
    labels = {
        "ours_three_term": "Ours three-term",
        "rf_terms": "RF: three terms",
        "rf_observable": "RF: observables",
    }
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    for scope, title, filename in (
        ("same_layout", "Held-out canonical layout", "figure_1_same_layout_curve"),
        ("unseen_layouts", "Eight unseen layouts", "figure_2_unseen_layout_curve"),
    ):
        fig, ax = plt.subplots(figsize=(8.6, 5.2))
        local = summary[
            (summary.test_scope == scope) & summary.method_key.isin(colors)
        ]
        for key, group in local.groupby("method_key"):
            group = group.sort_values("training_fraction")
            mean = group.mean_total_trip_time_mean
            ax.errorbar(
                100 * group.training_fraction,
                mean,
                yerr=[
                    mean - group.mean_total_trip_time_ci_low,
                    group.mean_total_trip_time_ci_high - mean,
                ],
                marker="o",
                linewidth=2,
                capsize=4,
                color=colors[key],
                label=labels[key],
            )
        ax.set_xticks([10, 20, 50, 100])
        ax.set_xlabel(
            f"Fraction of canonical {CANONICAL_TRAIN_POOL}-scene training pool (%)"
        )
        ax.set_ylabel("Mean trip time (s)")
        ax.set_title(title)
        ax.grid(alpha=0.25)
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(figures / f"{filename}.png", dpi=300)
        fig.savefig(figures / f"{filename}.pdf")
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(11.0, 5.6))
    layout_order = [f"{count}cars_{spacing:.1f}m" for count, spacing in LAYOUTS]
    x = np.arange(len(layout_order))
    width = 0.25
    for offset, key in zip((-width, 0.0, width), colors):
        group = layout_summary[layout_summary.method_key == key].set_index(
            "layout_key"
        ).loc[layout_order]
        ax.bar(
            x + offset,
            group.mean_total_trip_time_mean,
            width=width,
            color=colors[key],
            label=labels[key],
            yerr=[
                group.mean_total_trip_time_mean
                - group.mean_total_trip_time_ci_low,
                group.mean_total_trip_time_ci_high
                - group.mean_total_trip_time_mean,
            ],
            capsize=3,
        )
    tick_labels = [
        f"{count} cars\n{spacing:.1f} m" + ("*" if (count, spacing) == CANONICAL_LAYOUT else "")
        for count, spacing in LAYOUTS
    ]
    ax.set_xticks(x, tick_labels)
    ax.set_ylabel("Mean trip time (s)")
    ax.set_title("Transfer from the canonical layout at 100% training data")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(figures / "figure_3_per_layout_generalization.png", dpi=300)
    fig.savefig(figures / "figure_3_per_layout_generalization.pdf")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.6, 5.2))
    for key, group in gaps.groupby("method_key"):
        group = group.sort_values("training_fraction")
        mean = group.gap_mean
        ax.errorbar(
            100 * group.training_fraction,
            mean,
            yerr=[mean - group.gap_ci_low, group.gap_ci_high - mean],
            marker="o",
            linewidth=2,
            capsize=4,
            color=colors[key],
            label=labels[key],
        )
    ax.axhline(0.0, color="#555555", linewidth=1)
    ax.set_xticks([10, 20, 50, 100])
    ax.set_xlabel(
        f"Fraction of canonical {CANONICAL_TRAIN_POOL}-scene training pool (%)"
    )
    ax.set_ylabel("Unseen minus canonical trip time (s)")
    ax.set_title("Layout generalization gap")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(figures / "figure_4_generalization_gap.png", dpi=300)
    fig.savefig(figures / "figure_4_generalization_gap.pdf")
    plt.close(fig)


def markdown_table(frame: pd.DataFrame, columns: list[str]) -> str:
    return frame[columns].to_markdown(index=False, floatfmt=".4f")


def write_report(
    output_dir: Path,
    summary: pd.DataFrame,
    pairs: pd.DataFrame,
    layout_summary: pd.DataFrame,
    gaps: pd.DataFrame,
    weights: pd.DataFrame,
    audit: dict[str, Any],
) -> None:
    weight_summary = (
        weights.groupby("training_fraction", as_index=False)[
            ["w_movement", "w_occupancy", "w_context"]
        ]
        .agg(["mean", "std"])
    )
    weight_summary.columns = [
        "training_fraction",
        "w_movement_mean",
        "w_movement_std",
        "w_occupancy_mean",
        "w_occupancy_std",
        "w_context_mean",
        "w_context_std",
    ]
    core_summary = summary[summary.method_key.isin(
        ["ours_three_term", "rf_terms", "rf_observable"]
    )]
    pair_index = pairs.set_index(
        ["test_scope", "training_fraction", "comparison"]
    )
    summary_index = summary.set_index(
        ["test_scope", "training_fraction", "method_key"]
    )
    fraction_sizes = [int(round(CANONICAL_TRAIN_POOL * value)) for value in FRACTIONS]
    weight_index = weight_summary.set_index("training_fraction")

    def paired_interpretation(scope: str, comparison: str, baseline: str) -> str:
        row = pair_index.loc[(scope, 1.0, comparison)]
        delta = float(row["mean_delta_seconds"])
        low = float(row["ci_low"])
        high = float(row["ci_high"])
        scope_name = "同布局" if scope == "same_layout" else "未见布局"
        if low > 0.0:
            conclusion = "Ours显著更快"
        elif high < 0.0:
            conclusion = "Ours显著更慢"
        else:
            conclusion = "差异不显著"
        return (
            f"- {scope_name}100%训练量：Ours相对{baseline}的有利差值为"
            f"{delta:.2f}秒，95%置信区间[{low:.2f}, {high:.2f}]秒，{conclusion}。"
        )

    interpretation_lines = "\n".join(
        [
            paired_interpretation(
                "same_layout", "ours_favorable_vs_rf_terms", "三项RF"
            ),
            paired_interpretation(
                "same_layout", "ours_favorable_vs_rf_observable", "全特征RF"
            ),
            paired_interpretation(
                "unseen_layouts", "ours_favorable_vs_rf_terms", "三项RF"
            ),
            paired_interpretation(
                "unseen_layouts", "ours_favorable_vs_rf_observable", "全特征RF"
            ),
        ]
    )
    first_fraction = FRACTIONS[0]
    last_fraction = FRACTIONS[-1]
    report = f"""# 仅在3梯2.5米布局训练的排队泛化实验

## 1. 实验协议

- 训练布局固定为3部电梯、门中心距2.5米；
- 该布局生成{CANONICAL_SCENES}个场景，每次重复取{CANONICAL_TRAIN_POOL}个训练池、{CANONICAL_TEST_SIZE}个同布局测试；
- 训练比例10%、20%、50%、100%分别使用{fraction_sizes[0]}、{fraction_sizes[1]}、{fraction_sizes[2]}、{fraction_sizes[3]}个场景；
- 泛化测试包含其余8种电梯数量—门距组合，每种{GENERALIZATION_SCENES_PER_LAYOUT}场，共{GENERALIZATION_TEST_SIZE}场；
- 共10次重复分层划分；测试标签不参与权重或模型拟合；
- Random Forest结构预先固定，全部模型只接触训练布局。

## 2. 同布局测试

{markdown_table(core_summary[core_summary.test_scope == 'same_layout'], ['training_fraction', 'method', 'mean_total_trip_time_mean', 'mean_total_trip_time_std', 'mean_total_trip_time_ci_low', 'mean_total_trip_time_ci_high', 'repeats'])}

![同布局曲线](figures/figure_1_same_layout_curve.png)

## 3. 未见布局泛化测试

{markdown_table(core_summary[core_summary.test_scope == 'unseen_layouts'], ['training_fraction', 'method', 'mean_total_trip_time_mean', 'mean_total_trip_time_std', 'mean_total_trip_time_ci_low', 'mean_total_trip_time_ci_high', 'repeats'])}

![未见布局曲线](figures/figure_2_unseen_layout_curve.png)

100%训练量下包含随机和不可部署Oracle的完整比较：

{markdown_table(summary[np.isclose(summary.training_fraction, 1.0)], ['test_scope', 'method', 'mean_total_trip_time_mean', 'mean_total_trip_time_std', 'mean_total_trip_time_ci_low', 'mean_total_trip_time_ci_high'])}

## 4. 与学习模型的配对差异

正差值表示Ours耗时更短：

{markdown_table(pairs, ['test_scope', 'training_fraction', 'comparison', 'mean_delta_seconds', 'std_delta_seconds', 'ci_low', 'ci_high', 'repeats'])}

## 5. 各布局结果

星号表示唯一训练布局：

{markdown_table(layout_summary, ['layout_key', 'layout_seen_in_training', 'method', 'mean_total_trip_time_mean', 'mean_total_trip_time_std', 'mean_total_trip_time_ci_low', 'mean_total_trip_time_ci_high', 'test_scenarios'])}

![逐布局泛化](figures/figure_3_per_layout_generalization.png)

## 6. 泛化差值

定义为未见布局平均耗时减去同布局平均耗时。它同时受到各测试场景难度影响，主要用于比较三种方法随训练量的变化，不能单独解释成纯域偏移因果效应。

{markdown_table(gaps, ['training_fraction', 'method', 'gap_mean', 'gap_std', 'gap_ci_low', 'gap_ci_high', 'repeats'])}

![泛化差值](figures/figure_4_generalization_gap.png)

## 7. 权重稳定性

{markdown_table(weight_summary, list(weight_summary.columns))}

## 8. 审计

- 总物理场景：{audit['total_scenarios']}；内容哈希唯一：{audit['unique_content_hashes']}；
- 训练布局场景：{audit['canonical_scenarios']}；泛化测试场景：{audit['unseen_scenarios']}；
- 所有训练子集均只包含3梯2.5米布局：{audit['training_is_canonical_only']}；
- 同布局训练/测试交集始终为0：{audit['all_same_layout_splits_disjoint']}；
- 泛化测试与任何训练场景交集为0：{audit['all_unseen_disjoint']}；
- 训练量严格为{'/'.join(map(str, fraction_sizes))}：{audit['fraction_sizes_valid']}；
- 候选门仿真完成率：{audit['completion_rate']:.1%}。

十次重复共享同一组{GENERALIZATION_TEST_SIZE}场未见布局物理测试，置信区间主要反映训练抽样和模型随机性；逐布局有{GENERALIZATION_SCENES_PER_LAYOUT}个物理场景，分层结果与{GENERALIZATION_TEST_SIZE}场未见布局总体结果应结合解释。

## 9. 结果解释

- 100%训练量时，同布局Ours平均耗时为{summary_index.loc[('same_layout', 1.0, 'ours_three_term'), 'mean_total_trip_time_mean']:.2f}秒，未见布局为{summary_index.loc[('unseen_layouts', 1.0, 'ours_three_term'), 'mean_total_trip_time_mean']:.2f}秒。
{interpretation_lines}
- 平均权重从{fraction_sizes[0]}场训练时的$({weight_index.loc[first_fraction, 'w_movement_mean']:.3f}, {weight_index.loc[first_fraction, 'w_occupancy_mean']:.3f}, {weight_index.loc[first_fraction, 'w_context_mean']:.3f})$变为{fraction_sizes[-1]}场训练时的$({weight_index.loc[last_fraction, 'w_movement_mean']:.3f}, {weight_index.loc[last_fraction, 'w_occupancy_mean']:.3f}, {weight_index.loc[last_fraction, 'w_context_mean']:.3f})$。权重变化反映不同样本量下开发集排序风险的最优折中，不能把单次最优值解释为普适常数。
- 该实验的核心问题是：结构化公式在目标布局内是否具有低样本优势，以及只在3梯2.5米训练后能否迁移到电梯数量和门距均变化的布局。最终结论应以配对置信区间为准，而不是只比较均值名次。
"""
    (output_dir / "REPORT.md").write_text(report, encoding="utf-8")


def main() -> None:
    global CANONICAL_SCENES
    global GENERALIZATION_SCENES_PER_LAYOUT
    global CANONICAL_TRAIN_POOL
    global CANONICAL_TEST_SIZE
    global GENERALIZATION_TEST_SIZE
    args = parse_args()
    CANONICAL_SCENES = args.canonical_scenes
    GENERALIZATION_SCENES_PER_LAYOUT = args.generalization_scenes_per_layout
    CANONICAL_TRAIN_POOL = args.canonical_train_pool
    CANONICAL_TEST_SIZE = args.canonical_test_size
    GENERALIZATION_TEST_SIZE = (
        (len(LAYOUTS) - 1) * GENERALIZATION_SCENES_PER_LAYOUT
    )
    if CANONICAL_TRAIN_POOL + CANONICAL_TEST_SIZE != CANONICAL_SCENES:
        raise ValueError(
            "canonical train pool plus test size must equal canonical scenes"
        )
    if min(
        int(round(CANONICAL_TRAIN_POOL * fraction)) for fraction in FRACTIONS
    ) < 1:
        raise ValueError("smallest training fraction must contain at least one scene")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    total_scenes = CANONICAL_SCENES + GENERALIZATION_TEST_SIZE
    bank = build_bank(
        args.output_dir / f"queue_{total_scenes}_scene_counterfactuals.csv",
        args.workers,
        args.force,
    )
    metadata = bank.drop_duplicates("scenario_id")
    splits, subsets = repeated_splits(metadata)
    metrics, weights, layout_metrics = run_experiment(bank, splits, subsets)

    summary = aggregate(
        metrics,
        ["test_scope", "training_fraction", "method_key", "method"],
        ["mean_total_trip_time", "mean_social_exposure", "mean_oracle_regret"],
    )
    pairs = paired_comparisons(metrics)
    layout_summary = aggregate(
        layout_metrics,
        [
            "layout_key",
            "elevator_count",
            "door_spacing",
            "layout_seen_in_training",
            "method_key",
            "method",
        ],
        ["mean_total_trip_time", "mean_social_exposure", "mean_oracle_regret"],
    )
    gaps = generalization_gaps(metrics)

    expected_sizes = {
        fraction: int(round(CANONICAL_TRAIN_POOL * fraction))
        for fraction in FRACTIONS
    }
    observed_sizes = (
        subsets.groupby(["repeat", "training_fraction"])
        .scenario_id.nunique()
        .to_dict()
    )
    overlaps = []
    unseen_ids = set(metadata[metadata.is_canonical_layout == 0].scenario_id)
    unseen_overlaps = []
    for repeat in range(REPEATS):
        local = splits[splits.repeat == repeat]
        train_ids = set(local[local.split == "train"].scenario_id)
        test_ids = set(local[local.split == "test"].scenario_id)
        overlaps.append(len(train_ids & test_ids))
        unseen_overlaps.append(len(train_ids & unseen_ids))
    training_subset_ids = set(subsets.scenario_id)
    training_is_canonical = metadata[
        metadata.scenario_id.isin(training_subset_ids)
    ].is_canonical_layout.eq(1).all()
    audit = {
        "seed": SEED,
        "repeats": REPEATS,
        "total_scenarios": int(metadata.scenario_id.nunique()),
        "unique_content_hashes": int(metadata.scenario_content_hash.nunique()),
        "canonical_scenarios": int(metadata.is_canonical_layout.sum()),
        "unseen_scenarios": int((metadata.is_canonical_layout == 0).sum()),
        "layout_counts": metadata.layout_key.value_counts().sort_index().to_dict(),
        "load_counts": metadata.load_level.value_counts().sort_index().to_dict(),
        "traffic_counts": metadata.traffic_regime.value_counts().sort_index().to_dict(),
        "direction_counts": metadata.robot_direction.value_counts().sort_index().to_dict(),
        "training_is_canonical_only": bool(training_is_canonical),
        "all_same_layout_splits_disjoint": all(value == 0 for value in overlaps),
        "all_unseen_disjoint": all(value == 0 for value in unseen_overlaps),
        "fraction_sizes_valid": all(
            observed_sizes[(repeat, fraction)] == expected_sizes[fraction]
            for repeat in range(REPEATS)
            for fraction in FRACTIONS
        ),
        "completion_rate": float(bank.completed.mean()),
    }

    outputs = {
        "queue_repeat_metrics.csv": metrics,
        "queue_scope_summary.csv": summary,
        "queue_paired_comparisons.csv": pairs,
        "queue_layout_repeat_metrics.csv": layout_metrics,
        "queue_layout_summary.csv": layout_summary,
        "queue_generalization_gap.csv": gaps,
        "queue_weight_replicates.csv": weights,
        "queue_split_assignments.csv": splits,
        "queue_training_subsets.csv": subsets,
    }
    for filename, frame in outputs.items():
        frame.to_csv(args.output_dir / filename, index=False)
    (args.output_dir / "validation_checks.json").write_text(
        json.dumps(jsonable(audit), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    save_figures(args.output_dir, summary, layout_summary, gaps)
    write_report(
        args.output_dir,
        summary,
        pairs,
        layout_summary,
        gaps,
        weights,
        audit,
    )
    print("Scope summary")
    print(summary.to_string(index=False))
    print("Report:", args.output_dir / "REPORT.md")


if __name__ == "__main__":
    main()
