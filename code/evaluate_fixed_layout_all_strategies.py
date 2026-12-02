#!/usr/bin/env python3
"""Evaluate every retained comparison strategy on the fixed deployment layout.

The script reuses the frozen 350-scene counterfactual bank but evaluates only
the 150 target-layout scenes (3 elevators, 2.5 m spacing).  Each of ten repeats
uses the archived 120/30 stratified split.  No unseen-layout result is loaded
into the comparison.
"""

from __future__ import annotations

import hashlib
import json
import math
import warnings
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from scipy.stats import t as student_t
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "queue_canonical_generalization_350_v1"
OUTPUT = ROOT / "fixed_layout_all_strategy_results_v1"
OVERLEAF_FIGURES = ROOT / "iros_latex_template_2026" / "overleaf_ready" / "figures"
SEED = 20260917
EPS = 1e-12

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

LABELS = {
    "oracle": "Full-information oracle",
    "ours_three_term": "Ours: three terms",
    "without_movement": "Ablation: terms 2+3",
    "without_occupancy": "Ablation: terms 1+3",
    "without_context": "Ablation: terms 1+2",
    "movement_only": "Term 1 only / nearest door",
    "occupancy_only": "Term 2 only / shortest queue",
    "context_only": "Term 3 only / min. context cost",
    "minimax": "Minimax of three terms",
    "nearest_car": "Nearest car floor",
    "random_50": "Random choice (50-seed mean)",
    "ridge_observable": "Ridge: all observables",
    "rf_terms": "Random forest: three terms",
    "rf_observable": "Random forest: all observables",
    "gradient_boosting_observable": "Gradient boosting: all observables",
    "mlp_observable": "MLP: all observables",
    "pairwise_ltr_observable": "Pairwise linear LTR: all observables",
}

# Compact labels are used only on the paper figures.  The report tables retain
# the complete strategy names above.
SHORT_LABELS = {
    "oracle": "Oracle",
    "ours_three_term": "Ours",
    "without_movement": "w/o T1",
    "without_occupancy": "w/o T2",
    "without_context": "w/o T3",
    "movement_only": "T1 only",
    "occupancy_only": "T2 only",
    "context_only": "T3 only",
    "minimax": "Minimax",
    "nearest_car": "Near-car",
    "random_50": "Random",
    "ridge_observable": "Ridge",
    "rf_terms": "RF-Terms",
    "rf_observable": "RF-Obs",
    "gradient_boosting_observable": "GBDT",
    "mlp_observable": "MLP",
    "pairwise_ltr_observable": "LTR",
}

CATEGORIES = {
    "oracle": "Reference",
    "ours_three_term": "Ours",
    "without_movement": "Ablation",
    "without_occupancy": "Ablation",
    "without_context": "Ablation",
    "movement_only": "Single-term / heuristic",
    "occupancy_only": "Single-term / heuristic",
    "context_only": "Single-term / heuristic",
    "minimax": "Single-term / heuristic",
    "nearest_car": "Single-term / heuristic",
    "random_50": "Reference",
    "ridge_observable": "Learning baseline",
    "rf_terms": "Learning baseline",
    "rf_observable": "Learning baseline",
    "gradient_boosting_observable": "Learning baseline",
    "mlp_observable": "Learning baseline",
    "pairwise_ltr_observable": "Learning baseline",
}

CATEGORY_COLORS = {
    "Ours": "#0067A5",
    "Ablation": "#5B8FF9",
    "Single-term / heuristic": "#9270CA",
    "Learning baseline": "#2A9D8F",
    "Reference": "#8A8A8A",
}


def stable_seed(*parts: object) -> int:
    digest = hashlib.sha256(":".join(map(str, parts)).encode()).digest()
    return int.from_bytes(digest[:8], "little") % (2**63 - 1)


def mean_ci(values: pd.Series) -> tuple[float, float, float, float]:
    array = values.to_numpy(dtype=float)
    mean = float(array.mean())
    std = float(array.std(ddof=1)) if len(array) > 1 else 0.0
    if len(array) <= 1 or std <= EPS:
        return mean, std, mean, mean
    half = float(student_t.ppf(0.975, len(array) - 1) * std / math.sqrt(len(array)))
    return mean, std, mean - half, mean + half


def pairwise_training_data(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    differences: list[np.ndarray] = []
    labels: list[int] = []
    for _, group in frame.groupby("scenario_id", sort=False):
        x = group[OBSERVABLE_FEATURES].to_numpy(dtype=float)
        y = group.realized_total_trip_time.to_numpy(dtype=float)
        for first in range(len(group)):
            for second in range(first + 1, len(group)):
                gap = y[first] - y[second]
                if abs(gap) <= EPS:
                    continue
                first_better = gap < 0.0
                diff = x[first] - x[second]
                differences.extend([diff, -diff])
                labels.extend([int(first_better), int(not first_better)])
    return np.asarray(differences, dtype=float), np.asarray(labels, dtype=int)


def build_learning_model(key: str, seed: int):
    seed = int(seed % (2**32 - 1))
    if key in {"rf_terms", "rf_observable"}:
        return RandomForestRegressor(
            n_estimators=300,
            min_samples_leaf=2,
            max_features=0.8,
            random_state=seed,
            n_jobs=-1,
        )
    if key == "ridge_observable":
        return Pipeline(
            [("scale", StandardScaler()), ("model", Ridge(alpha=0.01))]
        )
    if key == "gradient_boosting_observable":
        return HistGradientBoostingRegressor(
            learning_rate=0.03,
            max_leaf_nodes=15,
            l2_regularization=0.0,
            max_iter=300,
            random_state=seed,
        )
    if key == "mlp_observable":
        regressor = Pipeline(
            [
                ("scale", StandardScaler()),
                (
                    "model",
                    MLPRegressor(
                        hidden_layer_sizes=(32, 16),
                        alpha=0.01,
                        learning_rate_init=0.003,
                        max_iter=2000,
                        early_stopping=True,
                        validation_fraction=0.15,
                        n_iter_no_change=50,
                        random_state=seed,
                    ),
                ),
            ]
        )
        return TransformedTargetRegressor(
            regressor=regressor, transformer=StandardScaler()
        )
    if key == "pairwise_ltr_observable":
        return Pipeline(
            [
                ("scale", StandardScaler()),
                (
                    "model",
                    LogisticRegression(
                        C=10.0,
                        max_iter=3000,
                        solver="lbfgs",
                        random_state=seed,
                    ),
                ),
            ]
        )
    raise KeyError(key)


def fit_and_predict(key: str, training: pd.DataFrame, test: pd.DataFrame, seed: int) -> tuple[np.ndarray, bool]:
    model = build_learning_model(key, seed)
    features = TERM_FEATURES if key == "rf_terms" else OBSERVABLE_FEATURES
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        if key == "pairwise_ltr_observable":
            x, y = pairwise_training_data(training)
            model.fit(x, y)
            prediction = model.decision_function(
                test[OBSERVABLE_FEATURES].to_numpy(dtype=float)
            )
            return np.asarray(prediction, dtype=float), False
        model.fit(
            training[features].to_numpy(dtype=float),
            training.realized_total_trip_time.to_numpy(dtype=float),
        )
        prediction = model.predict(test[features].to_numpy(dtype=float))
        return np.asarray(prediction, dtype=float), True


def evaluate_data_efficiency() -> pd.DataFrame:
    """Retrain every learning baseline on the archived nested subsets.

    Ours and the two forest baselines are read from the original experiment so
    their published values remain bit-for-bit unchanged.  Ridge, GBDT, MLP,
    and pairwise LTR use the same ten test folds and the exact same 12/24/60/120
    scene training subsets.
    """
    bank = pd.read_csv(SOURCE / "queue_350_scene_counterfactuals.csv")
    bank = bank[bank.is_canonical_layout.eq(1)].copy()
    splits = pd.read_csv(SOURCE / "queue_split_assignments.csv")
    subsets = pd.read_csv(SOURCE / "queue_training_subsets.csv")
    archived = pd.read_csv(SOURCE / "queue_repeat_metrics.csv")
    archived = archived[
        (archived.test_scope == "same_layout")
        & archived.method_key.isin(
            {"ours_three_term", "rf_terms", "rf_observable"}
        )
    ].copy()

    records: list[dict[str, object]] = []
    learned_keys = (
        "ridge_observable",
        "gradient_boosting_observable",
        "mlp_observable",
        "pairwise_ltr_observable",
    )
    for repeat in range(10):
        test_ids = splits[
            (splits.repeat == repeat) & (splits.split == "test")
        ].scenario_id
        test = bank[bank.scenario_id.isin(test_ids)].copy()
        for fraction in (0.10, 0.20, 0.50, 1.00):
            train_ids = subsets[
                (subsets.repeat == repeat)
                & np.isclose(subsets.training_fraction, fraction)
            ].scenario_id
            training = bank[bank.scenario_id.isin(train_ids)].copy()

            original = archived[
                (archived.repeat == repeat)
                & np.isclose(archived.training_fraction, fraction)
            ]
            for row in original.itertuples(index=False):
                records.append(
                    {
                        "repeat": repeat,
                        "training_fraction": fraction,
                        "training_scenarios": len(train_ids),
                        "method_key": row.method_key,
                        "method": LABELS[row.method_key],
                        "mean_total_trip_time": float(row.mean_total_trip_time),
                        "mean_social_exposure": float(row.mean_social_exposure),
                    }
                )

            for key in learned_keys:
                score, minimize = fit_and_predict(
                    key,
                    training,
                    test,
                    stable_seed(SEED, "model", repeat, key),
                )
                selected = select_rows(
                    test, score, minimize, f"{key}_{fraction:.2f}"
                )
                records.append(
                    {
                        "repeat": repeat,
                        "training_fraction": fraction,
                        "training_scenarios": len(train_ids),
                        "method_key": key,
                        "method": LABELS[key],
                        "mean_total_trip_time": float(
                            selected.realized_total_trip_time.mean()
                        ),
                        "mean_social_exposure": float(
                            selected.realized_social_exposure.mean()
                        ),
                    }
                )
    return pd.DataFrame(records)


def summarize_data_efficiency(repeats: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for (fraction, training_scenarios, key, method), group in repeats.groupby(
        ["training_fraction", "training_scenarios", "method_key", "method"],
        sort=False,
    ):
        mean, std, low, high = mean_ci(group.mean_total_trip_time)
        rows.append(
            {
                "training_fraction": fraction,
                "training_scenarios": training_scenarios,
                "method_key": key,
                "method": method,
                "repeats": len(group),
                "mean_total_trip_time_mean": mean,
                "mean_total_trip_time_std": std,
                "mean_total_trip_time_ci_low": low,
                "mean_total_trip_time_ci_high": high,
            }
        )
    return pd.DataFrame(rows).sort_values(
        ["training_fraction", "mean_total_trip_time_mean"]
    )


def select_rows(frame: pd.DataFrame, scores: np.ndarray, minimize: bool, key: str) -> pd.DataFrame:
    scored = frame.copy()
    scored["_score"] = np.asarray(scores, dtype=float)
    rows = []
    for scenario_id, group in scored.groupby("scenario_id", sort=False):
        values = group._score.to_numpy(dtype=float)
        optimum = values.min() if minimize else values.max()
        tied = np.flatnonzero(np.isclose(values, optimum, atol=1e-10, rtol=1e-10))
        rng = np.random.default_rng(stable_seed(SEED, "tie", scenario_id, key))
        rows.append(group.iloc[tied[int(rng.integers(0, len(tied)))]])
    return pd.DataFrame(rows)


def add_record(records: list[dict[str, object]], repeat: int, key: str, selected: pd.DataFrame) -> None:
    records.append(
        {
            "repeat": repeat,
            "method_key": key,
            "method": LABELS[key],
            "category": CATEGORIES[key],
            "mean_total_trip_time": float(selected.realized_total_trip_time.mean()),
            "mean_social_exposure": float(selected.realized_social_exposure.mean()),
        }
    )


def evaluate() -> pd.DataFrame:
    bank = pd.read_csv(SOURCE / "queue_350_scene_counterfactuals.csv")
    bank = bank[bank.is_canonical_layout.eq(1)].copy()
    splits = pd.read_csv(SOURCE / "queue_split_assignments.csv")
    weights = pd.read_csv(SOURCE / "queue_weight_replicates.csv")
    weights = weights[np.isclose(weights.training_fraction, 1.0)].set_index("repeat")
    archived = pd.read_csv(SOURCE / "queue_repeat_metrics.csv")
    archived = archived[
        (archived.test_scope == "same_layout")
        & np.isclose(archived.training_fraction, 1.0)
    ].set_index(["repeat", "method_key"])

    records: list[dict[str, object]] = []
    for repeat in range(10):
        train_ids = splits[(splits.repeat == repeat) & (splits.split == "train")].scenario_id
        test_ids = splits[(splits.repeat == repeat) & (splits.split == "test")].scenario_id
        training = bank[bank.scenario_id.isin(train_ids)].copy()
        test = bank[bank.scenario_id.isin(test_ids)].copy()
        weight = weights.loc[repeat, ["w_movement", "w_occupancy", "w_context"]].to_numpy(dtype=float)
        terms = test[TERM_FEATURES].to_numpy(dtype=float)
        formula_scores = {
            "ours_three_term": terms @ weight,
            "without_movement": terms @ np.array([0.0, weight[1], weight[2]]),
            "without_occupancy": terms @ np.array([weight[0], 0.0, weight[2]]),
            "without_context": terms @ np.array([weight[0], weight[1], 0.0]),
            "movement_only": terms[:, 0],
            "occupancy_only": terms[:, 1],
            "context_only": terms[:, 2],
            "minimax": terms.max(axis=1),
            "nearest_car": test.car_floor_distance_norm.to_numpy(dtype=float),
        }
        for key, score in formula_scores.items():
            add_record(records, repeat, key, select_rows(test, score, True, key))

        for key in (
            "ridge_observable",
            "gradient_boosting_observable",
            "mlp_observable",
            "pairwise_ltr_observable",
        ):
            score, minimize = fit_and_predict(
                key, training, test, stable_seed(SEED, "model", repeat, key)
            )
            add_record(records, repeat, key, select_rows(test, score, minimize, key))

        for key in ("rf_terms", "rf_observable", "random_50", "oracle"):
            row = archived.loc[(repeat, key)]
            records.append(
                {
                    "repeat": repeat,
                    "method_key": key,
                    "method": LABELS[key],
                    "category": CATEGORIES[key],
                    "mean_total_trip_time": float(row.mean_total_trip_time),
                    "mean_social_exposure": float(row.mean_social_exposure),
                }
            )
    return pd.DataFrame(records)


def summarize(repeats: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for (key, method, category), group in repeats.groupby(
        ["method_key", "method", "category"], sort=False
    ):
        trip_mean, trip_std, trip_low, trip_high = mean_ci(group.mean_total_trip_time)
        social_mean, social_std, social_low, social_high = mean_ci(group.mean_social_exposure)
        rows.append(
            {
                "method_key": key,
                "method": method,
                "category": category,
                "mean_total_trip_time": trip_mean,
                "trip_time_std": trip_std,
                "trip_time_ci_low": trip_low,
                "trip_time_ci_high": trip_high,
                "mean_social_exposure": social_mean,
                "social_exposure_std": social_std,
                "social_exposure_ci_low": social_low,
                "social_exposure_ci_high": social_high,
            }
        )
    summary = pd.DataFrame(rows).sort_values("mean_total_trip_time").reset_index(drop=True)

    pivot = repeats.pivot(index="repeat", columns="method_key", values="mean_total_trip_time")
    pairs = []
    for key in summary.method_key:
        delta = pivot[key] - pivot.ours_three_term
        mean, std, low, high = mean_ci(delta)
        pairs.append(
            {
                "method_key": key,
                "method": LABELS[key],
                "category": CATEGORIES[key],
                "comparator_minus_ours": mean,
                "std": std,
                "ci_low": low,
                "ci_high": high,
            }
        )
    return summary, pd.DataFrame(pairs).sort_values("comparator_minus_ours")


def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.2,
            "axes.labelsize": 9,
            "axes.titlesize": 10,
            "axes.titleweight": "bold",
            "xtick.labelsize": 8,
            "ytick.labelsize": 7.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "grid.color": "#D9D9D9",
            "grid.linewidth": 0.6,
            "grid.alpha": 0.75,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def save_figure(fig: plt.Figure, stem: str) -> None:
    for folder in (OUTPUT / "figures", OVERLEAF_FIGURES):
        folder.mkdir(parents=True, exist_ok=True)
        fig.savefig(folder / f"{stem}.png", dpi=400, bbox_inches="tight")
        fig.savefig(folder / f"{stem}.pdf", bbox_inches="tight")
        fig.savefig(folder / f"{stem}.svg", bbox_inches="tight")
    plt.close(fig)


def plot_all(summary: pd.DataFrame, pairs: pd.DataFrame) -> None:
    configure_style()
    for frame, value, low, high, xlabel, title, stem, zero_line in (
        (
            summary,
            "mean_total_trip_time",
            "trip_time_ci_low",
            "trip_time_ci_high",
            "Time to target floor (s)",
            "Lobby-selection performance",
            "lobby_task_performance",
            False,
        ),
        (
            pairs[pairs.method_key != "ours_three_term"].reset_index(drop=True),
            "comparator_minus_ours",
            "ci_low",
            "ci_high",
            "Comparator $-$ Ours (s)",
            "Lobby-selection paired effects",
            "lobby_paired_effects",
            True,
        ),
    ):
        ordered = frame.sort_values(value).reset_index(drop=True)
        fig, ax = plt.subplots(figsize=(7.16, 3.10))
        x = np.arange(len(ordered))
        for index, row in ordered.iterrows():
            color = CATEGORY_COLORS[str(row.category)]
            marker_size = 7.2 if row.method_key == "ours_three_term" else 5.4
            ax.errorbar(
                x[index],
                row[value],
                yerr=[[row[value] - row[low]], [row[high] - row[value]]],
                fmt="o",
                markersize=marker_size,
                markeredgecolor="white",
                markeredgewidth=0.7,
                color=color,
                ecolor=color,
                elinewidth=1.8 if row.method_key == "ours_three_term" else 1.15,
                capsize=2.6,
                zorder=3,
            )
            if zero_line:
                point_label = f"{float(row[value]):+.2f}"
                point_offset = 4 if float(row[value]) >= 0.0 else -10
                point_va = "bottom" if float(row[value]) >= 0.0 else "top"
            else:
                point_label = f"{float(row[value]):.1f}"
                point_offset = 4
                point_va = "bottom"
            ax.annotate(
                point_label,
                (x[index], row[value]),
                xytext=(0, point_offset),
                textcoords="offset points",
                ha="center",
                va=point_va,
                fontsize=5.2,
                fontweight=(
                    "bold" if row.method_key == "ours_three_term" else "normal"
                ),
                bbox={
                    "boxstyle": "round,pad=0.08",
                    "facecolor": "white",
                    "edgecolor": "none",
                    "alpha": 0.82,
                },
                zorder=5,
            )
        if zero_line:
            ax.axhline(0.0, color="#333333", linestyle="--", linewidth=1.0)
        ax.set_xticks(
            x,
            [SHORT_LABELS[str(key)] for key in ordered.method_key],
            rotation=48,
            ha="right",
            rotation_mode="anchor",
        )
        ax.tick_params(axis="x", length=0, pad=3, labelsize=6.4)
        ax.set_ylabel(xlabel)
        ax.set_title(title, loc="left", pad=21)
        ax.grid(axis="y")
        ax.margins(x=0.025)
        present_categories = set(ordered.category)
        handles = [
            plt.Line2D([0], [0], marker="o", linestyle="", color=color, label=category)
            for category, color in CATEGORY_COLORS.items()
            if category in present_categories
        ]
        ax.legend(
            handles=handles,
            frameon=False,
            ncol=len(handles),
            loc="upper center",
            bbox_to_anchor=(0.5, 1.13),
            fontsize=6.5,
            handletextpad=0.35,
            columnspacing=0.9,
        )
        if not zero_line:
            # The full-range panel is needed to compare all strategies, but it
            # visually compresses the 76--83 s competitive cluster.  A
            # deliberately mean-only inset uses otherwise empty plot area to
            # expose those small differences without truncating the main axis
            # or hiding its confidence intervals.
            close = ordered[
                (ordered.mean_total_trip_time < 90.0)
                & (ordered.method_key != "oracle")
            ].reset_index(drop=True)
            inset = ax.inset_axes([0.025, 0.620, 0.515, 0.325])
            inset.set_facecolor("white")
            close_x = np.arange(len(close))
            for close_index, close_row in close.iterrows():
                close_color = CATEGORY_COLORS[str(close_row.category)]
                close_size = 25 if close_row.method_key == "ours_three_term" else 17
                inset.scatter(
                    close_x[close_index],
                    close_row.mean_total_trip_time,
                    s=close_size,
                    color=close_color,
                    edgecolor="white",
                    linewidth=0.45,
                    zorder=3,
                )
                inset.annotate(
                    f"{close_row.mean_total_trip_time:.3f}",
                    (close_x[close_index], close_row.mean_total_trip_time),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=4.2,
                    fontweight=(
                        "bold"
                        if close_row.method_key == "ours_three_term"
                        else "normal"
                    ),
                )
            inset.axhline(
                float(
                    close.loc[
                        close.method_key == "ours_three_term",
                        "mean_total_trip_time",
                    ].iloc[0]
                ),
                color=CATEGORY_COLORS["Ours"],
                linestyle=":",
                linewidth=0.7,
                alpha=0.75,
            )
            inset.set_xticks(
                close_x,
                [
                    {
                        "without_occupancy": "-T2",
                        "rf_observable": "RF-O",
                        "ours_three_term": "Ours",
                        "rf_terms": "RF-T",
                        "gradient_boosting_observable": "GBDT",
                        "ridge_observable": "Ridge",
                        "mlp_observable": "MLP",
                        "without_movement": "-T1",
                        "pairwise_ltr_observable": "LTR",
                        "context_only": "T3",
                    }[str(key)]
                    for key in close.method_key
                ],
                rotation=0,
                ha="center",
            )
            inset.tick_params(axis="x", length=0, pad=1, labelsize=4.7)
            inset.tick_params(axis="y", length=2, pad=1, labelsize=4.8)
            inset.set_ylim(75.6, 84.1)
            inset.set_ylabel("Mean (s)", fontsize=5.2, labelpad=1)
            inset.set_title(
                "Competitive methods: mean-only zoom",
                fontsize=5.8,
                loc="left",
                pad=2,
            )
            inset.grid(axis="y", linewidth=0.4, alpha=0.6)
            inset.spines["top"].set_visible(True)
            inset.spines["right"].set_visible(True)
            for spine in inset.spines.values():
                spine.set_linewidth(0.55)
        fig.subplots_adjust(left=0.09, right=0.995, bottom=0.29, top=0.79)
        save_figure(fig, stem)


def plot_social_exposure(summary: pd.DataFrame) -> None:
    """Plot the human-aware queue metric for all retained strategies."""
    configure_style()
    # Preserve the task-time figure's ordering so each strategy occupies the
    # same horizontal position in both queue metrics.
    local = summary.sort_values("mean_total_trip_time").reset_index(drop=True)
    x = np.arange(len(local))
    fig, ax = plt.subplots(figsize=(7.16, 3.05))
    for index, row in local.iterrows():
        color = CATEGORY_COLORS[str(row.category)]
        value = float(row.mean_social_exposure)
        low = float(row.social_exposure_ci_low)
        high = float(row.social_exposure_ci_high)
        is_ours = row.method_key == "ours_three_term"
        ax.errorbar(
            x[index],
            value,
            yerr=[[value - low], [high - value]],
            fmt="o",
            markersize=7.0 if is_ours else 5.3,
            markeredgecolor="#222222" if is_ours else "white",
            markeredgewidth=0.9 if is_ours else 0.6,
            color=color,
            ecolor=color,
            elinewidth=1.7 if is_ours else 1.1,
            capsize=2.5,
            zorder=4 if is_ours else 3,
        )
        ax.annotate(
            f"{value:.2f}",
            (x[index], value),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=5.0,
            fontweight="bold" if is_ours else "normal",
            bbox={
                "boxstyle": "round,pad=0.05",
                "facecolor": "white",
                "edgecolor": "none",
                "alpha": 0.82,
            },
        )
    ax.set_xticks(
        x,
        [SHORT_LABELS[str(key)] for key in local.method_key],
        rotation=48,
        ha="right",
        rotation_mode="anchor",
    )
    for tick, key in zip(ax.get_xticklabels(), local.method_key):
        if key == "ours_three_term":
            tick.set_fontweight("bold")
    ax.tick_params(axis="x", length=0, pad=3, labelsize=6.3)
    ax.set_ylabel("Exposure (s)")
    ax.set_title("Pre-boarding social exposure", loc="left", pad=20)
    ax.grid(axis="y")
    ax.set_ylim(2.5, max(11.6, float(local.social_exposure_ci_high.max()) + 0.4))
    present = set(local.category)
    handles = [
        plt.Line2D([0], [0], marker="o", linestyle="", color=color, label=category)
        for category, color in CATEGORY_COLORS.items()
        if category in present
    ]
    ax.legend(
        handles=handles,
        frameon=False,
        ncol=len(handles),
        loc="upper center",
        bbox_to_anchor=(0.5, 1.13),
        fontsize=6.5,
        handletextpad=0.35,
        columnspacing=0.9,
    )
    ax.margins(x=0.025)
    fig.subplots_adjust(left=0.09, right=0.995, bottom=0.30, top=0.77)
    save_figure(fig, "social_exposure")


def plot_lobby_subset_comparisons(summary: pd.DataFrame) -> None:
    """Separate deployable/reference comparisons from formula ablations.

    The pre-existing complete figures are intentionally retained.  These
    additional paper figures give the baseline comparison and the full
    nonempty-term ablation their own visual space while reporting both lobby
    outcomes on matched strategy rows.
    """
    configure_style()
    model_keys = {
        "oracle",
        "ours_three_term",
        "movement_only",
        "occupancy_only",
        "context_only",
        "minimax",
        "nearest_car",
        "random_50",
        "ridge_observable",
        "rf_terms",
        "rf_observable",
        "gradient_boosting_observable",
        "mlp_observable",
        "pairwise_ltr_observable",
    }
    ablation_keys = {
        "ours_three_term",
        "without_movement",
        "without_occupancy",
        "without_context",
        "movement_only",
        "occupancy_only",
        "context_only",
    }
    specifications = (
        (model_keys, "Lobby policy comparison", "lobby_policy_comparison", 3.85),
        (ablation_keys, "Lobby term ablation", "lobby_term_ablation", 2.75),
    )
    policy_labels = {
        **SHORT_LABELS,
        "movement_only": "Nearest door",
        "occupancy_only": "Shortest queue",
        "context_only": "Min. context",
    }
    metrics = (
        (
            "mean_total_trip_time",
            "trip_time_ci_low",
            "trip_time_ci_high",
            "Time to target floor (s)",
            "Task efficiency",
        ),
        (
            "mean_social_exposure",
            "social_exposure_ci_low",
            "social_exposure_ci_high",
            "Exposure (s)",
            "Pre-boarding social exposure",
        ),
    )
    for keys, title, stem, height in specifications:
        local = (
            summary[summary.method_key.isin(keys)]
            .sort_values("mean_total_trip_time")
            .reset_index(drop=True)
        )
        if set(local.method_key) != keys:
            missing = keys - set(local.method_key)
            raise ValueError(f"Missing strategies for {stem}: {sorted(missing)}")
        y = np.arange(len(local))
        fig, axes = plt.subplots(
            1,
            2,
            figsize=(7.16, height),
            sharey=True,
            gridspec_kw={"wspace": 0.13},
        )
        for axis, (value_column, low_column, high_column, xlabel, panel_title) in zip(
            axes, metrics
        ):
            for index, row in local.iterrows():
                value = float(row[value_column])
                low = float(row[low_column])
                high = float(row[high_column])
                is_ours = row.method_key == "ours_three_term"
                color = CATEGORY_COLORS[str(row.category)]
                axis.errorbar(
                    value,
                    y[index],
                    xerr=[[value - low], [high - value]],
                    fmt="o",
                    markersize=6.8 if is_ours else 4.8,
                    markeredgecolor="#222222" if is_ours else "white",
                    markeredgewidth=0.9 if is_ours else 0.55,
                    color=color,
                    ecolor=color,
                    elinewidth=1.55 if is_ours else 0.95,
                    capsize=2.0,
                    zorder=4 if is_ours else 3,
                )
                axis.annotate(
                    f"{value:.2f}",
                    (value, y[index]),
                    xytext=(0, 5),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=5.2,
                    fontweight="bold" if is_ours else "normal",
                    bbox={
                        "boxstyle": "round,pad=0.10",
                        "facecolor": "white",
                        "edgecolor": "none",
                        "alpha": 1.0,
                    },
                    zorder=5,
                )
            minimum = float(local[low_column].min())
            maximum = float(local[high_column].max())
            span = max(maximum - minimum, 1.0)
            axis.set_xlim(minimum - 0.08 * span, maximum + 0.19 * span)
            axis.set_xlabel(xlabel)
            axis.set_title(panel_title, loc="left", pad=5)
            axis.grid(axis="x")
            axis.tick_params(axis="y", length=0, pad=3)
        axes[0].set_yticks(
            y,
            [
                (policy_labels if stem == "lobby_policy_comparison" else SHORT_LABELS)[
                    str(key)
                ]
                for key in local.method_key
            ],
        )
        for tick, key in zip(axes[0].get_yticklabels(), local.method_key):
            if key == "ours_three_term":
                tick.set_fontweight("bold")
        axes[0].invert_yaxis()
        axes[1].tick_params(axis="y", labelleft=False)
        present = set(local.category)
        handles = [
            plt.Line2D(
                [0],
                [0],
                marker="o",
                linestyle="",
                color=color,
                label=(
                    "Heuristic baseline"
                    if stem == "lobby_policy_comparison"
                    and category == "Single-term / heuristic"
                    else category
                ),
            )
            for category, color in CATEGORY_COLORS.items()
            if category in present
        ]
        fig.suptitle(title, x=0.07, y=0.995, ha="left", fontsize=10, fontweight="bold")
        fig.legend(
            handles=handles,
            frameon=False,
            ncol=len(handles),
            loc="upper center",
            bbox_to_anchor=(0.58, 0.99),
            fontsize=6.4,
            handletextpad=0.35,
            columnspacing=0.85,
        )
        fig.subplots_adjust(left=0.16, right=0.995, bottom=0.15, top=0.82)
        save_figure(fig, stem)


def write_report(summary: pd.DataFrame, pairs: pd.DataFrame) -> None:
    columns = [
        "method",
        "category",
        "mean_total_trip_time",
        "trip_time_ci_low",
        "trip_time_ci_high",
        "mean_social_exposure",
    ]
    pair_columns = ["method", "comparator_minus_ours", "ci_low", "ci_high"]
    report = f"""# 固定部署布局完整策略比较

- 仅使用3部电梯、2.5 m门中心距的150个物理场景；
- 每次120场训练、30场留出测试，共10次分层重复；
- 所有方法使用完全相同的测试场景和反事实候选结果；
- 不包含任何不同电梯数量或不同门距的泛化测试结果；
- Ridge、梯度提升、MLP和成对LTR使用全部18个单帧可观察/派生特征；其超参数在本次锁定测试前由既有开发实验确定。

## 指标依据

排队选梯会产生一个可完整执行的物理过程，因此主指标使用机器人释放至抵达目标楼层的总耗时，直接覆盖走向电梯、候梯、逐人登梯、容量拒载和乘梯过程。候梯阶段社交暴露作为次级人机交互指标，用于反映只比较耗时可能忽略的拥挤接触。全知单步下界只用于计算仍可缩短的耗时差距，不是现实可部署策略。十次重复的比较均在相同测试场景内配对后再构造95%置信区间。

## 全部策略

{summary[columns].to_markdown(index=False, floatfmt='.4f')}

## 相对Ours的配对差异

正值表示Ours更快。

{pairs[pair_columns].to_markdown(index=False, floatfmt='.4f')}

## 图

![全部策略](figures/lobby_task_performance.png)

![登梯前社交暴露](figures/social_exposure.png)

![配对差异](figures/lobby_paired_effects.png)
"""
    station_report = OUTPUT / "STATION_REPORT.md"
    if station_report.exists():
        report += "\n\n---\n\n" + station_report.read_text(encoding="utf-8")
    (OUTPUT / "REPORT.md").write_text(report, encoding="utf-8")


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    repeats = evaluate()
    summary, pairs = summarize(repeats)
    efficiency_repeats = evaluate_data_efficiency()
    efficiency_summary = summarize_data_efficiency(efficiency_repeats)
    repeats.to_csv(OUTPUT / "repeat_metrics.csv", index=False)
    summary.to_csv(OUTPUT / "strategy_summary.csv", index=False)
    pairs.to_csv(OUTPUT / "paired_differences.csv", index=False)
    efficiency_repeats.to_csv(
        OUTPUT / "data_efficiency_repeat_metrics.csv", index=False
    )
    efficiency_summary.to_csv(OUTPUT / "data_efficiency_summary.csv", index=False)
    (OUTPUT / "protocol.json").write_text(
        json.dumps(
            {
                "layout": {"elevators": 3, "door_spacing_m": 2.5},
                "scenes": 150,
                "training_per_repeat": 120,
                "testing_per_repeat": 30,
                "repeats": 10,
                "observable_features": len(OBSERVABLE_FEATURES),
                "layout_generalization_included": False,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    plot_all(summary, pairs)
    plot_social_exposure(summary)
    plot_lobby_subset_comparisons(summary)
    write_report(summary, pairs)


if __name__ == "__main__":
    main()
