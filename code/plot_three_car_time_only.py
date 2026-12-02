#!/usr/bin/env python3
"""Time-only lobby figures from the current frozen three-car evaluation.

Produces images only; no fitting, statistical re-selection, report or LaTeX edits.
"""
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results/evaluation/analysis"
OUT = ROOT / "figures"
LEARNERS = ["ridge", "random_forest", "hist_gradient_boosting", "mlp", "pairwise_ltr", "lambdamart"]
REFERENCES = ["nearest_door", "shortest_queue", "nearest_car", "minimax", "equal_weights", "random_50", "oracle"]
METHODS = ["ours", *LEARNERS, *REFERENCES]
LABELS = dict(zip(METHODS, ["Ours", "Ridge", "RF", "GBDT", "MLP", "Linear LTR", "LambdaMART",
    "Nearest door", "Shortest queue", "Nearest car", "Minimax", "Equal weights", "Random", "Oracle"]))
ALIASES = {"t1_only": "nearest_door", "t2_only": "shortest_queue"}
COLORS = {"ours": "#BE7B76", "learning": "#289D91", "heuristic": "#9471CE", "reference": "#8B8B8B"}


def fmt(value, digits=3):
    return str(Decimal(str(round(float(value), 10))).quantize(Decimal(10) ** -digits, rounding=ROUND_HALF_UP))


def load():
    source = pd.read_csv(DATA / "same_layout_summary.csv")
    source = source[source.metric.eq("trip_time")].replace({"method_key": ALIASES}).set_index("method_key")
    paired = pd.read_csv(DATA / "same_layout_paired.csv")
    paired = paired[paired.metric.eq("trip_time")].replace({"method_key": ALIASES}).set_index("method_key")
    layouts = pd.read_csv(DATA / "per_layout_summary.csv")
    layouts = layouts[layouts.scope.eq("spacing_transfer") & layouts.elevator_count.eq(3)].replace({"method_key": ALIASES})
    order = sorted(METHODS, key=lambda m: source.loc[m, "mean"])
    matrix = layouts.pivot(index="method_key", columns="door_spacing", values="trip_time").reindex(index=order)
    if matrix.shape != (14, 5) or matrix.isna().any().any():
        raise ValueError("Expected 14 policies and five frozen three-car spacing targets")
    if not np.isclose(source.loc["ours", "mean"], 71.94666666666664, atol=1e-10):
        raise ValueError("Wrong source evaluation")
    return source, paired, order, matrix


def family(method):
    return "ours" if method == "ours" else "learning" if method in LEARNERS else "reference" if method in ["oracle", "random_50"] else "heuristic"


def policy_effects(ax, source, paired, order, panel=""):
    base = source.loc["ours", "mean"]
    low, high = [], []
    ours_x = order.index("ours")
    ax.axvspan(ours_x-.37, ours_x+.37, color="#F6EEEC", zorder=-3)
    for x, method in enumerate(order):
        color = COLORS[family(method)]
        if method == "ours":
            effect, lower, upper = 0., 0., 0.
        else:
            row = paired.loc[method]
            effect, lower, upper = -row.ours_minus_comparator, -row.ci_high, -row.ci_low
        ax.errorbar(x, effect, yerr=[[max(0., effect-lower)], [max(0., upper-effect)]],
            fmt="o", color=color, ms=5.8, elinewidth=1.15, capsize=3.1, capthick=1.0,
            markeredgecolor="white", markeredgewidth=.65, zorder=3)
        below = method == "oracle"
        effect_label = ("+" if effect >= 0 else "") + fmt(effect, 2) if method != "ours" else "0.00"
        ax.text(x, lower-1.7 if below else upper+1.6, effect_label,
            ha="center", va="top" if below else "bottom", fontsize=7.1)
        low.append(lower)
        high.append(upper)
    ax.axhline(0, color="#424242", lw=1.3, ls="--", zorder=2)
    ax.set_xlim(-.55, len(order)-.45)
    ax.set_ylim(min(low)-5.8, max(high)+6.5)
    ax.set_xticks(range(len(order)), [LABELS[m]+"\n"+fmt(source.loc[m, "mean"]) for m in order],
                  rotation=43, ha="right", rotation_mode="anchor", fontsize=7.5)
    for tick, method in zip(ax.get_xticklabels(), order):
        if method == "ours":
            tick.set_color(COLORS["ours"])
            tick.set_fontweight("bold")
    ax.set_ylabel("Comparator − Ours (s)", fontsize=9)
    ax.set_xlabel("Policy / mean total trip time (s)", fontsize=8, labelpad=8)
    ax.yaxis.set_major_locator(MultipleLocator(10))
    ax.grid(axis="y", color="#D8D8D8", lw=.7, alpha=.8)
    ax.set_axisbelow(True)
    ax.set_title(panel+"Policy comparison", loc="left", fontsize=12, fontweight="bold", pad=36)
    handles = [Line2D([], [], marker="o", linestyle="", color=COLORS[k], markersize=6,
        label=label) for k, label in [("ours", "Ours"), ("learning", "Learning baseline"),
            ("heuristic", "Heuristic"), ("reference", "Reference")]]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, 1.035), ncol=4,
        frameon=False, fontsize=7.6, columnspacing=1.65, handletextpad=.45)


def spacing_transfer(ax, source, matrix, panel=""):
    # Cell values are absolute means. Color shows degradation/improvement
    # from each policy's own source-layout mean, not relative to Ours.
    change = matrix.sub(source["mean"].reindex(matrix.index), axis=0)
    if change.shape != matrix.shape or not np.isfinite(change.to_numpy()).all():
        raise ValueError("Transfer colors must align with their absolute mean labels")
    bound = max(1., np.ceil(np.abs(change.to_numpy()).max()))
    cmap = LinearSegmentedColormap.from_list("soft_transfer", ["#86BAB1", "#FAF9F6", "#D3A09A"])
    norm = TwoSlopeNorm(vmin=-bound, vcenter=0, vmax=bound)
    artist = ax.imshow(change.to_numpy(), cmap=cmap, norm=norm, aspect="auto")
    for y, method in enumerate(matrix.index):
        for x in range(len(matrix.columns)):
            ax.text(x, y, fmt(matrix.iloc[y, x]), ha="center", va="center", fontsize=7.8,
                color="#292929", fontweight="bold" if method == "ours" else "normal")
    ax.set_xticks(range(len(matrix.columns)), [f"{p:.4f}" for p in matrix.columns], fontsize=8)
    ax.set_yticks(range(len(matrix.index)), [LABELS[m] for m in matrix.index], fontsize=8)
    for tick, method in zip(ax.get_yticklabels(), matrix.index):
        if method == "ours":
            tick.set_color(COLORS["ours"])
            tick.set_fontweight("bold")
    ax.set_xticks(np.arange(-.5, len(matrix.columns), 1), minor=True)
    ax.set_yticks(np.arange(-.5, len(matrix.index), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.2)
    ax.tick_params(which="minor", bottom=False, left=False)
    ax.tick_params(which="major", length=0, pad=5)
    ax.set_xlabel("Door-center spacing (m)", fontsize=9, labelpad=8)
    ax.set_title(panel+"Frozen-model spacing transfer", loc="left", fontsize=12, fontweight="bold", pad=27)
    ax.text(0., 1.025, "Cell labels: mean total trip time (s)", transform=ax.transAxes, fontsize=8, va="bottom")
    for spine in ax.spines.values():
        spine.set_visible(False)
    colorbar = ax.figure.colorbar(artist, ax=ax, location="right", fraction=.035, pad=.035, shrink=.82)
    colorbar.set_label("Change from own source-layout mean (s)", fontsize=8)
    colorbar.ax.tick_params(labelsize=7)
    colorbar.outline.set_visible(False)


def save(fig, name):
    for extension in ["png", "pdf"]:
        fig.savefig(OUT / (name+"."+extension), dpi=300, bbox_inches="tight", pad_inches=.09)
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": 1., "pdf.fonttype": 42, "ps.fonttype": 42})
    source, paired, order, matrix = load()
    fig, ax = plt.subplots(figsize=(8.8, 3.7))
    policy_effects(ax, source, paired, order)
    fig.subplots_adjust(left=.075, right=.99, top=.78, bottom=.29)
    save(fig, "figure_3_policy_effects")
    fig, ax = plt.subplots(figsize=(7.5, 4.35))
    spacing_transfer(ax, source, matrix)
    fig.subplots_adjust(left=.18, right=.91, top=.84, bottom=.13)
    save(fig, "figure_5_spacing_transfer")
    fig = plt.figure(figsize=(8.8, 8.2))
    grids = fig.add_gridspec(2, 1, height_ratios=[1, 1.5], hspace=.78,
        left=.13, right=.96, top=.90, bottom=.075)
    policy_effects(fig.add_subplot(grids[0]), source, paired, order, "(a) ")
    spacing_transfer(fig.add_subplot(grids[1]), source, matrix, "(b) ")
    save(fig, "combined_time_evaluation")
    print("Saved three PNG/PDF figure pairs to " + str(OUT))
    print("Policies:", len(order), "; transfer targets:", list(matrix.columns))
    print("Ours source mean:", fmt(source.loc["ours", "mean"]))
    print("Ours transfer means:", {float(k): fmt(v) for k, v in matrix.loc["ours"].items()})


if __name__ == "__main__":
    main()
