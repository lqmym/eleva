#!/usr/bin/env python3
"""Compact two-marker cabin preference plot; preserve all earlier figure versions."""
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results/station/summary.csv"
OUT = ROOT / "figures"
METHODS = ["ours", "ridge", "random_forest", "hist_gradient_boosting", "mlp", "pairwise_ltr",
           "lambdamart", "equal_weights", "random"]
NAMES = dict(zip(METHODS, ["Ours", "Ridge", "RF", "GBDT", "MLP", "Linear LTR", "LambdaMART",
    "Equal weights", "Random"]))


def fmt(value, digits):
    return str(Decimal(str(round(float(value), 10))).quantize(Decimal(10)**-digits, rounding=ROUND_HALF_UP))


def main():
    table = pd.read_csv(DATA)
    reference = pd.read_csv(ROOT / "results/evaluation/analysis/station_summary.csv")
    metrics = ["ndcg_at_3", "top1_accuracy"]
    for metric in metrics:
        actual = table[table.metric.eq(metric)].set_index("method_key").loc[METHODS, "mean"]
        prior = reference[reference.metric.eq(metric)].set_index("method_key").loc[METHODS, "mean"]
        if not np.allclose(actual, prior, atol=1e-12, rtol=0):
            raise ValueError("The latest station evaluation differs from the current paper results")
    order = sorted(METHODS, key=lambda m: -table[table.metric.eq("ndcg_at_3") & table.method_key.eq(m)]["mean"].iloc[0])
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": .85, "pdf.fonttype": 42, "svg.fonttype": "none"})
    fig, ax = plt.subplots(figsize=(7.8, 3.0))
    ax.axvspan(-.38, .38, color="#F4F0ED", zorder=-3)
    specifications = [("ndcg_at_3", -.13, "o", "#5A8FAF"),
                      ("top1_accuracy", .13, "^", "#D78673")]
    for metric, offset, marker, color in specifications:
        local = table[table.metric.eq(metric)].set_index("method_key")
        for x, method in enumerate(order):
            row = local.loc[method]
            mean, low, high = float(row["mean"]), float(row.ci_low), float(row.ci_high)
            ours = method == "ours"
            ax.errorbar(x+offset, mean, yerr=[[max(0., mean-low)], [max(0., high-mean)]],
                fmt=marker, ms=6.0 if ours else 4.7, color=color,
                markeredgecolor="#39414A" if ours else "white",
                markeredgewidth=1.1 if ours else .6,
                elinewidth=1.15 if ours else .85, capsize=2.7, capthick=.85, zorder=4 if ours else 3)
            is_ndcg = metric == "ndcg_at_3"
            label = fmt(mean, 4) if is_ndcg else fmt(mean*100, 2)+"%"
            ax.text(x+offset, high+.024 if is_ndcg else low-.026, label,
                ha="center", va="bottom" if is_ndcg else "top", fontsize=7.0,
                fontweight="bold" if ours else "normal", color="#24292D")
    ax.set_xlim(-.58, len(order)-.42)
    ax.set_ylim(0, 1.035)
    ax.set_xticks(range(len(order)), [NAMES[m] for m in order], rotation=32, ha="right",
        rotation_mode="anchor", fontsize=8)
    for tick, method in zip(ax.get_xticklabels(), order):
        if method == "ours":
            tick.set_fontweight("bold")
    ax.tick_params(axis="x", length=0, pad=7)
    ax.tick_params(axis="y", labelsize=8)
    ax.yaxis.set_major_locator(MultipleLocator(.2))
    ax.set_ylabel("Preference score", fontsize=9, labelpad=7)
    ax.grid(axis="y", color="#DDDFE2", lw=.65)
    ax.set_axisbelow(True)
    ax.set_title("Cabin preference comparison", loc="left", fontsize=11.5, fontweight="bold", pad=29)
    handles = [Line2D([], [], color=color, marker=marker, linestyle="", markersize=5.8, label=label)
        for color, marker, label in [("#5A8FAF", "o", "NDCG@3"), ("#D78673", "^", "Top-1")]]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(.67, 1.035), ncol=2,
        frameon=False, fontsize=8.5, columnspacing=2., handletextpad=.5)
    fig.subplots_adjust(left=.075, right=.99, top=.78, bottom=.23)
    OUT.mkdir(exist_ok=True)
    for extension in ["png", "pdf", "svg"]:
        path = OUT / f"station_preference_comparison_v2.{extension}"
        fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=.08)
        print(path)
    plt.close(fig)


if __name__ == "__main__":
    main()
