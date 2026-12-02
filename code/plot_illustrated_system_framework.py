#!/usr/bin/env python3
"""Illustrated, editable overview of the current two-stage elevator model.

Only creates new assets in the requested figure folder. Old figures and LaTeX
are not changed. All scenery and robot glyphs are native vector primitives.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures"
INK = "#263746"
GRAY = "#73818B"
LINE = "#C6D0D7"
BLUE = "#527F9C"
BLUE_LIGHT = "#EEF4F8"
ORANGE = "#B98255"
ORANGE_LIGHT = "#FBF3EA"
TEAL = "#4B8A80"
TEAL_LIGHT = "#EEF7F3"
PERSON = "#BE9977"


def box(ax, x, y, w, h, fill, edge, radius=.14, lw=.9, z=1):
    patch = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0.015,rounding_size={radius}",
        facecolor=fill, edgecolor=edge, linewidth=lw, zorder=z)
    ax.add_patch(patch)
    return patch


def text(ax, x, y, value, size=8, color=INK, weight="normal", ha="left", va="center", **kwargs):
    return ax.text(x, y, value, fontsize=size, color=color, fontweight=weight, ha=ha, va=va, **kwargs)


def arrow(ax, start, end, color=GRAY, lw=1.2, dashed=False, curve=0, z=5):
    patch = FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=10,
        linewidth=lw, color=color, linestyle=(0, (3, 2)) if dashed else "-",
        connectionstyle=f"arc3,rad={curve}", shrinkA=2, shrinkB=2, zorder=z)
    ax.add_patch(patch)
    return patch


def robot(ax, x, y, s=.65, accent=BLUE):
    """Front-view mobile service robot, located by wheel-ground center."""
    ax.add_patch(Ellipse((x, y+.015*s), .66*s, .13*s, color="#A7B2BA", alpha=.23, zorder=5))
    for dx in [-.23, .23]:
        box(ax, x+(dx-.055)*s, y+.03*s, .11*s, .22*s, "#394652", "#394652", .025, .5, 7)
    box(ax, x-.27*s, y+.11*s, .54*s, .46*s, "#FFFFFF", accent, .075, .9, 8)
    box(ax, x-.23*s, y+.57*s, .46*s, .22*s, "#F9FCFD", accent, .055, .8, 8)
    box(ax, x-.17*s, y+.625*s, .34*s, .105*s, "#314B5F", "#314B5F", .025, .4, 9)
    for dx in [-.075, .075]:
        ax.add_patch(Circle((x+dx*s, y+.68*s), .017*s, color="#D8EEF6", zorder=10))
    ax.add_patch(Rectangle((x-.12*s, y+.29*s), .24*s, .105*s, facecolor="#E7F0F4", edgecolor="none", zorder=9))
    ax.add_patch(Circle((x, y+.18*s), .025*s, facecolor=accent, edgecolor="none", zorder=9))
    ax.add_patch(Ellipse((x, y+.82*s), .22*s, .065*s, facecolor=accent, edgecolor="white", lw=.4, zorder=10))


def person(ax, x, y, s=.70, color=PERSON):
    """Standing passenger, bottom center of feet at (x,y)."""
    ax.add_patch(Ellipse((x, y+.01*s), .38*s, .10*s, facecolor="#BBC1C4", alpha=.2, zorder=5))
    ax.plot([x-.06*s, x-.08*s], [y+.20*s, y+.025*s], color="#6C7378", lw=1.1, zorder=6)
    ax.plot([x+.06*s, x+.08*s], [y+.20*s, y+.025*s], color="#6C7378", lw=1.1, zorder=6)
    box(ax, x-.15*s, y+.18*s, .30*s, .28*s, color, color, .055, .4, 7)
    ax.add_patch(Circle((x, y+.565*s), .105*s, facecolor="#E7CDB4", edgecolor="#C7AB90", lw=.35, zorder=8))


def door(ax, x, bottom, width=.80, height=.74, display=None, label=None, selected=False):
    fill = "#C8DDE6" if selected else "#E6ECEF"
    edge = BLUE if selected else "#8394A0"
    ax.add_patch(Rectangle((x-width/2-.045, bottom-.025), width+.09, height+.06,
        facecolor="#F8FAFB", edgecolor=edge, linewidth=1.15 if selected else .75, zorder=2))
    ax.add_patch(Rectangle((x-width/2, bottom), width, height, facecolor=fill, edgecolor="none", zorder=3))
    ax.plot([x, x], [bottom, bottom+height], color="white", lw=.9, zorder=4)
    if display is not None:
        box(ax, x-.30, bottom+height+.10, .60, .21, "#3E5362", "#3E5362", .035, .45, 4)
        text(ax, x, bottom+height+.205, display, size=6.7, color="white", ha="center", zorder=5)
    if label is not None:
        text(ax, x, bottom+height-.14, label, size=6.9, color=BLUE if selected else GRAY, ha="center")
    if selected:
        text(ax, x+.43, bottom+height*.65, "✓", size=11, color=TEAL, weight="bold", zorder=8)


def lobby_card(ax):
    x, y, w, h = .35, 4.45, 5.35, 3.45
    box(ax, x, y, w, h, BLUE_LIGHT, "#B8CDD9")
    text(ax, x+.23, y+h-.28, "1  Lobby door selection", size=10, color=BLUE, weight="bold")
    ax.add_patch(Polygon([[.67, 5.15], [5.38, 5.15], [5.12, 6.36], [.90, 6.36]],
        closed=True, facecolor="#E2E9EE", edgecolor="#CBD5DC", lw=.7, zorder=1))
    ax.add_patch(Rectangle((.90, 6.36), 4.22, .88, facecolor="#F9FBFC", edgecolor="#CBD5DC", lw=.65, zorder=1))
    for a in [1.0, 2.0, 3.0, 4.0, 5.0]:
        ax.plot([a, .9+(a-.67)*4.22/4.71], [5.15, 6.36], color="#D2DCE2", lw=.5, zorder=2)
    for cx, display, label in [(1.43, "9 ↓", "E1"), (3.00, "4 ↑", "E2"), (4.57, "8 ↑", "E3")]:
        door(ax, cx, 6.39, display=display, label=label)
    for cx, bases in [(1.43, [5.95, 5.52, 5.17]), (3.00, [5.95, 5.52]), (4.57, [5.95])]:
        for base in bases:
            person(ax, cx, base, s=.53)
    robot(ax, 3.82, 5.18, s=.63)
    ax.plot([3.82, 3.00], [5.40, 6.39], color=BLUE, lw=.75, ls=(0, (3, 2)), zorder=3)
    text(ax, 4.15, 5.26, "Observe", size=6.8, color=BLUE)
    text(ax, x+.23, y+.50, "Known task: floor 6 → 10", size=7.5, color=INK)
    text(ax, x+.23, y+.22, "Door distance · queue size · floor / direction", size=7.2, color=GRAY)


def cabin_grid(ax, gx, gy, cell=.59, chosen=False):
    ax.add_patch(Rectangle((gx-.055, gy-.055), 3*cell+.11, 3*cell+.11,
        facecolor="white", edgecolor="#8E9EA9", lw=1.0, zorder=2))
    for row in range(3):
        for col in range(3):
            fill = "#FBF1DF" if col == 1 else "#FFFFFF"
            if chosen and row == 0 and col == 0:
                fill = "#E4EEF4"
            ax.add_patch(Rectangle((gx+col*cell, gy+row*cell), cell, cell,
                facecolor=fill, edgecolor=LINE, lw=.65, zorder=3))
            text(ax, gx+col*cell+.065, gy+row*cell+cell-.105,
                str((row+1)*3-col), size=5.7, color="#8D9BA5", zorder=5)
    # Fixed corridor hypothesis, not an observed future passenger trajectory.
    arrow(ax, (gx+1.5*cell, gy+.08), (gx+1.5*cell, gy+2.55*cell),
        color="#C4AE84", lw=.9, dashed=True, z=4)
    for col, row in [(2, 1), (1, 2)]:
        person(ax, gx+(col+.5)*cell, gy+(row+.11)*cell, s=.49)
    ax.add_patch(Rectangle((gx+cell-.03, gy-.07), cell+.06, .09,
        facecolor=BLUE, edgecolor="none", zorder=6))
    box(ax, gx+.055, gy-.15, .17, .10, "#DDBB9D", ORANGE, .015, .5, 6)
    text(ax, gx-.10, gy-.18, "Button", size=6.1, color=ORANGE, ha="right")
    if chosen:
        robot(ax, gx+.5*cell, gy+.05*cell, s=.48)
    else:
        robot(ax, gx+1.5*cell, gy-.20, s=.47)
    return gx, gy, cell


def cabin_card(ax):
    x, y, w, h = .35, .45, 5.35, 3.45
    box(ax, x, y, w, h, ORANGE_LIGHT, "#DDC6AF")
    text(ax, x+.23, y+h-.28, "2  In-cabin positioning", size=10, color=ORANGE, weight="bold")
    gx, gy, cell = cabin_grid(ax, .94, 1.38, .59)
    candidate = (gx+.5*cell, gy+.5*cell)
    ax.plot([gx+.14, candidate[0]], [gy-.09, candidate[1]], color=BLUE, ls=(0, (3, 2)), lw=.9, zorder=5)
    ax.plot(candidate[0], candidate[1], marker="D", ms=3.6, markerfacecolor="white", markeredgecolor=BLUE, zorder=6)
    text(ax, 3.20, 2.94, "Occupied cells", size=7.6, color=INK)
    person(ax, 3.28, 2.46, s=.47)
    text(ax, 3.55, 2.63, "Visible passengers", size=6.7, color=GRAY)
    text(ax, 3.20, 2.14, "Assumed flow", size=7.6, color=INK)
    arrow(ax, (3.28, 1.62), (3.28, 1.98), color="#B79D70", lw=.9, dashed=True)
    text(ax, 3.55, 1.83, "Door → center", size=6.7, color=GRAY)
    text(ax, x+.23, y+.50, "Button-to-cell Euclidean distance", size=7.5, color=INK)
    text(ax, x+.23, y+.22, "Nearest-person spacing · corners / flow", size=7.2, color=GRAY)


def model_card(ax):
    x, y, w, h = 6.30, 1.18, 4.65, 6.0
    box(ax, x, y, w, h, TEAL_LIGHT, "#91B7AE", radius=.17, lw=1.15)
    text(ax, x+w/2, y+h-.35, "Unified decision model", size=11, color=TEAL, weight="bold", ha="center")
    text(ax, x+w/2, y+h-.69, "Shared dimensionless responses", size=7.8, color=GRAY, ha="center")
    rows = [
        (5.98, "Accessibility", r"$\phi_1^s(c)=\dfrac{d_s(c)}{\max_j d_s(j)}$"),
        (4.91, "Social comfort", r"$\phi_2^s(c)=\dfrac{\rho_s(c)}{1+\rho_s(c)}$"),
        (3.84, "Context conflict", r"$\phi_3^s(c)=\dfrac{\delta_s(c)+\eta_s I_s(c)}{1+\eta_s}$"),
    ]
    for yy, label, equation in rows:
        text(ax, x+.28, yy, label, size=8.4, weight="bold", color=TEAL)
        text(ax, x+w/2, yy-.46, equation, size=10.5, ha="center")
    ax.plot([x+.25, x+w-.25], [3.00, 3.00], color="#C0D5CE", lw=.75)
    text(ax, x+w/2, 2.62, r"$J_s(c)=\sum_{k=1}^{3} w_k^s\,\phi_k^s(c)$", size=11, ha="center")
    text(ax, x+w/2, 2.00, r"$c_s^*=\arg\min_{c\in\mathcal{C}_s}J_s(c)$", size=10.7, color=TEAL, ha="center")
    text(ax, x+w/2, 1.55, r"$s\in\{Q,P\},\quad w_k^s\geq0,\quad\sum_k w_k^s=1$", size=7.6, ha="center", color=GRAY)
    text(ax, x+w/2, 1.30, "Stage-specific weights; same ranking rule", size=7.3, ha="center", color=GRAY)


def lobby_action(ax):
    x, y, w, h = 11.55, 4.45, 5.35, 3.45
    box(ax, x, y, w, h, "#F5F9FB", "#B8CDD9")
    text(ax, x+.23, y+h-.28, "Choose a door and join its queue", size=9.7, color=BLUE, weight="bold")
    for cx, label in [(12.55, "E1"), (14.22, "E2"), (15.89, "E3")]:
        door(ax, cx, 6.56, width=.76, height=.74, label=label, selected=label == "E2")
    for px, bases in [(12.55, [5.95, 5.52, 5.17]), (14.22, [5.95, 5.52]), (15.89, [5.95])]:
        for py in bases:
            person(ax, px, py+.25, s=.53)
    robot(ax, 14.22, 5.14, s=.68)
    arrow(ax, (15.85, 5.39), (14.63, 5.39), color=BLUE, lw=1.1, dashed=True)
    text(ax, 14.22, 4.98, "Selected door: E2", size=7.5, color=BLUE, weight="bold", ha="center")
    text(ax, x+.23, y+.22, "Evaluation: total target-floor trip time", size=7.5, color=GRAY)


def cabin_action(ax):
    x, y, w, h = 11.55, .45, 5.35, 3.45
    box(ax, x, y, w, h, "#FCF8F3", "#DDC6AF")
    text(ax, x+.23, y+h-.28, "Choose a reachable standing cell", size=9.7, color=ORANGE, weight="bold")
    cabin_grid(ax, 12.17, 1.38, .59, chosen=True)
    text(ax, 14.45, 2.84, "Feasible candidates", size=7.7, color=INK, weight="bold")
    text(ax, 14.45, 2.53, "Unoccupied", size=7.4, color=GRAY)
    text(ax, 14.45, 2.25, "+ entrance-reachable", size=7.4, color=GRAY)
    text(ax, 14.45, 1.79, "Stand clear of", size=7.4, color=GRAY)
    text(ax, 14.45, 1.51, "the assumed corridor", size=7.4, color=GRAY)
    text(ax, x+.23, y+.22, "Evaluation: NDCG@3 and Top-1", size=7.5, color=GRAY)


def main():
    plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans",
        "pdf.fonttype": 42, "svg.fonttype": "none", "figure.facecolor": "white"})
    fig, ax = plt.subplots(figsize=(9.3, 4.95))
    ax.set_xlim(0, 17.30)
    ax.set_ylim(.10, 8.90)
    ax.set_aspect("equal")
    ax.axis("off")
    text(ax, 8.65, 8.62, "Observable elevator decision framework", size=13, color=INK, weight="bold", ha="center")
    text(ax, 8.65, 8.24, "One observation per stage · known task and map · no dispatch API or hidden future state",
         size=8.2, color=GRAY, ha="center")
    lobby_card(ax)
    cabin_card(ax)
    model_card(ax)
    lobby_action(ax)
    cabin_action(ax)
    for yy, color, stage in [(6.05, BLUE, "Q"), (2.16, ORANGE, "P")]:
        arrow(ax, (5.71, yy), (6.28, yy), color=color, lw=1.35)
        arrow(ax, (10.97, yy), (11.53, yy), color=color, lw=1.35)
        text(ax, 5.99, yy+.24, f"$s={stage}$", size=7.1, color=color, ha="center")
    arrow(ax, (1.00, 4.43), (1.00, 3.93), color=GRAY, lw=1.0, dashed=True)
    text(ax, 1.26, 4.17, "After boarding", size=7.1, color=GRAY)
    fig.subplots_adjust(left=.005, right=.995, top=.995, bottom=.005)
    OUT.mkdir(exist_ok=True)
    for extension in ["png", "pdf", "svg"]:
        path = OUT / f"system_framework_illustrated_v2.{extension}"
        fig.savefig(path, bbox_inches="tight", pad_inches=.06, dpi=450)
        print(path)
    plt.close(fig)


if __name__ == "__main__":
    main()
