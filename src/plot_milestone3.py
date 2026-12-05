"""Figures for report/milestone3.md -> artifacts/milestone3/*.png (run after download_data.sh and build_data.py)."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle

import early_data as ed

OUT = ed.DATA.parent / "artifacts" / "milestone3"
SURFACE, INK, INK2, GRID, LATE, DROP = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df", "#c3c2b7", "#c8323c"
BLUE, GREEN, ORANGE, PURPLE = "#2a78d6", "#1baf7a", "#eb6834", "#8a5cd0"
DCOLOR = {"politifact": BLUE, "gossipcop": GREEN, "twitter15": ORANGE, "twitter16": PURPLE}
TITLE = {"politifact": "PolitiFact", "gossipcop": "GossipCop", "twitter15": "Twitter15", "twitter16": "Twitter16"}
plt.rcParams.update({"font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.7, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False, "figure.facecolor": SURFACE,
                     "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE, "savefig.dpi": 170, "savefig.bbox": "tight"})
# toy cascade used in the schematic figures: (parent, minutes, x, y)
TOY = [(-1, 0, 2, 3), (0, 2, 0, 2), (0, 5, 2, 2), (1, 9, 0, 1), (0, 30, 4, 2), (3, 45, 0, 0), (2, 90, 2, 1), (4, 200, 4, 1)]


def blank(ax, xlim, ylim, title=None):
    ax.set(xlim=xlim, ylim=ylim, aspect="equal")
    ax.axis("off")
    if title:
        ax.set_title(title, loc="left", fontsize=10, color=INK, fontweight="bold")


def node(ax, x, y, label, root=False, r=0.3, color=BLUE):
    ax.add_patch(Circle((x, y), r, color=INK if root else color, zorder=3, lw=0))
    ax.text(x, y, str(label), ha="center", va="center", color="white", fontsize=9, fontweight="bold", zorder=4)


def edge(ax, a, b, color=INK2, ls="-", lw=1.6, rad=0.0):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-", connectionstyle=f"arc3,rad={rad}", color=color, ls=ls, lw=lw,
                                 zorder=2, shrinkA=0, shrinkB=0))


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name)
    plt.close(fig)
    print(OUT / name)


def fig_cleaning():
    pos, t = {0: (1.5, 2.6), 1: (0.4, 1.3), 2: (2.6, 1.3), 3: (1.5, 0)}, {1: "2 min", 2: "5 min", 3: "9 min"}
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.0))
    for ax, title in zip(axes, ("Raw edges (Twitter15/16)", "After cleaning: a tree")):
        blank(ax, (-1.3, 4.6), (-0.8, 3.2), title)
        edge(ax, pos[0], pos[1]), edge(ax, pos[0], pos[2]), edge(ax, pos[2], pos[3], color=INK2 if ax is axes[0] else GREEN, lw=1.6 if ax is axes[0] else 2.4)
        for i, p in pos.items():
            node(ax, *p, i, root=i == 0)
        for i, lab in t.items():
            left = i != 2  # time label on the outer side of the node
            ax.text(pos[i][0] + (-0.42 if left else 0.42), pos[i][1] + (0.0 if i == 3 else -0.38), lab, color=INK2, fontsize=8,
                    ha="right" if left else "left", va="center")
    ax = axes[0]
    edge(ax, pos[1], pos[3], color=DROP, ls="--")
    edge(ax, pos[2], pos[0], color=DROP, ls="--", rad=0.55)
    ax.add_patch(Circle((1.5, -0.42), 0.26, fill=False, ec=DROP, ls="--", lw=1.6, zorder=2))
    ax.text(-1.25, 0.2, "second candidate\nparent", color=INK, fontsize=8, va="center")
    ax.text(3.45, 2.5, "edge into\nthe root", color=INK, fontsize=8, va="center")
    ax.text(1.95, -0.5, "self-loop", color=INK, fontsize=8, va="center")
    axes[1].text(2.45, 0.45, "kept: the most recent\nearlier candidate", color=INK, fontsize=8, va="center")
    fig.text(0.5, 0.0, "dashed red = dropped", color=INK2, fontsize=8, ha="center")
    save(fig, "fig1_cleaning.png")


def fig_window(name="gossipcop", gid=38, k=10):
    v = pd.read_parquet(ed.DATA / "processed" / name / "nodes.parquet", filters=[("graph_id", "==", gid)])
    x, d, inside = v.t_min.to_numpy(), v.depth.to_numpy(), v.node_idx.to_numpy() < k
    fig, ax = plt.subplots(figsize=(7.4, 2.7))
    for i, p in enumerate(v.parent_idx):
        if p >= 0:
            ax.plot([x[p], x[i]], [d[p], d[i]], color=INK2 if inside[i] else LATE, lw=0.9, zorder=1)
    ax.scatter(x[~inside], d[~inside], s=26, color=LATE, zorder=2, label=f"not seen by the model ({(~inside).sum()} nodes)")
    ax.scatter(x[inside], d[inside], s=26, color=BLUE, zorder=3, label=f"early window, k = {k}")
    ax.scatter([0], [0], s=70, marker="s", color=INK, zorder=4)
    ax.annotate("root (news)", (0, 0), xytext=(8, 6), textcoords="offset points", fontsize=8, color=INK)
    cut = x[inside].max()
    ax.axvline(cut, color=INK2, ls="--", lw=1)
    ax.annotate(f"node {k - 1} at {cut:.0f} min", (cut, d.max()), xytext=(5, 0), textcoords="offset points", fontsize=8, color=INK2, va="center")
    ax.set_xscale("symlog", linthresh=1)
    ticks = [0, 1, 10, 100, 1000]
    ax.set(xlabel="minutes since the first engagement (log scale)", ylabel="depth", ylim=(d.max() + 0.5, -0.6),
           yticks=range(d.max() + 1), xlim=(-0.25, x.max() * 1.6), xticks=ticks, xticklabels=[str(t) for t in ticks])
    ax.minorticks_off()
    ax.set_title(f"One {TITLE[name]} cascade ({len(v)} nodes): the window is a prefix and is still a tree",
                 loc="left", fontsize=10, color=INK, fontweight="bold")
    ax.legend(loc="lower left", fontsize=8)
    save(fig, "fig2_window.png")


def fig_window_sizes():
    wins = [("1 h", {"h": 1}), ("3 h", {"h": 3}), ("24 h", {"h": 24}), ("full", {})]
    fig, ax = plt.subplots(figsize=(7.4, 3.0))
    for name, dy in zip(DCOLOR, (0, 0, 9, -9)):
        med = [np.median(np.diff(ed.load(name, **kw).ptr)) for _, kw in wins]
        ax.plot(range(len(wins)), med, color=DCOLOR[name], lw=2, marker="o", ms=5, label=TITLE[name])
        ax.annotate(f"{TITLE[name]}  {med[-1]:g}", (len(wins) - 1, med[-1]), xytext=(9, dy), textcoords="offset points",
                    va="center", fontsize=8, color=INK)
        ax.annotate(f"{med[1]:g}", (1, med[1]), xytext=(0, 7 if name != "twitter16" else -13), textcoords="offset points",
                    ha="center", fontsize=8, color=INK2)
    ax.set(yscale="log", xticks=range(len(wins)), xticklabels=[w for w, _ in wins], xlim=(-0.2, len(wins) - 0.25),
           xlabel="early window (time since origin)", ylabel="median nodes per cascade (log scale)")
    ax.set_title("How much of a cascade a time window keeps", loc="left", fontsize=10, color=INK, fontweight="bold")
    ax.legend(loc="upper left", ncol=4, fontsize=8, bbox_to_anchor=(0, 1.0), handlelength=1.4, columnspacing=1.2)
    ax.set_ylim(1.5, 900)
    save(fig, "fig3_window_sizes.png")


def fig_features():
    fig, ax = plt.subplots(figsize=(7.4, 2.4))
    blank(ax, (-0.6, 10.9), (-1.75, 2.1), "Time features of node 5 (parent = node 3)")
    xs = np.arange(6) * 2.0
    ax.plot([-0.5, 10.6], [0, 0], color=INK2, lw=1.4, zorder=1)
    for i, x in enumerate(xs):
        node(ax, x, 0, i, root=i == 0, r=0.34)
        ax.text(x, -0.75, f"{TOY[i][1]} min", ha="center", fontsize=8, color=INK2)

    def bracket(a, b, y, tip, color, text, ty):
        ax.plot([a, a, b, b], [tip, y, y, tip], color=color, lw=2.2, zorder=2, solid_capstyle="round")
        ax.text((a + b) / 2, ty, text, ha="center", va="center", fontsize=8.5, color=INK)

    bracket(xs[0], xs[5], 1.45, 0.5, BLUE, "log_t: 45 min since the origin", 1.8)
    bracket(xs[3], xs[5] - 0.12, 0.85, 0.5, ORANGE, "log_dt_parent: 36 min since the parent", 1.15)
    bracket(xs[4], xs[5], -1.2, -0.95, GREEN, "log_dt_prev: 15 min since the previous node", -1.55)
    save(fig, "fig4_features.png")


def fig_scaling(k=50):
    caps = {name: ed.load(name, k=k) for name in DCOLOR}
    fig, axes = plt.subplots(2, 3, figsize=(7.4, 3.9), sharey=True)
    for j, feat in enumerate(("log_t", "log_dt_parent", "log_dt_prev")):
        for name, c in caps.items():
            col = c.x[:, c.feat_names.index(feat)][c.nodes.node_idx.to_numpy() > 0]
            for ax, vals in ((axes[0, j], col), (axes[1, j], (col - col.mean()) / col.std())):
                xs = np.sort(vals)[:: max(1, len(vals) // 400)]
                ax.plot(xs, np.linspace(0, 1, len(xs)), color=DCOLOR[name], lw=1.8, label=TITLE[name])
        axes[0, j].set_title(feat, fontsize=9, loc="left", color=INK, fontweight="bold")
        axes[0, j].set_xlabel("raw value: log(1 + minutes)")
        axes[1, j].set_xlabel("standardised per dataset")
    axes[0, 0].set_ylabel("share of nodes")
    axes[1, 0].set_ylabel("share of nodes")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, fontsize=8, bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout()
    save(fig, "fig5_scaling.png")


def fig_representations():
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.0), gridspec_kw={"width_ratios": [1, 1.25]})
    ax = axes[0]
    blank(ax, (-0.8, 5.0), (-0.6, 3.6), "Graph input (GraphSAGE)")
    for i, (p, _, x, y) in enumerate(TOY):
        if p >= 0:
            edge(ax, (TOY[p][2], TOY[p][3]), (x, y))
    for i, (p, _, x, y) in enumerate(TOY):
        node(ax, x, y, i, root=i == 0)
    ax.text(2.9, -0.2, "nodes + parent links", ha="center", fontsize=8, color=INK2)
    ax = axes[1]
    blank(ax, (-0.4, 8.6), (-1.6, 4.3), "Sequence input (GRU)")
    for row, n_real, lab in ((2.2, 8, "this cascade, 8 nodes"), (0.5, 3, "a shorter cascade: zero-padded")):
        for i in range(8):
            real = i < n_real
            ax.add_patch(Rectangle((i + 0.05, row), 0.9, 0.9, color=(INK if i == 0 else BLUE) if real else GRID, lw=0, zorder=2))
            ax.text(i + 0.5, row + 0.45, str(i) if real else "0", ha="center", va="center", fontsize=9, fontweight="bold",
                    color="white" if real else INK2, zorder=3)
        ax.text(0.05, row - 0.32, lab, fontsize=8, color=INK2, va="center")
    ax.annotate("", (8.1, 3.35), (0.0, 3.35), arrowprops={"arrowstyle": "->", "color": INK2, "lw": 1})
    ax.text(4.0, 3.52, "time order", ha="center", fontsize=8, color=INK2)
    ax.text(4.0, -1.1, "same nodes and features, no links", ha="center", fontsize=8, color=INK2)
    save(fig, "fig6_representations.png")


if __name__ == "__main__":
    fig_cleaning()
    fig_window()
    fig_window_sizes()
    fig_features()
    fig_scaling()
    fig_representations()
