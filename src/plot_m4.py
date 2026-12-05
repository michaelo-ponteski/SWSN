"""Figures and tables for Milestone 4 from artifacts/milestone4/results/*.jsonl -> artifacts/milestone4/*.png, tables.md"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import run_m4 as R

OUT = R.OUT
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
TITLE = {"politifact": "PolitiFact", "gossipcop": "GossipCop", "twitter15": "Twitter15", "twitter16": "Twitter16"}
# categorical slots in fixed order (validated reference palette); a model keeps its colour in every figure
MODEL = {  # model -> (label, colour, marker, line style)
    "sage_time": ("GraphSAGE + time (ours)", "#257de0", "o", "-"),
    "gru_time": ("GRU + time (ours)", "#f47230", "s", "-"),
    "lr_stats": ("LogReg on window stats", "#00b894", "^", "-"),
    "upfd": ("UPFD (BERT, no time)", "#f2a600", "D", "--"),
    "sage_time_bert": ("GraphSAGE + time + BERT", "#6a4ce2", "o", "-"),
    "gru_time_bert": ("GRU + time + BERT", "#ee7fac", "s", "-"),
    "news_mlp": ("news text only", "#666666", None, ":"),
}
plt.rcParams.update({"font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.7, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False, "figure.facecolor": SURFACE,
                     "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE, "savefig.dpi": 170, "savefig.bbox": "tight"})


def load() -> pd.DataFrame:
    return pd.DataFrame(R.read_rows())


def agg(df: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    g = df.groupby(by)
    out = g[["auc", "acc", "f1"]].agg(["mean", "std"])
    out.columns = [f"{a}_{b}" for a, b in out.columns]
    out["n"] = g.size()
    return out.reset_index()


def curves(cv: pd.DataFrame, labels: list[str], xlabels: dict, fname: str, title: str) -> None:
    a = agg(cv, ["dataset", "window", "model"])
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.3), sharey=False)
    for ax, name in zip(axes, R.DATASETS):
        x = np.arange(len(labels))
        for m, (lab, col, mk, ls) in MODEL.items():
            s = a[(a.dataset == name) & (a.model == m)].set_index("window")
            if s.empty:
                continue
            if m == "news_mlp":  # window-independent reference line
                ax.axhline(s.auc_mean.iloc[0], color=col, ls=ls, lw=1.5, label=lab)
                continue
            s = s.reindex(labels)
            ax.plot(x, s.auc_mean, color=col, marker=mk, ms=5, lw=2, ls=ls, label=lab, mec=SURFACE, mew=1)
            ax.fill_between(x, s.auc_mean - s.auc_std, s.auc_mean + s.auc_std, color=col, alpha=0.12, lw=0)
        names = xlabels[name] if isinstance(xlabels, dict) and name in xlabels else labels
        ax.set_xticks(x, [n.split("=")[-1] for n in names])
        ax.set_title(TITLE[name], loc="left", fontsize=10, color=INK, fontweight="bold")
        ax.set_ylim(0.45, 1.0)
        ax.axhline(0.5, color=INK2, lw=0.6)
    axes[0].set_ylabel("ROC AUC (5-fold, mean ± sd)")
    for ax in axes:
        ax.set_xlabel(title)
    h, l = [], []
    for ax in axes:
        for hh, ll in zip(*ax.get_legend_handles_labels()):
            if ll not in l:
                h.append(hh)
                l.append(ll)
    fig.legend(h, l, loc="lower center", ncol=len(l), bbox_to_anchor=(0.5, -0.08), fontsize=8.5)
    fig.savefig(OUT / fname)
    plt.close(fig)


def ablation(cv: pd.DataFrame) -> None:
    a = agg(cv, ["dataset", "window", "model"])
    wins = ["k=5", "k=20", "full"]
    feats = [("upfd", "user history (BERT) = UPFD"), ("sage_time", "time only"), ("sage_time_bert", "time + user history")]
    cols = ["#f2a600", "#257de0", "#6a4ce2"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.0), sharey=True)
    for ax, name in zip(axes, R.UPFD_NAMES):
        w = 0.26
        for j, ((m, lab), col) in enumerate(zip(feats, cols)):
            s = a[(a.dataset == name) & (a.model == m)].set_index("window").reindex(wins)
            xs = np.arange(len(wins)) + (j - 1) * (w + 0.02)
            ax.bar(xs, s.auc_mean, w, color=col, label=lab, yerr=s.auc_std, error_kw={"lw": 1, "ecolor": INK2})
            for xx, v, e in zip(xs, s.auc_mean, s.auc_std.fillna(0)):  # label above the error bar
                ax.text(xx, v + e + 0.01, f"{v:.2f}", ha="center", fontsize=7.5, color=INK)
        ax.set_xticks(np.arange(len(wins)), ["first 5 nodes", "first 20 nodes", "full cascade"])
        ax.set_title(TITLE[name] + " - GraphSAGE", loc="left", fontsize=10, color=INK, fontweight="bold")
        ax.set_ylim(0.4, 1.08)
    axes[0].set_ylabel("ROC AUC")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.1), fontsize=8.5)
    fig.savefig(OUT / "fig3_features.png")
    plt.close(fig)


def transfer_matrix(df: pd.DataFrame, cv: pd.DataFrame, window: str) -> pd.DataFrame:
    t = df[(df.exp == "transfer") & (df.window == window)]
    mats = {}
    for m in R.TRANSFER_MODELS:
        mat = pd.DataFrame(np.nan, index=list(R.DATASETS), columns=list(R.DATASETS))
        for (s, tg), v in t[t.model == m].groupby(["src", "tgt"]).auc.mean().items():
            mat.loc[s, tg] = v
        for name in R.DATASETS:  # diagonal: in-dataset 5-fold CV at the same window
            v = cv[(cv.dataset == name) & (cv.window == window) & (cv.model == m)].auc
            mat.loc[name, name] = v.mean() if len(v) else np.nan
        mats[m] = mat
    return mats


def transfer_fig(mats: dict, window: str) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.8), sharey=True, gridspec_kw={"wspace": 0.08})
    # diverging around 0.5 (chance): blue = the signal transfers, red = it transfers inverted
    for ax, (m, mat) in zip(axes, mats.items()):
        im = ax.imshow(mat.to_numpy(dtype=float), cmap="RdBu", vmin=0.1, vmax=0.9)
        for i in range(4):
            for j in range(4):
                v = mat.iat[i, j]
                if np.isfinite(v):
                    ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=9,
                            color="white" if abs(v - 0.5) > 0.27 else INK, fontweight="bold" if i == j else "normal")
        ax.set_xticks(range(4), [TITLE[n] for n in mat.columns], rotation=30, ha="right")
        ax.set_yticks(range(4), [TITLE[n] for n in mat.index])
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.grid(False)
        ax.set_title(MODEL[m][0], loc="left", fontsize=10, color=INK, fontweight="bold")
        ax.set_xlabel("test dataset")
    axes[0].set_ylabel("training dataset")
    cb = fig.colorbar(im, ax=axes, shrink=0.8, pad=0.02)
    cb.set_label("ROC AUC (0.5 = chance)")
    fig.suptitle(f"Train on one dataset, test on another ({window.replace('k=', 'first ')} nodes; diagonal = in-dataset CV)",
                 x=0.06, ha="left", fontsize=10, color=INK)
    fig.savefig(OUT / f"fig4_transfer_{window.replace('=', '')}.png")
    plt.close(fig)


def tables(df: pd.DataFrame, cv: pd.DataFrame) -> None:
    a = agg(cv, ["dataset", "window", "model"])
    lines = ["# Milestone 4 results (generated by src/plot_m4.py)", "",
             "ROC AUC / accuracy / macro-F1, mean ± sd over 5 stratified group folds.", ""]
    for name in R.DATASETS:
        lines += [f"## {TITLE[name]}", "", "| window | " + " | ".join(MODEL[m][0] for m in MODEL if m in set(a[a.dataset == name].model)) + " |"]
        ms = [m for m in MODEL if m in set(a[a.dataset == name].model)]
        lines.append("|---" * (len(ms) + 1) + "|")
        for w, *_ in R.windows(name):
            cells = []
            for m in ms:
                s = a[(a.dataset == name) & (a.window == w) & (a.model == m)]
                if m == "news_mlp":
                    s = a[(a.dataset == name) & (a.model == m)]
                cells.append(f"{s.auc_mean.iloc[0]:.3f} ± {s.auc_std.iloc[0]:.3f}<br>acc {s.acc_mean.iloc[0]:.3f}, F1 {s.f1_mean.iloc[0]:.3f}"
                             if len(s) else "-")
            lines.append(f"| {w} | " + " | ".join(cells) + " |")
        lines.append("")
    for window in sorted(df[df.exp == "transfer"].window.unique()):
        for m, mat in transfer_matrix(df, cv, window).items():
            lines += [f"## Transfer, {window}, {MODEL[m][0]} (rows: train, columns: test; diagonal = CV)", "",
                      "| train \\ test | " + " | ".join(TITLE[n] for n in mat.columns) + " |", "|---" * 5 + "|"]
            for s in mat.index:
                lines.append(f"| {TITLE[s]} | " + " | ".join(f"{v:.3f}" for v in mat.loc[s]) + " |")
            lines.append("")
    (OUT / "tables.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    df = load()
    cv = df[df.exp == "cv"]
    k_labels = [w for w, *_ in R.K_WINDOWS]
    curves(cv, k_labels, {}, "fig1_auc_vs_k.png", "first k nodes (root included)")
    h_up = [w for w, *_ in R.H_WINDOWS["upfd"]]
    h_tw = [w for w, *_ in R.H_WINDOWS["twitter"]]
    cvh = cv.copy()
    # one x grid for both sources: position i = i-th time window of that dataset's own grid
    grid = {n: (h_up if n in R.UPFD_NAMES else h_tw) for n in R.DATASETS}
    pos = cvh.apply(lambda r: f"t{grid[r.dataset].index(r.window)}" if r.window in grid[r.dataset] else None, axis=1)
    keep = pos.notna() | (cvh.model == "news_mlp")
    cvh, pos = cvh[keep].copy(), pos[keep]
    cvh.loc[cvh.model != "news_mlp", "window"] = pos[cvh.model != "news_mlp"]
    xl = grid
    curves(cvh, [f"t{i}" for i in range(4)], xl, "fig2_auc_vs_h.png", "first h hours / minutes")
    ablation(cv)
    for window in sorted(df[df.exp == "transfer"].window.unique()):
        transfer_fig(transfer_matrix(df, cv, window), window)
    tables(df, cv)
    print("written to", OUT)


if __name__ == "__main__":
    main()
