"""Model inputs for early detection, built from data/processed (README, section Data).

A cascade is first cut to an early window (first h hours and/or first k nodes - always a prefix of its node
table), then the same per-node feature matrix is exposed in two shapes:
    graph      torch_geometric Data (x, edge_index parent -> child, y)        -> GNN
    sequence   padded [T, F] tensor of the nodes in time order, plus length   -> RNN / time-series model
The temporal-structural features (FEATS) exist for all four datasets, so a model trained on one dataset can be
applied to another (inductive / cross-dataset setting). UPFD user features can be appended with `content=`.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
from sklearn.model_selection import StratifiedGroupKFold
from torch_geometric.data import Data

DATA = Path(__file__).resolve().parent.parent / "data"
UPFD = ("politifact", "gossipcop")
# log minutes since origin / since the parent / since the previous node, depth, log position in time order, root flag
FEATS = ["log_t", "log_dt_parent", "log_dt_prev", "depth", "log_rank", "is_root"]


@dataclass
class Cascades:
    name: str
    graphs: pd.DataFrame  # one row per cascade (row position = graph index used everywhere below)
    nodes: pd.DataFrame   # nodes inside the window, sorted by (graph, node_idx); column `g` = graph index
    x: np.ndarray         # [n_nodes, n_features] float32, rows aligned with `nodes`
    ptr: np.ndarray       # [n_graphs + 1] row offsets: nodes of graph i are x[ptr[i]:ptr[i + 1]]
    feat_names: list[str]
    y: np.ndarray         # [n_graphs] int64

    def __len__(self) -> int:
        return len(self.graphs)


def load(name: str, h: float | None = None, k: int | None = None, content: str | None = None,
         binary: bool = True) -> Cascades:
    """Cascades of one dataset cut to the first `h` hours and/or the first `k` nodes (root included in k).

    content: UPFD only - 'profile' (10), 'spacy' (300), 'bert' (768) or 'content' (310) user features, appended to FEATS.
    binary:  label 1 = fake, 0 = real; Twitter 'unverified' cascades are dropped. False keeps the original classes.
    """
    d = DATA / "processed" / name
    graphs, nodes = pd.read_parquet(d / "graphs.parquet"), pd.read_parquet(d / "nodes.parquet")
    idx, par, t = nodes.node_idx.to_numpy(), nodes.parent_idx.to_numpy(), nodes.t_min.to_numpy()
    first = np.arange(len(nodes)) - idx  # row of the root of each node's cascade
    assert (idx[first] == 0).all(), "nodes must be stored cascade by cascade in node_idx order"
    root = par < 0
    t_parent = t[first + np.maximum(par, 0)]
    t_prev = np.where(root, t, np.r_[0.0, t[:-1]])
    # computed on the full table: a window is a prefix, so parent and previous node are always inside it
    x = np.c_[np.log1p(t), np.log1p(t - t_parent), np.log1p(t - t_prev), nodes.depth, np.log1p(idx), root]

    graphs = graphs[graphs.label_binary.notna()] if binary else graphs
    graphs = graphs.reset_index(drop=True)
    g = nodes.graph_id.map(pd.Series(graphs.index, index=graphs.graph_id)).to_numpy(dtype=float)
    keep = ~np.isnan(g)
    if h is not None:
        keep &= t <= h * 60
    if k is not None:
        keep &= idx < k
    nodes, x = nodes[keep].assign(g=g[keep].astype(np.int64)).reset_index(drop=True), x[keep].astype(np.float32)
    assert (np.diff(nodes.g) >= 0).all()
    feat_names = list(FEATS)
    if content is not None:
        assert name in UPFD, "user features exist only for UPFD"
        m = sp.load_npz(DATA / "raw" / "upfd" / name / f"new_{content}_feature.npz").tocsr()
        x = np.hstack([x, m[nodes.feat_row.to_numpy()].toarray().astype(np.float32)])
        feat_names += [f"{content}_{i}" for i in range(m.shape[1])]
    ptr = np.r_[0, np.cumsum(np.bincount(nodes.g, minlength=len(graphs)))]
    y = np.array(graphs["label_binary" if binary else "label"], dtype=np.int64)
    return Cascades(name, graphs, nodes, x, ptr, feat_names, y)


def fit_scaler(c: Cascades, idx: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Per-feature mean / std over the nodes of the cascades `idx` (training cascades; default: all)."""
    rows = np.ones(len(c.x), bool) if idx is None else np.isin(c.nodes.g.to_numpy(), idx)
    mu, sd = c.x[rows].mean(0), c.x[rows].std(0)
    return mu, np.where(sd > 0, sd, 1).astype(np.float32)


def _x(c: Cascades, scaler) -> torch.Tensor:
    return torch.from_numpy(c.x if scaler is None else (c.x - scaler[0]) / scaler[1])


def to_pyg(c: Cascades, scaler=None) -> list[Data]:
    """One Data per cascade; edges are directed parent -> child (apply ToUndirected in the model if needed)."""
    x, y = _x(c, scaler), torch.from_numpy(c.y)
    idx, par = torch.tensor(c.nodes.node_idx.to_numpy()), torch.tensor(c.nodes.parent_idx.to_numpy())
    out = []
    for i in range(len(c)):
        s, e = c.ptr[i], c.ptr[i + 1]
        out.append(Data(x=x[s:e], edge_index=torch.stack([par[s + 1:e], idx[s + 1:e]]), y=y[i:i + 1], gid=i))
    return out


def to_padded(c: Cascades, scaler=None, max_len: int | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(x [n_graphs, T, F] zero-padded, lengths [n_graphs], y [n_graphs]); sequences keep their first max_len nodes."""
    x, n = _x(c, scaler), np.diff(c.ptr)
    n = n if max_len is None else np.minimum(n, max_len)
    out = torch.zeros(len(c), int(n.max()), x.size(1))
    for i, (s, m) in enumerate(zip(c.ptr[:-1], n)):
        out[i, :m] = x[s:s + m]
    return out, torch.from_numpy(n), torch.from_numpy(c.y)


def groups(graphs: pd.DataFrame) -> np.ndarray:
    """Leakage groups: identical cascades (UPFD) or identical source texts (Twitter) must stay in one fold."""
    return graphs.dup_group.to_numpy() if "dup_group" in graphs else pd.factorize(graphs.text_norm)[0]


def group_kfold(c: Cascades, n_splits: int = 5, seed: int = 0):
    """Stratified, group-aware (train_idx, test_idx) pairs."""
    return StratifiedGroupKFold(n_splits, shuffle=True, random_state=seed).split(c.y, c.y, groups(c.graphs))


def transfer_target(src: Cascades, tgt: Cascades) -> np.ndarray:
    """Cascades of `tgt` that are safe to test on after training on `src` (drops the Twitter15/16 overlap)."""
    ok = np.ones(len(tgt), bool)
    if "text_norm" in src.graphs and "text_norm" in tgt.graphs:
        ok = ~(tgt.graphs.graph_id.isin(src.graphs.graph_id) | tgt.graphs.text_norm.isin(src.graphs.text_norm)).to_numpy()
    return np.flatnonzero(ok)
