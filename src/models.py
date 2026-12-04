"""Milestone 4 models for early fake news detection, all trained on the same early-window inputs (src/early_data.py).

    SageTime    GraphSAGE on the early propagation tree - the UPFD architecture (1 SAGE layer, global max pool,
                root/news embedding concatenated) fed with the time features. With BERT-only features the same class
                is the UPFD baseline of Dou et al. (2021) applied to the early window.
    GRUTime     GRU over the same nodes in time order (sequence view, no edges).
    NewsMLP     root (news) embedding only - no propagation information (UPFD datasets).
    LRStats     logistic regression on a few window statistics (size, depth, speed).

Training follows the official UPFD code: Adam, weight decay 0.01, fixed number of epochs, last epoch evaluated.
"""
from __future__ import annotations

import os
import random

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch.nn.utils.rnn import pack_padded_sequence, pad_sequence
from torch_geometric.loader import DataLoader
from torch_geometric.nn import SAGEConv, global_max_pool
from torch_geometric.utils import add_self_loops, to_undirected

import early_data as ed

NHID, BATCH, WEIGHT_DECAY = 128, 128, 0.01
MAX_SEQ = 500  # longest node sequence the GRU reads (see seq_batches)
DEVICE = torch.device(os.environ.get("DEVICE", "cuda" if torch.cuda.is_available() else "cpu"))
# official UPFD hyper-parameters (GNN-FakeNews hyper_parameters.md, UPFD-SAGE) for the UPFD datasets; Twitter: no tuning yet
HPARAMS = {"politifact": {"epochs": 30, "lr": 0.01}, "gossipcop": {"epochs": 80, "lr": 0.001},
           "twitter15": {"epochs": 50, "lr": 0.005}, "twitter16": {"epochs": 50, "lr": 0.005}}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class SageTime(torch.nn.Module):
    """Port of the UPFD model (GNN-FakeNews gnn.py): SAGEConv -> ReLU -> global max pool, concat with the root node."""

    def __init__(self, in_dim: int, nhid: int = NHID):
        super().__init__()
        self.conv = SAGEConv(in_dim, nhid)
        self.lin0, self.lin1, self.lin2 = torch.nn.Linear(in_dim, nhid), torch.nn.Linear(2 * nhid, nhid), torch.nn.Linear(nhid, 2)

    def forward(self, b):
        ei = to_undirected(b.edge_index, num_nodes=b.num_nodes)  # as in UPFD: undirected tree with self-loops
        ei, _ = add_self_loops(ei, num_nodes=b.num_nodes)
        h = global_max_pool(F.relu(self.conv(b.x, ei)), b.batch)
        root = F.relu(self.lin0(b.x[b.ptr[:-1]]))
        return self.lin2(F.relu(self.lin1(torch.cat([h, root], 1))))


class GRUTime(torch.nn.Module):
    """GRU over the nodes in time order; the last hidden state is classified."""

    def __init__(self, in_dim: int, nhid: int = NHID):
        super().__init__()
        self.gru, self.out = torch.nn.GRU(in_dim, nhid, batch_first=True), torch.nn.Linear(nhid, 2)

    def forward(self, b):
        x, lengths = b
        _, h = self.gru(pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False))
        return self.out(h[-1])


class NewsMLP(torch.nn.Module):
    """The news branch of the UPFD model alone (root embedding -> MLP)."""

    def __init__(self, in_dim: int, nhid: int = NHID):
        super().__init__()
        self.lin0, self.lin2 = torch.nn.Linear(in_dim, nhid), torch.nn.Linear(nhid, 2)

    def forward(self, b):
        return self.lin2(F.relu(self.lin0(b.x[b.ptr[:-1]])))


# ---------------------------------------------------------------- batching: (inputs, y) pairs for both views

def graph_batches(graphs, idx, shuffle: bool, seed: int = 0):
    loader = DataLoader([graphs[i] for i in idx], batch_size=BATCH, shuffle=shuffle,
                        generator=torch.Generator().manual_seed(seed) if shuffle else None)
    return ((b, b.y) for b in loader)


def seq_batches(seq, idx, shuffle: bool, seed: int = 0):
    """seq = (x [n_nodes, F] tensor, ptr, y tensor); each batch is zero-padded to its own longest cascade.

    The GRU reads at most the first MAX_SEQ nodes of a window. This only shortens Twitter cascades in the widest windows
    (23 % of them exceed 500 nodes; UPFD max 497); cuDNN fails / crawls on 3000-step sequences otherwise."""
    x, ptr, y = seq
    idx = np.random.default_rng(seed).permutation(idx) if shuffle else np.asarray(idx)
    for part in np.array_split(idx, max(1, int(np.ceil(len(idx) / BATCH)))):
        xs = [x[ptr[i]:min(ptr[i + 1], ptr[i] + MAX_SEQ)] for i in part]
        yield (pad_sequence(xs, batch_first=True), torch.tensor([len(s) for s in xs])), y[torch.as_tensor(part)]


def to_device(inputs):
    if isinstance(inputs, tuple):  # (padded x, lengths); pack_padded_sequence wants lengths on the CPU
        return inputs[0].to(DEVICE, non_blocking=True), inputs[1]
    return inputs.to(DEVICE)


def fit_nn(model, batches, idx, epochs: int, lr: float, seed: int):
    """batches(idx, shuffle, seed) -> iterable of (inputs, y)."""
    set_seed(seed)
    model.to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=WEIGHT_DECAY)
    model.train()
    for ep in range(epochs):
        for inputs, y in batches(idx, True, seed * 1000 + ep):
            opt.zero_grad()
            F.cross_entropy(model(to_device(inputs)), y.to(DEVICE)).backward()
            opt.step()
    return model


@torch.no_grad()
def predict_nn(model, batches, idx) -> np.ndarray:
    model.eval()
    return torch.cat([F.softmax(model(to_device(inputs)), 1)[:, 1].cpu() for inputs, _ in batches(idx, False)]).numpy()


# ---------------------------------------------------------------- window statistics baseline

STATS = ["log_size", "max_depth", "root_share", "log_t_last", "mean_log_dt_parent", "log_t_5th"]


def window_stats(c: ed.Cascades) -> np.ndarray:
    """[n_graphs, len(STATS)] from the unscaled time features of the window."""
    log_t, log_dtp, depth = c.x[:, 0], c.x[:, 1], c.x[:, 3]
    n = np.diff(c.ptr)
    out = np.zeros((len(c), len(STATS)), np.float32)
    for i, (s, e) in enumerate(zip(c.ptr[:-1], c.ptr[1:])):
        d = depth[s:e]
        out[i] = [np.log1p(n[i]), d.max(), (d == 1).sum() / max(n[i] - 1, 1), log_t[e - 1],
                  log_dtp[s + 1:e].mean() if n[i] > 1 else 0.0, log_t[min(s + 5, e - 1)]]
    return out


def lr_stats():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))


def scores(y: np.ndarray, p: np.ndarray) -> dict:
    pred = (p >= 0.5).astype(int)
    auc = roc_auc_score(y, p) if len(np.unique(y)) == 2 else float("nan")
    return {"acc": float(accuracy_score(y, pred)), "f1": float(f1_score(y, pred, average="macro")), "auc": float(auc)}
