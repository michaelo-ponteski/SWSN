"""Milestone 4 experiments -> artifacts/milestone4/results/*.jsonl (one JSON row per trained model and test set).

cv        inside each dataset: early windows x models x 5 stratified group folds (src/early_data.group_kfold)
transfer  inductive setting: train on one dataset, test on another (time features only, each dataset scaled
          with its own statistics, overlapping Twitter15/16 cascades removed from the test set)

Resumable: rows already in results/*.jsonl are skipped. Run datasets in parallel processes, e.g.
    uv run python src/run_m4.py cv --datasets gossipcop --threads 4
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import time
import warnings

warnings.filterwarnings("ignore", category=FutureWarning)  # torch.jit deprecation notice from PyG
warnings.filterwarnings("ignore", message=".*torch-scatter.*")

import numpy as np
import torch

import early_data as ed
import models as M

OUT = ed.DATA.parent / "artifacts" / "milestone4"
RESULTS = OUT / "results"  # one results_<exp>_<datasets>.jsonl per process, so runs can go in parallel
TAG = "run"
DATASETS = ("politifact", "gossipcop", "twitter15", "twitter16")
N_TIME = len(ed.FEATS)
# (label, h hours, k nodes). Datasets spread at very different speeds (M2 EDA), so the time grid is per source.
K_WINDOWS = [("k=5", None, 5), ("k=10", None, 10), ("k=20", None, 20), ("k=50", None, 50), ("full", None, None)]
H_WINDOWS = {"upfd": [("h=1h", 1, None), ("h=6h", 6, None), ("h=24h", 24, None), ("h=72h", 72, None)],
             "twitter": [("h=10min", 1 / 6, None), ("h=30min", 0.5, None), ("h=1h", 1, None), ("h=6h", 6, None)]}
# model -> (architecture, feature set); feature sets: time = 6 time features, bert = UPFD user/news BERT, both
CV_MODELS = {"sage_time": ("sage", "time"), "gru_time": ("gru", "time"), "lr_stats": ("lr", "time"),
             "upfd": ("sage", "bert"), "sage_time_bert": ("sage", "both"), "gru_time_bert": ("gru", "both"),
             "news_mlp": ("mlp", "bert")}
UPFD_NAMES = ed.UPFD
UPFD_ONLY = {"upfd", "sage_time_bert", "gru_time_bert", "news_mlp"}
TRANSFER_MODELS = ("sage_time", "gru_time", "lr_stats")


def windows(name: str):
    return K_WINDOWS + H_WINDOWS["upfd" if name in ed.UPFD else "twitter"]


def read_rows() -> list[dict]:
    return [json.loads(s) for f in sorted(RESULTS.glob("*.jsonl")) for s in f.read_text().splitlines() if s]


def done_keys() -> set:
    return {row["key"] for row in read_rows()} if RESULTS.exists() else set()


def write(row: dict) -> None:
    with (RESULTS / f"{TAG}.jsonl").open("a") as f:
        f.write(json.dumps(row) + "\n")


def cols(fs: str, n: int) -> slice:
    return {"time": slice(0, N_TIME), "bert": slice(N_TIME, n), "both": slice(0, n)}[fs]


def scaled(c: ed.Cascades, train_idx) -> torch.Tensor:
    """Standardise the time features with training-cascade statistics; BERT columns are used as is (as in UPFD)."""
    mu, sd = ed.fit_scaler(c, train_idx)
    mu[N_TIME:], sd[N_TIME:] = 0, 1
    return torch.from_numpy((c.x - mu) / sd)


def inputs(c: ed.Cascades, x: torch.Tensor, arch: str, fs: str):
    """Graph list or ragged sequence triple for one architecture and feature set."""
    xs = x[:, cols(fs, x.shape[1])].contiguous()
    if arch in ("sage", "mlp"):
        return ed.to_pyg(dataclasses.replace(c, x=xs.numpy()))
    return xs, c.ptr, torch.from_numpy(c.y)


def run_model(name, arch, data, stats, tr, te, y, hp, seed):
    """Train on tr, return P(fake) on te."""
    if arch == "lr":
        return M.lr_stats().fit(stats[tr], y[tr]).predict_proba(stats[te])[:, 1]
    batches = M.seq_batches if arch == "gru" else M.graph_batches
    in_dim = data[0].shape[1] if arch == "gru" else data[0].x.shape[1]
    M.set_seed(seed)
    net = {"sage": M.SageTime, "gru": M.GRUTime, "mlp": M.NewsMLP}[arch](in_dim)
    b = lambda idx, shuffle, s=0: batches(data, idx, shuffle, s)  # noqa: E731
    M.fit_nn(net, b, tr, hp["epochs"], hp["lr"], seed)
    return M.predict_nn(net, b, te)


def cv(names, model_names, quick: bool) -> None:
    done = done_keys()
    for name in names:
        hp = M.HPARAMS[name]
        mods = [m for m in model_names if name in ed.UPFD or m not in UPFD_ONLY]
        wins = [K_WINDOWS[1], K_WINDOWS[-1]] if quick else windows(name)
        for label, h, k in wins:
            todo = [m for m in mods if not (m == "news_mlp" and label != "full")]  # news only: window-independent
            c = None
            folds = None
            for fold_i in range(1 if quick else 5):
                keys = {m: f"cv|{name}|{label}|{m}|{fold_i}" for m in todo}
                if all(kk in done for kk in keys.values()):
                    continue
                if c is None:
                    c = ed.load(name, h=h, k=k, content="bert" if name in ed.UPFD else None)
                    folds = list(ed.group_kfold(c, n_splits=5, seed=0))
                    stats = M.window_stats(c)
                    g = ed.groups(c.graphs)
                tr, te = folds[fold_i]
                assert not set(g[tr]) & set(g[te]), "leakage group on both sides of the split"
                x = scaled(c, tr)
                cache = {}
                for m in todo:
                    if keys[m] in done:
                        continue
                    arch, fs = CV_MODELS[m]
                    view = "gru" if arch == "gru" else "graph"  # the news MLP reads the root of the graph view
                    if arch != "lr" and (view, fs) not in cache:
                        cache[(view, fs)] = inputs(c, x, arch, fs)
                    data = cache.get((view, fs))
                    t0 = time.time()
                    p = run_model(m, arch, data, stats, tr, te, c.y, hp, seed=fold_i)
                    row = {"key": keys[m], "exp": "cv", "dataset": name, "window": label, "h": h, "k": k,
                           "model": m, "fold": fold_i, "n_train": len(tr), "n_test": len(te),
                           "mean_nodes": float(np.diff(c.ptr)[te].mean()), **M.scores(c.y[te], p),
                           "secs": round(time.time() - t0, 1)}
                    write(row)
                    print(f"{name:10s} {label:8s} {m:15s} fold {fold_i}  auc {row['auc']:.3f} acc {row['acc']:.3f}"
                          f"  ({row['secs']}s)", flush=True)


def transfer(names, quick: bool, seeds=(0, 1, 2)) -> None:
    done = done_keys()
    for label, h, k in ([("k=20", None, 20)] if quick else [("k=20", None, 20), ("k=50", None, 50)]):
        loaded = {n: ed.load(n, h=h, k=k) for n in DATASETS}
        for src in names:
            cs = loaded[src]
            all_src = np.arange(len(cs))
            xs = scaled(cs, all_src)
            st = M.window_stats(cs)
            st_mu, st_sd = st.mean(0), st.std(0) + 1e-6
            src_inputs = {"sage": inputs(cs, xs, "sage", "time"), "gru": inputs(cs, xs, "gru", "time")}
            hp = M.HPARAMS[src]
            for m in TRANSFER_MODELS:
                arch = CV_MODELS[m][0]
                for seed in (seeds[:1] if arch == "lr" else seeds):
                    keys = {t: f"transfer|{label}|{src}|{t}|{m}|{seed}" for t in DATASETS if t != src}
                    if all(kk in done for kk in keys.values()):
                        continue
                    t0 = time.time()
                    if arch == "lr":
                        net = M.lr_stats().fit((st - st_mu) / st_sd, cs.y)
                    else:
                        M.set_seed(seed)
                        data = src_inputs[arch]
                        net = (M.SageTime if arch == "sage" else M.GRUTime)(N_TIME)
                        batches = M.seq_batches if arch == "gru" else M.graph_batches
                        M.fit_nn(net, lambda idx, sh, s=0: batches(data, idx, sh, s), all_src, hp["epochs"], hp["lr"], seed)
                    for tgt, key in keys.items():
                        ct = loaded[tgt]
                        te = ed.transfer_target(cs, ct)
                        if arch == "lr":
                            stt = M.window_stats(ct)[te]
                            p = net.predict_proba((stt - stt.mean(0)) / (stt.std(0) + 1e-6))[:, 1]
                        else:
                            xt = scaled(ct, te)  # target scaled with its own statistics (no labels used)
                            dt = inputs(ct, xt, arch, "time")
                            batches = M.seq_batches if arch == "gru" else M.graph_batches
                            p = M.predict_nn(net, lambda idx, sh, s=0: batches(dt, idx, sh, s), te)
                        row = {"key": key, "exp": "transfer", "window": label, "k": k, "src": src, "tgt": tgt,
                               "model": m, "seed": seed, "n_train": len(cs), "n_test": len(te),
                               **M.scores(ct.y[te], p), "secs": round(time.time() - t0, 1)}
                        write(row)
                        print(f"{label} {src:10s} -> {tgt:10s} {m:10s} seed {seed}  auc {row['auc']:.3f}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("exp", choices=["cv", "transfer"])
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS), choices=DATASETS)
    ap.add_argument("--models", nargs="+", default=list(CV_MODELS), choices=list(CV_MODELS))
    ap.add_argument("--quick", action="store_true", help="1 fold, 2 windows (smoke test)")
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    OUT.mkdir(parents=True, exist_ok=True)
    global RESULTS, TAG
    if a.quick:
        RESULTS = OUT / "quick"
    RESULTS.mkdir(parents=True, exist_ok=True)
    TAG = f"{a.exp}_{'_'.join(a.datasets)}"
    cv(a.datasets, a.models, a.quick) if a.exp == "cv" else transfer(a.datasets, a.quick)


if __name__ == "__main__":
    main()
