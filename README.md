# Early Fake News Detection

Time-aware graph vs. time-series representations of news propagation (Semantic Web and Social Networks, PUT).

## Setup

```bash
uv sync                          # Python 3.11 + dependencies from uv.lock
./download_data.sh               # ~1.6 GB, checksummed, resumable -> data/archives, data/raw (read-only)
uv run python src/build_data.py  # data/raw -> data/processed (~2 min)
uv run --with jupyter jupyter lab notebooks/           # notebooks, see below
```

Windows: run `download_data.sh` in Git Bash (it creates directory junctions instead of symlinks) or in WSL.

## Notebooks

| notebook | content |
|---|---|
| `notebooks/eda.ipynb` | exploratory analysis (figures also saved to `artifacts/eda/`) |
| `notebooks/intro_data_tools.ipynb` | tool introduction: pandas + Parquet, scikit-learn (grouped cross-validation), matplotlib |
| `notebooks/intro_pyg.ipynb` | tool introduction: PyTorch Geometric (graph model) and PyTorch (sequence model) on the same cascades |
| `notebooks/preprocessing.ipynb` | preprocessing end to end: cleaning summary, early windows, node features and scaling, graph / sequence inputs, leakage-safe splits, cross-dataset protocol |

Re-execute one in place: `uv run --with jupyter jupyter nbconvert --to notebook --execute --inplace notebooks/<name>.ipynb`.

Milestone 2 report: `report/eda_report.pdf` (LaTeX source next to it; figures from `artifacts/eda/`).
Milestone 3 (tools, step-by-step preprocessing, models): `report/milestone3.md`; its figures: `uv run python src/plot_milestone3.py` -> `artifacts/milestone3/`.
Milestone 4 (first experimental results): `report/milestone4.md`; how to reproduce it: [Experiments](#experiments-milestone-4).

## Experiments (Milestone 4)

```bash
cd src
uv run python run_m4.py cv --quick --datasets politifact   # smoke test, ~1 min -> artifacts/milestone4/quick/
uv run python run_m4.py cv --datasets politifact            # one process per dataset; run them in parallel
uv run python run_m4.py cv --datasets gossipcop             #   (slowest: ~3 h on one GPU)
uv run python run_m4.py cv --datasets twitter15
uv run python run_m4.py cv --datasets twitter16
uv run python run_m4.py transfer                            # cross-dataset setting, ~20 min
uv run python plot_m4.py                                    # figures + tables.md -> artifacts/milestone4/
```

- **cv**: every dataset x early window (first k = 5, 10, 20, 50 nodes, full cascade; first h hours on a per-dataset
  grid) x model x 5 stratified folds that keep duplicate cascades together (`early_data.group_kfold`).
- **transfer**: train on one dataset, test on another (first 20 / 50 nodes, time features only, 3 seeds).
- Models (`src/models.py`): GraphSAGE + time features (ours), GRU + time features (ours), logistic regression on window
  statistics, the UPFD model on the same window (BERT user history, no time), and the news text alone.
- Every result is one line in `artifacts/milestone4/results/*.jsonl`; an interrupted run continues where it stopped.
- GPU: `uv.lock` installs the CPU build of PyTorch, which is fine for the graph models but slow for the GRU on long
  Twitter cascades. To use an NVIDIA GPU, install the CUDA build of the same version into the environment
  (`uv pip install torch==2.14.1+cu130 --index-url https://download.pytorch.org/whl/cu130`) and run
  `.venv/Scripts/python` (or `.venv/bin/python`, or `uv run --no-sync python`): a plain `uv run` syncs the
  environment back to the locked CPU build.
  `DEVICE=cpu` forces the CPU.

## Data

| dataset | source | cascades | label |
|---|---|---|---|
| politifact, gossipcop | UPFD (Dou et al., SIGIR 2021), same files as `torch_geometric.datasets.UPFD`; per-node timestamps from [GNN-FakeNews](https://github.com/safe-graph/GNN-FakeNews) | 314, 5464 | real / fake |
| twitter15, twitter16 | Ma et al., ACL 2017 (`rumdetect2017.zip`) | 1490, 818 | non-rumor / false / true / unverified |

`data/processed/<dataset>/` (parquet):

- **nodes**: `graph_id, node_idx, parent_idx, depth, t_min, user_id` + raw fields
  (UPFD: `t_unix`, `feat_row` = row in `data/raw/upfd/<name>/new_*_feature.npz`; Twitter: `t_raw_min`, `tweet_id`, `t_clamped`).
  `node_idx` is time order (root = 0), `parent_idx < node_idx` and parent time <= child time, so the first *k* nodes
  or all nodes with `t_min <= h` always form a connected early-propagation tree.
- **graphs**: `graph_id, label, label_name, label_binary, n_nodes, max_depth, t_span_min` + per-dataset fields
  (UPFD: `news_id, pyg_split, t0_unix, dup_group`; Twitter: `text, text_norm, also_in_other_twitter, n_multi_parent`).
- **edges_raw** (Twitter): every raw edge, `in_tree`, `dropped_reason` - to try other parent rules without re-parsing.

Preprocessing decisions:

1. **Time origin**: Twitter delays are relative to the source tweet; UPFD news nodes have no timestamp, so t = 0 is the first engagement.
2. **Node identity**: UPFD node = one post (a user may repeat); Twitter node = one user (uid is unique per tree; the raw `tweet_id` field is not a node id).
3. **Twitter parents**: ~1 % of nodes have several candidate parents, which explains 98 % of time-inverted edges.
   We take the most recent earlier node (latest exposure); self-loops and edges into the root are dropped. Every tree ends up time-consistent.
4. **Posts before the source tweet** (736 nodes in 27 trees): `t_min` clamped to 0, raw value kept.
5. **Binary labels**: fake = `false`, real = `true` + `non-rumor`, `unverified` = NA (veracity unknown). UPFD: 1 = fake.
6. **Leakage**: 169 cascades are in both Twitter15 and Twitter16 (`also_in_other_twitter`, drop when pooling);
   repeated source texts share `text_norm`; UPFD has 4 + 35 groups of different news with identical cascades (`dup_group`).
   Use these as groups when splitting.

## Model inputs

`src/early_data.py` turns `data/processed` into model inputs (walk-through in `notebooks/preprocessing.ipynb`):

```python
import early_data as ed                               # with src/ on sys.path
c = ed.load("gossipcop", h=3, k=50, content="bert")   # first 3 hours and at most 50 nodes; 6 time features + UPFD BERT
tr, te = next(ed.group_kfold(c, n_splits=5, seed=0))  # stratified, leakage groups kept together
scaler = ed.fit_scaler(c, tr)                         # statistics of the training cascades only
graphs = ed.to_pyg(c, scaler)                         # list of torch_geometric Data (edges parent -> child)
x, lengths, y = ed.to_padded(c, scaler)               # [cascades, time steps, features] for sequence models
```

The six temporal-structural node features (`ed.FEATS`) exist for all four datasets, so a model trained on one dataset
can be tested on another (`ed.transfer_target(src, tgt)` drops target cascades that also occur in the source;
scale the target with its own statistics).

## Milestone 1 scripts

`src/upfd_*.py`, `src/smoke_test.py`, `src/plot_early.py` (outputs in `artifacts/`) read UPFD through PyG;
`download_data.sh` links `data/upfd/<name>/raw` to the raw files so nothing is downloaded twice.
