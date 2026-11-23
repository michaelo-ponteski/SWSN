# Milestone 3 - tools, models, preprocessing

Project: early fake news detection from propagation cascades. A *cascade* is the tree of posts that spread one news item:
the root is the news (or the source tweet), every other node is one share, and an edge parent -> child means
"the child shared it from the parent". We want to classify a cascade as fake or real from its first hours or first few shares only.

This document describes the tools we use, how the data is preprocessed step by step, and which models the
preprocessed data is prepared for.

## 1. Tools

| tool | what we use it for | why |
|---|---|---|
| Python 3.11 + uv | everything, environment | `uv sync` installs exactly the versions from `uv.lock` |
| pandas + Parquet (PyArrow) | cascade tables | 1.3 M nodes; one cascade or one early window can be read without loading the rest |
| NumPy / SciPy | feature matrices | UPFD user features are stored as sparse matrices |
| PyTorch Geometric | graph model | has the UPFD datasets of our main paper, GraphSAGE layers, batching and pooling of graphs of different sizes |
| PyTorch | sequence model, training | GRU on variable-length sequences; the same training loop for both models |
| scikit-learn | baselines, evaluation | logistic regression, AUC / F1, cross-validation that keeps duplicate cascades together |
| matplotlib, Jupyter | figures, notebooks | |
| Git + GitHub | code, team work | changes go through pull requests |
| LaTeX | reports | |

## 2. Introductory notebooks

- [`notebooks/intro_data_tools.ipynb`](../notebooks/intro_data_tools.ipynb) - pandas + Parquet, scikit-learn, matplotlib on our data
- [`notebooks/intro_pyg.ipynb`](../notebooks/intro_pyg.ipynb) - PyTorch Geometric and PyTorch: the same cascades as a graph (GraphSAGE) and as a sequence (GRU)

## 3. Preprocessing step by step

Code: [`download_data.sh`](../download_data.sh), [`src/build_data.py`](../src/build_data.py) (steps 1-3),
[`src/early_data.py`](../src/early_data.py) (steps 4-8). Everything below is also run on the real data in
[`notebooks/preprocessing.ipynb`](../notebooks/preprocessing.ipynb).

### Step 1 - Loading the raw data

`download_data.sh` downloads the archives, checks their SHA-256 sums and unpacks them read-only. We use four datasets from two sources:

| dataset | source | cascades | nodes | labels |
|---|---|---|---|---|
| PolitiFact | UPFD (Dou et al. 2021) | 314 | 41,054 | real / fake |
| GossipCop | UPFD | 5,464 | 314,262 | real / fake |
| Twitter15 | Ma et al. 2017 | 1,490 | 599,196 | non-rumor / false / true / unverified |
| Twitter16 | Ma et al. 2017 | 818 | 347,828 | non-rumor / false / true / unverified |

The two sources are stored very differently:

| | Twitter15/16 | UPFD (PolitiFact, GossipCop) |
|---|---|---|
| files | one text file per cascade, one edge per line: `[user, tweet, delay] -> [user, tweet, delay]` | one edge list for the whole dataset + files assigning nodes to cascades |
| node | a user (appears once per cascade) | a post (a user can appear several times) |
| time | delay in minutes after the source tweet | UNIX timestamp of every post; the news itself has none |
| node features | none | user profile (10), spaCy (300), BERT (768) |

### Step 2 - Cleaning: from raw edges to a tree

The raw Twitter15/16 files are not trees. We fix four kinds of problems:

![Raw edges and the cleaned tree](../artifacts/milestone3/fig1_cleaning.png)

| problem | what we do | Twitter15 | Twitter16 |
|---|---|---|---|
| self-loop (a node points to itself) | drop the edge | 732 | 450 |
| edge pointing back into the root | drop the edge | 290 | 159 |
| node with several candidate parents | keep the most recent earlier one, drop the others | 7,071 | 4,550 |
| post dated before the source tweet | set its time to 0 (raw value is kept) | 546 | 190 |

Numbers are dropped edges (last row: nodes). About 1 % of the nodes have several candidate parents; in the raw files it is the
same user and the same tweet listed under different parents, so we have to choose one. We assume that a user reacts to the
last post they saw. All raw edges are kept in a separate table (`edges_raw`) with the reason why they were dropped.

UPFD needs no such cleaning (every node already has exactly one parent). There we only attach the timestamps and set
t = 0 at the first share, because the news itself has no timestamp.

For Twitter15/16 we also make a binary label: fake = `false`, real = `true` + `non-rumor`. `unverified` cascades
(374 and 201) are left out because their veracity is unknown.

### Step 3 - One common format

After cleaning, all four datasets are saved in the same two Parquet tables (`data/processed/<dataset>/`):

- `graphs` - one row per cascade: id, label, number of nodes, depth, time span
- `nodes` - one row per node: `graph_id`, `node_idx`, `parent_idx`, `depth`, `t_min` (minutes since the origin)

Nodes are numbered in time order (root = 0). The important property is that **a parent always comes before its child**,
both in the numbering and in time. Thanks to this, the first rows of a cascade always form a valid tree, so "take the
beginning of a cascade" is a simple row filter. The code checks this with assertions on every node before saving.

### Step 4 - Early window

The model may only see the beginning of a cascade. We support two cuts, which can be combined:

- `k` - the first k nodes (root included)
- `h` - all nodes from the first h hours

![An early window on a real cascade](../artifacts/milestone3/fig2_window.png)

The datasets spread at very different speeds, so the same time window keeps very different amounts of data:

![Median number of nodes inside a time window](../artifacts/milestone3/fig3_window_sizes.png)

| median nodes per cascade | PolitiFact | GossipCop | Twitter15 | Twitter16 |
|---|---|---|---|---|
| first 1 h | 3 | 9 | 155 | 165 |
| first 3 h | 3 | 14 | 213 | 212 |
| first 24 h | 11 | 30 | 281 | 280 |
| full cascade | 78.5 | 49 | 304 | 299 |

After 3 hours a typical PolitiFact cascade has 3 nodes, while a Twitter cascade already has about 70 % of its nodes.
So time windows have to be chosen per dataset, or we cut by `k`, which gives every dataset the same input size.

### Step 5 - Node features

Every node is described by six numbers. They use only the tree and the timestamps, so they can be computed for all four datasets.

![Time features of one node](../artifacts/milestone3/fig4_features.png)

| feature | definition | what it tells the model |
|---|---|---|
| `log_t` | log(1 + minutes since the origin) | how late in the cascade the node appeared |
| `log_dt_parent` | log(1 + minutes since the parent) | reaction time: how fast the post was passed on |
| `log_dt_prev` | log(1 + minutes since the previous node) | current speed of the cascade (bursts vs silence) |
| `depth` | hops from the root | whether the news spreads wide or deep |
| `log_rank` | log(1 + position in time order) | the order of nodes (a graph model does not see it otherwise) |
| `is_root` | 1 for the news / source tweet | the root is a different kind of node than a share |

Times are in logarithm because they range from seconds to years. For PolitiFact and GossipCop the user features from
the UPFD paper (profile, spaCy, BERT) can be added to these six; Twitter15/16 do not have them.

### Step 6 - Scaling

Features are standardised (mean 0, std 1) with statistics computed on the training cascades only. The time scales of
the datasets differ a lot - among the first 50 nodes, the median time since the origin is about a day in PolitiFact,
2.4 hours in GossipCop and under 3 minutes in Twitter15/16:

![Feature distributions before and after scaling](../artifacts/milestone3/fig5_scaling.png)

Top row: raw values, the datasets are far apart. Bottom row: after standardising each dataset with its own statistics
the distributions overlap. This matters when a model trained on one dataset is tested on another (step 8).

### Step 7 - Two model inputs from the same data

Our project compares a graph model with a time-series model. Both get the same nodes with the same features; the only
difference is whether the model sees the edges.

![Graph input and sequence input](../artifacts/milestone3/fig6_representations.png)

- **Graph** (`to_pyg`): a PyTorch Geometric graph per cascade - node feature matrix + edges parent -> child.
- **Sequence** (`to_padded`): the nodes in time order as a tensor [cascades, time steps, features]. Shorter cascades are
  padded with zeros and the real length is stored, so the model can ignore the padding.

### Step 8 - Splits and the inductive setting

**Inside one dataset** we use stratified 5-fold cross-validation with groups. The exploratory analysis found duplicates -
different news with an identical cascade in UPFD (8 cascades in PolitiFact, 73 in GossipCop) and source tweets with
the same text in Twitter15/16 (91 and 75 cascades) - and these are always kept in the same fold.

**Inductive setting (cross-dataset):** train on one dataset, test on another that the model has never seen. The
preprocessing makes this possible because:

- the six node features are defined in the same way for all datasets,
- the binary label means the same everywhere (1 = fake),
- each dataset is scaled with its own statistics (step 6; this uses no labels),
- cascades that occur in both datasets are removed from the test set (Twitter15 and Twitter16 share 169 cascades).

### Using it

```python
import early_data as ed                               # with src/ on sys.path

c = ed.load("gossipcop", h=3, k=50, content="bert")   # steps 4-5: window, 6 features + BERT user features
tr, te = next(ed.group_kfold(c, n_splits=5, seed=0))  # step 8: split with groups
scaler = ed.fit_scaler(c, tr)                         # step 6: statistics of the training cascades
graphs = ed.to_pyg(c, scaler)                         # step 7: graph input
x, lengths, y = ed.to_padded(c, scaler)               # step 7: sequence input
```

Figures in this document are produced by [`src/plot_milestone3.py`](../src/plot_milestone3.py).

## 4. Models

| model | input | why |
|---|---|---|
| GraphSAGE + graph pooling (UPFD architecture) with the time features | early propagation tree | the method of our main paper, extended with timestamps; it is inductive, so it works on cascades and datasets it has not seen |
| GRU over the nodes in time order | the same nodes as a time series | the alternative representation from our project goal; differs from the graph model only by not seeing the edges |
| Logistic regression on window statistics | size, depth and timing of the window | simple baseline, already strong in the exploratory analysis (AUC up to 0.89) |
| News-only MLP | text embedding of the news (UPFD) | shows how much can be done without any propagation data |

Planned evaluation: early windows of increasing size, cross-validation inside each dataset, and the inductive test between datasets.
