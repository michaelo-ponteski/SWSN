# Milestone 3 - tools, models, preprocessing

Text for the assessment form, with the justification behind each choice. Repository: https://github.com/michaelo-ponteski/SWSN

## Selected tools

| tool | used for | why it fits |
|---|---|---|
| Python 3.11 | everything | common language of all libraries below |
| uv (`pyproject.toml` + `uv.lock`) | environment | one command (`uv sync`) reproduces exact package versions on every machine |
| Bash script `download_data.sh` | data acquisition | pinned URLs, SHA-256 checksums, resumable; raw data kept read-only |
| pandas + PyArrow (Parquet) | cascade tables | 1.3 M nodes in typed, columnar files; column and row filters are pushed to the reader, so one cascade or one early window is loaded without reading the rest |
| NumPy / SciPy | feature matrices | UPFD user features are shipped as SciPy sparse matrices |
| PyTorch Geometric | graph models | provides the UPFD datasets of the main paper, GraphSAGE / GCN / GAT layers, batching of variable-size graphs and graph pooling |
| PyTorch | sequence models, training | GRU with packed variable-length sequences; the same training loop serves the graph and the sequence model, so the comparison is fair |
| scikit-learn | baselines, evaluation | logistic-regression baselines, ROC AUC / F1, `StratifiedGroupKFold` for splits that respect the leakage groups found in the exploratory analysis |
| matplotlib | figures | notebooks and report figures in one style |
| Jupyter | notebooks | exploratory analysis, tool introductions, preprocessing walk-through |
| Git + GitHub (pull requests) | code, review | shared repository, changes merged through pull requests |
| LaTeX | reports | milestone and final reports |

## Introductory notebooks

- pandas + Parquet, scikit-learn, matplotlib: https://github.com/michaelo-ponteski/SWSN/blob/main/notebooks/intro_data_tools.ipynb
- PyTorch Geometric and PyTorch (graph model and sequence model on the same cascades): https://github.com/michaelo-ponteski/SWSN/blob/main/notebooks/intro_pyg.ipynb

## Data preprocessing

- Walk-through notebook: https://github.com/michaelo-ponteski/SWSN/blob/main/notebooks/preprocessing.ipynb
- Raw files -> time-ordered propagation trees: `download_data.sh`, `src/build_data.py` (decisions listed in the README, section *Data*)
- Trees -> model inputs (early window, node features, scaling, graph / sequence form, splits): `src/early_data.py`

What the preprocessing does:

1. All four datasets are converted to one format: a rooted tree per cascade, nodes in time order, every parent before its children. Any prefix of a cascade is a valid tree, so an early window is a simple cut.
2. Cleaning of Twitter15/16: self-loops and edges into the root are dropped, nodes with several candidate parents get the most recent earlier one, posts dated before the source tweet are clamped to t = 0 (raw values kept).
3. Early windows by time (first *h* hours) or by size (first *k* nodes).
4. Six temporal-structural node features defined identically for all datasets (time since origin, since the parent, since the previous node, depth, position, root flag); UPFD user features can be appended.
5. Standardisation with training statistics; per dataset when a model is moved between datasets.
6. The same feature matrix is exported as a graph (PyG) and as a time-ordered sequence (padded tensor).
7. Stratified group k-fold splits that keep duplicate cascades / repeated source texts together; for cross-dataset tests, target cascades that also occur in the source are removed.

## Models and their justification

| model | input | why |
|---|---|---|
| GraphSAGE + graph pooling (UPFD architecture) with time features in the node vectors | early propagation tree | method of the main paper, extended with timestamps; inductive, so it can be applied to unseen cascades and datasets |
| GRU over time-ordered nodes | the same nodes as a multivariate time series | the alternative representation named in the project goal (propagation-path classification, Liu & Wu 2018); differs from the graph model only by ignoring the parent links |
| Logistic regression on window statistics | cascade size, depth, timing in the window | strong simple baseline from the exploratory analysis (AUC up to 0.89); shows what the neural models add |
| News-only MLP (UPFD) | text embedding of the news | content-only reference that does not depend on the window |

Evaluation: early windows of increasing size, grouped cross-validation inside each dataset, and a cross-dataset (inductive) test - train on one dataset, test on another. A first check with a simple model (preprocessing notebook, section 6) shows that transfer works between GossipCop and Twitter15/16 once each dataset is standardised with its own statistics, and that PolitiFact behaves in the opposite direction to the other three.
