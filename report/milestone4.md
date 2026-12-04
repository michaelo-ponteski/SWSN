# Milestone 4 - first experimental results

Project: early fake news detection from propagation cascades. We classify a news item (or a claim) as fake or real from
only the beginning of its spread on Twitter - the first *k* shares or the first *h* hours - and compare two ways of
representing that beginning: a **graph** (the early propagation tree, GraphSAGE) and a **time series** (the shares in
time order, GRU). Both get the same six time features per node (Milestone 3). The baseline paper is UPFD
(Dou et al., SIGIR 2021), which classifies the *full* cascade with a GraphSAGE over BERT encodings of each user's past tweets.

All numbers below are produced by `src/run_m4.py` and `src/plot_m4.py` (README, section Experiments); every table is
in [`artifacts/milestone4/tables.md`](../artifacts/milestone4/tables.md).

## 1. Experimental setup

| | |
|---|---|
| datasets | PolitiFact (314 cascades), GossipCop (5,464) - UPFD, real / fake; Twitter15 (1,116), Twitter16 (617) - binary: false vs true + non-rumour, *unverified* dropped |
| early windows | first k = 5, 10, 20, 50 nodes (root included) and the full cascade; first h hours on a per-dataset grid, because UPFD cascades grow ~100x slower than Twitter ones (Milestone 2): 1 / 6 / 24 / 72 h (UPFD), 10 / 30 / 60 / 360 min (Twitter) |
| node features | `time`: log time since the first share, log reaction time to the parent, log gap to the previous share, depth, log rank, root flag (all datasets); `BERT`: UPFD user history (768-d, UPFD datasets only) |
| models | **GraphSAGE + time** (ours) - the UPFD architecture (1 SAGE layer, max pooling, root concat) on the time features<br>**GRU + time** (ours) - the same nodes as a sequence, no edges<br>**LogReg on window stats** - size, depth, share of root children, time of the last and of the 5th share, mean reaction time<br>**UPFD** - the baseline model on the same window, BERT user history, no time<br>**news text only** - the news BERT embedding, no propagation |
| protocol | 5-fold stratified cross-validation; duplicate cascades / repeated source texts always in the same fold; time features standardised with training-fold statistics; UPFD hyper-parameters (30 epochs, lr 0.01 PolitiFact; 80 epochs, lr 0.001 GossipCop; Twitter 50 epochs, lr 0.005), no tuning yet |
| inductive (cross-dataset) | train on all cascades of one dataset, test on another (time features only, each dataset standardised with its own statistics, Twitter15/16 overlap removed from the test set), first 20 / 50 nodes, 3 seeds |
| metrics | ROC AUC (main; Twitter is 2:1 real:fake), accuracy, macro-F1; mean ± sd over folds |

## 2. Results

### 2.1 How early? (AUC vs window size)

![AUC vs first k nodes](../artifacts/milestone4/fig1_auc_vs_k.png)
![AUC vs first h hours](../artifacts/milestone4/fig2_auc_vs_h.png)

*On GossipCop the UPFD line lies under the GraphSAGE + time + BERT line.*

- **Twitter needs only minutes.** Twitter16 reaches AUC 0.835 after 10 minutes, the same as on the full cascade
  (0.828); Twitter15 stays at ~0.70 for every window. Fast-spreading cascades have shown everything they will show very early.
- **GossipCop improves steadily with more data** (GraphSAGE + time: 0.86 after 5 nodes, 0.91 after 20, 0.95 on the full
  cascade; 0.90 after 1 hour, when a window has 14 nodes on average). Already after 5 nodes, time features alone beat the
  news text alone (0.84).
- **PolitiFact is slow:** after 1 hour a cascade has a median of 3 nodes and time features are at chance (0.55); they reach
  0.80 after 3 days. Counting shares (first k) is the fairer early cut than clock time for slow datasets.

### 2.2 Graph vs sequence

With the same nodes and the same time features, **the graph model is better than the sequence model in 32 of 36
dataset x window settings** (mean +0.017 AUC; +0.037 on PolitiFact, e.g. 0.73 vs 0.64 after 5 shares) and better than the
window-statistics baseline in 27 of 36 (+0.056 on PolitiFact, +0.021 on GossipCop). On Twitter the three are within
0.01 of each other: there, a few window statistics (size and speed) already carry the signal, and the tree adds little.
With BERT features the gap appears again on long windows: the GRU degrades on full PolitiFact cascades (0.85) while the
graph model stays at 0.93 (graph better in 15 of 18 settings).

### 2.3 Timestamps vs user history (UPFD datasets)

![Feature ablation](../artifacts/milestone4/fig3_features.png)

On the two UPFD datasets the users' history (BERT encodings of their past tweets) is by far the strongest signal,
and it is available from the very first shares: the UPFD model already has AUC 0.94 (PolitiFact) and 0.98 (GossipCop)
after 5 nodes, and 0.92 / 0.996 on the full cascade. Adding our time features to it changes the AUC by
-0.014 to +0.007 (mean 0.000) - timestamps carry no information beyond user history *on UPFD*. Note that the news text
alone already gives 0.92 on PolitiFact, so PolitiFact mostly measures content, not propagation.

### 2.4 Inductive setting: train on one dataset, test on another

![Cross-dataset transfer, first 20 nodes](../artifacts/milestone4/fig4_transfer_k20.png)

Time features have the same meaning in every dataset, so a model trained on one dataset can be applied to another
without any of its labels. Results (GraphSAGE + time, first 20 shares; the k = 50 figure looks the same):

- **GossipCop and Twitter15/16 transfer to each other**: trained on Twitter15, the model reaches AUC 0.89 on GossipCop -
  almost the 0.91 of a model trained on GossipCop itself; GossipCop -> Twitter16 gives 0.79 (in-dataset 0.83).
  Political rumours and celebrity news share an early-spread signature.
- **PolitiFact transfers inverted** (AUC 0.25-0.40 to and from GossipCop / Twitter16): the pattern that marks *fake* news
  elsewhere marks *real* news in PolitiFact. This matches the exploratory analysis (Milestone 2), where fake PolitiFact
  cascades were larger and faster while fake GossipCop / Twitter cascades started slower.
- All three models behave the same way, so this is a property of the data, not of the model.

## 3. Insights and contributions

1. **Early detection works.** With only the first 5 shares we reach AUC 0.98 (GossipCop) and 0.94 (PolitiFact) with
   user history, and 0.81-0.86 (Twitter16, GossipCop) from timing alone; on Twitter 10 minutes are as good as the whole cascade.
2. **Structure helps, but modestly.** The graph representation beats the time-series representation of the same
   nodes in 32 of 36 settings, most on the slow PolitiFact cascades; on fast Twitter cascades simple window statistics are as good.
3. **User history dominates timing where it exists** (UPFD), and timestamps add nothing on top of it there.
4. **The time signal is dataset-dependent in direction.** It transfers well between GossipCop and Twitter (AUC up to 0.89
   without target labels) but is reversed on PolitiFact - a warning against the common assumption that "fake spreads faster".

## 4. Pros of the approach w.r.t. the baseline paper (UPFD)

| | UPFD (Dou et al. 2021) | our approach |
|---|---|---|
| when it can decide | evaluated on the full cascade | after the first k shares / h hours; e.g. 0.98 AUC after 5 shares on GossipCop with the UPFD features |
| what it needs | 200 past tweets per user, BERT-encoded | only share times and who shared from whom (time variant); history optional |
| datasets it runs on | UPFD only (Twitter15/16 have no user history) | all four; 0.70 / 0.84 AUC on Twitter15 / 16 |
| new datasets | trained and evaluated within one dataset | tested across datasets: trained on Twitter15, 0.89 AUC on GossipCop with no GossipCop labels |
| representation | graph only | graph vs time series compared on identical inputs - the graph wins in 32 / 36 settings |

Where user history *is* available, our early models match UPFD (difference within +-0.014 AUC) while using only the first
shares - i.e. UPFD's accuracy is reached much earlier than the full cascade it was evaluated on. We do not beat UPFD on its
own data; the contribution is earliness, independence from user history, and transfer.

## 5. Limitations and next steps (Milestone 5)

- **No hyper-parameter tuning yet** (UPFD settings reused; Twitter settings chosen once). Milestone 5: inner-fold tuning,
  early stopping, a 2-layer GraphSAGE and a GRU with attention.
- The GRU reads at most the first 500 nodes of a window; this only shortens Twitter cascades in the widest windows (23 %).
- Leakage: users who appear in many cascades (Milestone 2) - next step is a split by users and a check of how much of the
  user-history signal is memorised identity.
- Explain the inverted PolitiFact transfer (domain adaptation / per-dataset calibration) and test 4-class Twitter labels.
- Draft technical report (introduction, related work, data, method, setup, results).
