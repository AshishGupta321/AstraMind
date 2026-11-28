# ML report: Operation Dead Drop

All numbers below are reproduced by `python intel.py`, which also writes `roc_curve.png`.

## 1. Intel reliability classifier

**Data:** `intel_history.csv`, 600 reports, 48% accurate.
**Features:** one-hot `claim` and `source`, plus `age_hrs`, `corroborations` and `signal`.
**Model:** standardised logistic regression. It was compared with 5-fold cross-validated AUC:

| Model | CV AUC |
|---|---|
| **Logistic regression** | **0.825** |
| Random forest (300 trees) | 0.807 |
| Gradient boosting | 0.762 |

**Metrics** (5-fold out-of-fold predictions, so every report is scored by a model that did not train on it):

| | Threshold 0.50 | **Threshold 0.57 (chosen)** |
|---|---|---|
| Confusion matrix [[TN FP] [FN TP]] | [[230 80] [73 217]] | **[[257 53] [87 203]]** |
| Accuracy | 0.745 | **0.767** |
| Precision (accurate) | 0.731 | **0.793** |
| Recall (accurate) | 0.748 | 0.700 |
| Cost 50·FP + 30·FN | 6190 | **5260** |

![ROC curve](roc_curve.png)

**ROC AUC = 0.825.** The red dot on the ROC curve marks the chosen threshold.

**What the model learned** (standardised coefficients):
- Corroborations: +0.71. More independent backing means more reliable.
- Report age: −0.63. Old reports are less reliable.
- Source: SATELLITE +0.50 and DRONE +0.27; INFORMANT −0.65 and SIGINT −0.15.
- Signal: +0.43.
- Claim: MINE claims are a little more reliable than CLEAR claims.

## 2. Cost-based threshold

The threshold uses the briefing's cost table:

| Error | Consequence | Cost |
|---|---|---|
| False positive: we trust a wrong report | A false CLEAR can lead the agent onto a mine | 50 |
| False negative: we ignore a correct report | We can miss the true FILE location | 30 |

For a calibrated model, the cost-optimal threshold is 50 / (50 + 30) = 0.625. I scanned thresholds from 0.05 to 0.95 on the out-of-fold predictions. The empirical minimum is at **0.57**, which lowers the cost by 15% compared with 0.5. It trades a few missed true reports for 27 fewer wrongly trusted ones, which is the right trade when a wrongly trusted report can cost a mine.

**Check on the practice maps.** These scores use each map's `intel_truth`, which the agent never reads:

| Map | AUC on its 14 live reports | Accuracy at 0.57 |
|---|---|---|
| A | 1.000 | 0.857 |
| B | 0.917 | 0.714 |

## 3. Regression: listening posts to the file's location

I fitted a linear regression on `ping_calibration.csv` (200 readings):

**strength_dbm = −28.99 − 6.58 · distance − 10.71 · foliage**, R² = 0.974

The residual spread is 0.47 cells of distance.

The equation is inverted at each listening post, `distance = (strength − b0 − bf·foliage) / bd`. The file's cell is then found by trilateration, using a Gaussian likelihood over all 64 cells.

| Map | Estimated vs true distance at the 5 posts | Top cell (probability) | True file |
|---|---|---|---|
| A | 3.53/3.61, 7.15/7.28, 7.51/7.62, 5.43/5.00, 1.88/2.24 | **(1,8)** (0.94) | (1,8) |
| B | 3.67/4.00, 5.33/5.39, 3.50/3.61, 2.05/2.24, 8.20/8.06 | **(8,1)** (0.85) | (8,1) |

## 4. Clustering: SIGINT pings

I ran k-means on the 42 ping positions, with k chosen by silhouette score from 2 to 4. Both maps chose k = 2: one dense hotspot and one decoy.

| Map | Clusters (row, col, size) | True file |
|---|---|---|
| A | **(1.5, 7.9, 32)**, (4.9, 3.7, 10) | (1,8) |
| B | (2.6, 5.0, 11), **(7.8, 1.2, 31)** | (8,1) |

## 5. How the ML is used (merged with the knowledge base)

`intel.load()` builds a **belief map**: P(file) and P(mine) for every cell.
- P(file) combines the trilateration result, a mixture of Gaussians over the ping clusters, and a boost for FILE reports above the threshold.
- P(mine) starts from about 4 mines spread over the 61 free cells. Each trusted MINE report raises its cell's value and each trusted CLEAR report lowers it. P(mine) is multiplied by (1 − P(file)), because no cell holds both.

Following "sensors beat intel", beliefs are **never told to the knowledge base as facts**. They are used only for two things:
1. **Choosing targets** among cells the knowledge base has proven safe. Targets are ordered by expected distance to the file.
2. **Ranking calculated risks** when no move can be proven safe.

After every percept, any report that contradicts a proven fact is dropped, and the trace records it (`DROP intel R04 CLEAR(5, 2)`).

**Effect on the mission:**

| | Map A | Map B | 200 random maps (generated intel files) |
|---|---|---|---|
| Logic only | 37 actions | 51 actions | 196 extracted, 4 destroyed, 27.3 actions on average |
| Logic + ML | **15 actions** | **31 actions** | **197 extracted, 3 destroyed, 23.4 actions on average** |

Neither practice map needed a risky move. On Map A, 15 actions is the shortest possible mission.

## 6. Bonus: MLP comparison

I trained an MLP with the same features, the same standardisation and the same 5 folds. All MLPs use L2 penalty α = 0.01. "Best cost" is 50·FP + 30·FN at each model's own best threshold. A and B are AUCs on the practice maps' 14 live reports.

| Model | CV AUC | Accuracy at 0.5 | Best cost | Map A AUC | Map B AUC |
|---|---|---|---|---|---|
| **Logistic regression** | **0.825** | 0.745 | **5260** | 1.000 | **0.917** |
| MLP, 1 hidden layer of 8 | 0.817 | 0.730 | 5670 | 0.933 | 0.854 |
| MLP, 1 hidden layer of 16 | 0.819 | 0.747 | 5800 | 1.000 | 0.875 |
| MLP, hidden layers of 32 and 16 | 0.741 | 0.670 | 7230 | 0.844 | 0.646 |

On the ROC chart above, the best MLP (orange) tracks logistic regression (blue) almost exactly, and the larger network overfits.

With only 600 rows and 10 features, the signal is close to additive: more corroborations, newer reports and a reliable source each raise trust independently. An MLP has no interactions left to find, and it costs more at the chosen threshold. Logistic regression was kept: it has the best AUC and the lowest cost, and its coefficients explain the trust decision.

## 7. Bonus: belief map

![Belief map](belief_map.png)

This is the agent's pre-mission belief map for each practice map: P(file) in blue, P(mine) in orange. Boxes mark the true file and mines, shown for evaluation only. The agent also writes the same map as text at the top of `trace.log`.
- **File:** the map puts 100% on (1,8) for Map A and 99% on (8,1) for Map B, which is why the agent walks almost straight to the file.
- **Mines:** it rates 3 of Map A's 4 mines and 2 of Map B's 5 above 80%. Mines that no trusted report mentions stay at the ~6.6% prior. On Map A, (7,3) has a low value because both reports about it (CLEAR) are wrong, and neither was trusted.

This is why the map is only a prior: the agent still moves only on cells the KB proves safe.
