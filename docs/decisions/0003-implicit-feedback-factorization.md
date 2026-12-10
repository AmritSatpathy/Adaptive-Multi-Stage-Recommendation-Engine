# Implicit feedback factorization and negative sampling

## Weighted ALS

For standard training positive count `r_ui`, preference is `p_ui = 1[r_ui > 0]` and confidence is `c_ui = 1 + α r_ui`. Alternating least squares minimizes weighted square error plus L2 regularization. With item factors fixed, a user update solves

```text
(YᵀY + Σ_i (c_ui − 1)yᵢyᵢᵀ + λI) xᵤ = Σ_i c_ui p_ui yᵢ
```

The shared Gram matrix covers the unit-confidence background, and the correction visits only nonzero positive counts in each sparse row. The item update swaps user and item roles. Exposed zero outcomes and unknown cells both receive the unit-confidence convention in ALS. Only users and items with a mature positive enter its factor matrix. A user or item with no positives would have a zero vector at the weighted optimum for that axis.

## BPR and feedback provenance

BPR minimizes `−log σ(xᵤᵀ(yᵢ − yⱼ))` for a positive anchor `i` and sampled alternative `j`, with L2 regularization on factors touched by the pair. Minibatch SGD computes all gradients from the pre-update factors and adds each row's contributions, including repeats. Each epoch draws one uniformly sampled alternative per supported anchor. The mature standard training positives supply the anchors. Repeated resolved positive events can supply multiple anchors.

| Pool | Eligibility at positive event time `t` |
| --- | --- |
| Exposed | The same user has a resolved zero outcome for the item recorded strictly before `t − label_lag`. A mature prior positive removes that item. The earliest qualifying zero is recorded as provenance. |
| Unobserved | The item has a standard exposure strictly before `t` and the anchor user has no standard exposure to it strictly before `t`. Its outcome is unknown. A later exposure or positive outcome has no effect on this earlier sample. |

The anchor item is excluded in both pools. Equal-timestamp events stay outside prior history. Sampling uses distinct item IDs within each pool and skips anchors with no eligible alternative for that source. Conflicting outcomes are removed by the shared exposure resolution before sampling. Raw exposure identities still establish catalogue and user exposure history. The label lag applies to availability of resolved zeros and positives, with the same assumption about feedback delay as the baseline evaluator.

## Recommendation and comparison

Score candidates by the dot product of user and item factors. Use global popularity when a user lacks learned factors. Rank learned items first for a fitted user, then fill short lists with eligible items ranked by popularity. Ascending item ID breaks ties. BPR retains factors only for users and items that participated in training pairs.

The factorization experiment reuses the baseline queries, cutoffs, label handling and catalogue eligibility. The two BPR arms share hyperparameters and initialization seeds. Their eligible training anchors and the roles of candidate items can differ, so any result includes that change in training support. The JSON report includes fitted user and item counts and per-epoch pair counts. [Shared validation protocol](0002-matched-baseline-validation.md).
