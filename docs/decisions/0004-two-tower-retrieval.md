# Two-tower retrieval and training data

## Encoders and features

The user tower uses a raw-user-ID embedding, a masked mean of the latest mature positive item embeddings, and four numeric inputs. These are log exposure count, log hours since last exposure, an exposure-history flag, and log mature-positive count. ID zero is padding or unknown. The pooling ablation removes the history embedding input to the projection while preserving numeric behavior features.

The independent item tower uses an item ID embedding and a fixed upload-date value with a presence flag. The upload date enters only if it precedes the item's first logged exposure day in UTC+08:00. This conservative rule yields one stable item vector per checkpoint. Items with unknown, same-day or future dates have zeroed metadata for this fit. User snapshots, item statistics and untimestamped categories remain outside the model. [Point-in-time data contract](0001-point-in-time-kuairand.md).

User history for a request at `t` includes exposure identities strictly before `t` and positive feedback recorded strictly before `t − label_lag`. Timestamp ties are excluded. Training histories use the same rule at the positive event's timestamp. Validation user state reads only the frozen standard training snapshot. Earlier standard validation exposure identities can admit an item to the evaluation catalogue, as in M2 and M3.

## Objective and negative candidates

Each tower produces a fixed-width vector. Cosine normalizes each vector before scoring and dot product uses its original scale. Both objectives divide logits by the configured temperature. The masked softmax objective subtracts the target logit from the log-sum-exp over valid logits. The BPR objective averages `softplus(negative − positive)` over valid negatives. Both average over anchors with at least one valid alternative.

| Sampler | Training support |
| --- | --- |
| In-batch | Other positive items from the shuffled minibatch. Mask candidates with no standard exposure before the target time, items matching the row's positive, and user items with mature prior positives. Retain the row's target even when first seen at that event. |
| Uniform | One item sampled uniformly from the catalogue observed strictly earlier, excluding the anchor and any prior exposure to that user. |
| Popularity | Same unobserved eligibility as uniform. Proposal weights are the counts of distinct standard exposure events strictly before the anchor. |

A sampled unobserved item has unknown feedback. The in-batch pool can cover a prior exposed item if the user has no mature positive for it. The candidate distributions, number of alternatives and supported anchors differ across these arms. The experiment compares the complete training strategies. Negative-count-matched and sampling-corrected comparisons remain open.

## Selection and artifacts

Train on mature standard positives and select the earliest maximum standard validation NDCG@K. Stop after the configured number of epochs without improvement. Score randomized validation only after selection. Final test partitions stay reserved. Known users receive a latent ranking followed by popularity for leftover cold candidates. Users without trained factors receive the shared popularity fallback.

The checkpoint stores the model, optimizer state, model config, raw ID maps, trained-user and item masks, and hashes of the inputs. The loader uses PyTorch's weights-only mode. Evaluation and export run after checkpoint reload. The item export carries the sorted raw IDs of items that participated in supported training logits, their float32 embeddings, and the similarity setting. User replay depends on the hashed prepared data bundle. Training resume is outside the current CLI.
