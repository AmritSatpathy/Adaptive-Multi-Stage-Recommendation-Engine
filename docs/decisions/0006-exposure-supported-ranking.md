# Exposure-supported LightGBM ranking

## Chronological candidate generation

Fit the candidate tower on a separate early prepared bundle. Select its checkpoint using only that bundle's standard validation interval. Start ranker training after the retriever selection interval ends plus the retriever's feedback lag. End ranker training labels before the main validation boundary minus the ranker's feedback lag. The runner validates that these boundaries leave a separate training interval and that the prepared bundles match by raw release checksums, target, and user sample.

The early checkpoint, raw ID maps, learned item vectors and saved FAISS Flat index must match. Every indexed item has an exposure before the early retriever fit cutoff. Use the frozen tower and exact index to retrieve a shared top-N for warm users at each anchor. Cold users use popularity from the early training snapshot over the same indexed catalogue. The generator provides raw scores and original candidate positions. [FAISS artifact contract](0005-faiss-retrieval.md).

## Exposure support and windows

Use one offline window per user, surface (`tab`) and UTC+08:00 day. Anchor it at local midnight or the partition start for a partial first day. Resolve duplicate exposure keys and discard contradictory outcomes at a shared key using the baseline policy. Retain the first resolved event for each item in a window, including its binary outcome. Intersect those rows with the frozen retriever's top-N. An item without a supported exposure supplies no supervised label. An item exposed with a zero outcome supplies an observed negative for the selected target.

The groups represent bounded offline windows. The release lacks verified slate membership. A window may contain candidates displayed at separate times, and the logging policy determines which outcomes are available. Report resolved and indexed support, retained positive support, singleton and homogeneous windows and the number of mixed groups. [Baseline exposure policy](0002-matched-baseline-validation.md).

## Point-in-time features and objectives

- Preserve the original retrieval score and rank before the exposure join. Warm scores are embedding similarities. A fallback flag identifies scores derived from log popularity.
- Compute user exposure count, exposure recency and mature positive count, plus item and user–item exposure counts, from standard-training events strictly earlier than the window anchor. Read mature feedback strictly before the anchor minus the ranker lag. Estimate the item positive rate as `(positive_count + 1) / (resolved_count + 2)`.
- Use the existing guarded upload-date feature and a missingness flag. Give LightGBM `tab` as a categorical context feature. Raw user and item IDs serve as join keys. Undated categories, engagement durations and validation feedback stay outside the features.
- Fit binary cross-entropy and LambdaMART on the same mixed groups. A group needs at least one positive and one observed zero outcome. The pointwise model gives a probability for the first resolved outcome. LambdaMART weights within-group pair updates by their effect on NDCG. Fit both for a fixed budget and reload their native LightGBM model files before scoring.

## Evaluation

Report Recall@K and NDCG@K on the same mixed retrieved windows for retrieval order, pointwise and LambdaMART. Use retrieval position to break model score ties, followed by raw item ID. Compute pointwise AUC and log loss over all supported retrieved validation rows, including singleton and homogeneous windows. Report standard and randomized validation separately. Selection into mixed training groups can affect probability calibration on the broader evaluation set.

The reported ranking metrics measure ordering conditional on exposure support and retrieval inclusion. Earlier full-catalogue retrieval metrics use a different denominator. Keep final test partitions reserved. [LightGBM ranker API](https://lightgbm.readthedocs.io/en/stable/pythonapi/lightgbm.LGBMRanker.html).
