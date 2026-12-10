# Frozen offline evaluation

Use the same early tower, HNSW catalogue, pointwise model, embedding MMR and fixed-profile timing estimates as M8. The study verifies the prepared inputs and model and index hashes against the M6 and M8 reports. It takes three seeded, disjoint samples of user–surface–day windows per exposure regime by default. A user can appear in several windows, including windows assigned to different trials. Each sampled window has at least one observed positive in the early catalogue. Report how many windows and observed positives were excluded by that catalogue before sampling.

## Validation and test

Validation starts after M8's calibration slice. Replay fast, balanced, quality and adaptive on identical windows at budgets of 8, 16 and 32 ms by default. Use one worker, zero injected queue time and a seeded arm order within each request. At each budget, select the fixed profile with the highest standard-exposure NDCG@10 among profiles with measured p95 at or below the budget. Break ties by lower p95 and then by name. Apply the same comparator to the randomized regime. When no fixed arm qualifies, record an empty selection at that budget and retain adaptive.

Write the selection and run settings to `plan.json`, bound to the validation report and artifact hashes. The final replay accepts that plan, verifies current inputs before opening the prepared test files, and uses the same frozen settings and comparators. Development work uses validation or synthetic test fixtures. The official test results are separate and the CLI rejects a second completed final run in the same study directory. Budgets and defaults measure serial inference and are candidates for later service calibration.

## Protocols and stage ablations

| Protocol | Candidate and relevance definition |
| --- | --- |
| Catalogue | Every policy can retrieve from the same frozen early catalogue. All resolved positives in that catalogue count toward the denominator even when retrieval misses them. This is the only protocol used for the budget frontier. |
| Logged mixed | Use only resolved, indexed exposures in sampled windows that contain both an observed positive and an observed zero. The diagnostic compares ordering on those observed rows. |
| Sampled unobserved | Keep all indexed observed positives and add a seeded draw of up to 100 never-exposed items within that window. Exclude all logged items in that window from the alternative pool, including observed negatives. The alternatives have unknown outcomes. |

Within each diagnostic protocol, compare retrieval alone, pointwise ranking, and pointwise ranking with MMR using the same candidates and the same eligible positives. The catalogue diagnostic uses the fixed quality widths and HNSW. The two candidate-restricted diagnostics retrieve every permitted item via exact Flat search before reusing M6's ranker and M7's re-ranker. Retrieval positions are local to each candidate pool. For an unknown or untrained user, every arm returns the same eligible popularity list. The diagnostic runs have no latency comparison.

## Metrics, paired uncertainty and artifacts

- Average Recall, NDCG, Precision, MRR and Hit Rate across windows at k=10. Denominators use the full known eligible positive set for Recall and ideal DCG, and ten slots for Precision even for short lists.
- Coverage is distinct returned IDs divided by the candidate union in that protocol and cohort. Intra-list diversity is the mean pairwise normalized cosine distance from M7 on lists with a pair. Novelty is mean exposure self-information using smoothed counts from the standard training split.
- Report cold/untrained users and warm users with one to four or at least five prior exposures in the early tower snapshot. Separately report windows with all observed positives indexed or with some positives outside the index, plus the number of windows excluded because all their positives were outside it.
- Bootstrap paired Recall and NDCG differences by user, preserving all that user's windows and the query-weighted mean. For a p95 difference, sample whole paired workload trials by seed, then recompute the two p95 values. Report percentile 95% intervals using bootstrap seed 9309 and 1,000 draws by default. A cohort with fewer than two resampling units has no interval. The timing interval has only three trial units in the reference study.
- Keep p50, p95, p99 and actual deadline-miss rate. The frontier contains nondominated p95 and NDCG points across arm–budget settings. Report quality and coverage by seed and cohort, separately for standard and randomized exposures and for each protocol. Archive query inputs, candidates and relevance where available, returned IDs, scores and timing traces. Each phase writes its report, JSONL trace and SVG frontier.

The study measures descriptive recovery and ordering of known positives. Neither user-day windows nor randomized substitutions identify the outcomes of whole recommendation slates. No propensity estimate is used. Serial timing excludes HTTP and queue contention. [M8 controller](0008-staged-budget-controller.md) · [M6 exposure protocol](0006-exposure-supported-ranking.md).
