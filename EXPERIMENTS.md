# Experiments

E0 verified data preparation and E1 measured the first retrieval baselines. Matrix factorization and two-tower retrieval extended the same validation comparison. E4 measured FAISS search, E5 measured exposure-supported ranking, and E6 measured bounded MMR and novelty. E7 measures fixed and adaptive profiles on paired serial validation requests. E8 adds the multi-seed offline study and frozen test replay. E9 measures HTTP serving and real loopback load. [Dataset audit](docs/learning/kuairand-pure-audit.md) · [E1 results](docs/learning/kuairand-baseline-results.md) · [Factorization results](docs/learning/kuairand-factorization-results.md) · [Two-tower results](docs/learning/kuairand-two-tower-results.md) · [FAISS results](docs/learning/kuairand-faiss-results.md) · [Ranking results](docs/learning/kuairand-ranking-results.md) · [Re-ranking results](docs/learning/kuairand-reranking-results.md).

## Evaluation protocols

| Protocol | Candidate and outcome definition | Interpretation |
| --- | --- | --- |
| Full eligible catalogue | Score all available candidates under a shared as-of eligibility rule. Use observed held-out positives in the query's label window as relevance. | Measures recovery of known positives under the logs. Incomplete labels and the logging policy affect interpretation. |
| Sampled candidates | Freeze eligible samples, known positives and sampler seed per query. Track sampled unobserved items separately from exposed outcomes. | Report ranking relative to the declared sampling distribution and count. |
| Logged standard exposures | Assess binary outcome prediction on observed standard exposures. Evaluate ranking within a group only after validating its offline query definition. | Conditional on the production logging policy and recorded surfaces. |
| Logged random exposures | Keep randomized video substitutions separate. Evaluate binary predictions on supported rows, stratified by surface where sample sizes permit. | Conditional on intervention contexts and pool support. Replay or IPS requires a separately established estimand and validated propensities. |

E1 uses full-catalogue ranking and reports relevance from standard and randomized exposures separately. E5 evaluates binary prediction on observed exposures, and E8 reports catalogue, logged mixed and sampled diagnostics separately. [E1 validation protocol](docs/decisions/0002-matched-baseline-validation.md).

Use the same split, query construction, target, eligible item IDs, and ties policy across model arms. At each query freeze features and state their availability assumptions. Report query counts, support and exclusions, including ineligible observed positives, empty denominators, and rows excluded due to ambiguous exposure identity. Use `is_click` under its mixed UI definition. Treat unobserved items as unknown outcomes.

Use macro query-level Recall, Precision, NDCG, MRR and Hit Rate at fixed cutoffs where ground truth is defined. Document whether requests with zero positives enter each summary. Report AUC and log loss only on observed outcome tasks with prediction scores, calibration and sample weighting specified. Report catalogue coverage over the eligible catalogue union, intra-list diversity with one archived similarity definition, and novelty using training-only smoothed item frequencies. Include count and metric tables for history/activity buckets and cold user/item groups defined relative to the training vocabulary.

## Controlled comparisons

| ID | Vary | Hold fixed and measure |
| --- | --- | --- |
| E1 | Random, popularity, time decay, item–item CF | Completed at shared eligibility and cutoffs. Reports Recall@10, NDCG@10, and cohort and support counts. |
| E2 | ALS, BPR and two towers | Factorization and two-tower comparisons use the E1 split, eligible items, queries and ranking metrics. |
| E3 | Negative provenance and sampling strategy, history pooling, embedding dimensions | M3 compares two BPR negative sources. M4 compares tower pooling and samplers on development validation. Embedding dimension sweeps remain planned. |
| E4 | Exact versus HNSW, effort and retrieval width | Completed on shared M4 query and item vectors with full and restricted catalogues. Measured exact-neighbor recall, candidate fill, p50/p95/p99 batch latency, index build, memory and throughput. |
| E5 | Retrieval order, pointwise click predictor and LambdaMART | Completed using the same earlier retriever and supported windows in each comparison. Reports inclusion, ranking metrics, and pointwise AUC and log loss. Development width sensitivity records how support changes. |
| E6 | Unchanged ranking, MMR, exposure-based novelty and their combination | Completed on identical M6 windows, scores, list lengths and cutoffs. Reports relevance, coverage, embedding diversity, rarity in prior exposures, and changes in returned ordering. |
| E7 | Fixed fast/balanced/quality and adaptive policies | M8 measures serial CPU timing, catalogue recovery and SLO outcomes after a disjoint fixed-profile calibration. It pairs requests and budget inputs across modes. Multi-seed offline evaluation and actual HTTP load follow in M9 and M10. |
| E8 | Paired policy study, stage ablations and cohort sensitivity | Separate catalogue recovery, logged mixed windows and seeded sampled candidates. Report per-seed and cohort coverage, paired uncertainty, frontiers and the frozen final comparison. [Results](docs/learning/kuairand-offline-study-results.md). |
| E9 | Fast and adaptive HTTP serving, budgets, concurrency and arrivals | Replay identical validation request keys over TCP. Measure latency, throughput, deadline misses, stage cost, server CPU and RSS. [Results](docs/learning/kuairand-http-results.md). |

Use seeds 42, 123 and 2024 for stochastic comparisons initially. Preserve paired requests across arms and report seed-level estimates. For uncertainty in model differences, resample users with all their paired requests and compute 95% bootstrap intervals. For latency, repeat whole workload trials and use trial or time-block resampling where observations are dependent. Save the seed, bootstrap setup, hardware, OS, dependency versions, dataset and artifact checksums, configuration, and effective process/thread settings.

Select hyperparameters and thresholds using validation. Before opening final model evaluation, freeze selected artifacts and test protocols. Use NDCG@10 and end-to-end p95 for the primary quality–latency Pareto frontier, with budget-attainment rate and p99 alongside it. Compare the adaptive policy against the strongest fixed profile at each feasible budget and report paired differences and uncertainty. M8 records real in-process timing and label recovery for serial replay, including fixture queue time in total latency. M9 compares measured p95 and quality on separate matched serial trials with zero injected queue time. M10 measures throughput and service timing over HTTP with closed, paced and burst patterns and verifies overload behavior. [Policy results](docs/learning/kuairand-policy-results.md) · [HTTP results](docs/learning/kuairand-http-results.md).

The [portfolio report](docs/portfolio/REPORT.md) joins the ANN, ranking, offline-policy and HTTP findings while preserving their separate outcome and timing definitions. The builder can audit the [pinned aggregate inputs](docs/portfolio/sources.json) against the original reports.
