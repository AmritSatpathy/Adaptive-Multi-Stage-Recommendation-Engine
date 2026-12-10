# Milestones and acceptance criteria

Each milestone should leave a runnable entry point or a versioned document with evidence. Model and policy experiments use validation for selection. Keep test results out of that selection loop. [Experiment protocols](EXPERIMENTS.md).

| Milestone | Scope | Acceptance evidence |
| --- | --- | --- |
| M0 | Repository audit, research, architecture | Record existing code and environment, cite checked primary sources, identify leakage and exposure risks, and publish data flow, experiments, and acceptance criteria. |
| M1 | Ingestion, EDA, preprocessing | Validate the official release and execute both configs on CPU. Verify exposure provenance, global split bounds, train vocabularies, strict history, target switching, null handling, cold-start behavior, and reproducible artifacts. Publish observed schema and split counts. |
| M2 | Random, popularity, decayed popularity and item–item CF | Fit each model through one interface and score identical eligible candidates. Test ties, cold users, recency and similarity. Publish matched validation Recall and NDCG with candidate and cohort counts. |
| M3 | ALS and BPR | Verify ALS and BPR on a toy objective and a reproducible CPU run. Test sampled item eligibility, time bounds and negative provenance. Compare with M2 at matched cutoffs and candidate sets. |
| M4 | PyTorch two towers | Test dimensions, dot/cosine scores, masking and supported losses. Produce a reloadable checkpoint, seed-controlled CPU smoke run and consistent batched item vectors. Compare history pooling and negative samplers on validation, recording available CUDA measurements. |
| M5 | Exact FAISS and HNSW | Match brute-force scores and top-k for the exact index, allowing documented tied order. Test index round trip, duplicate prevention, batched filtering and empty outputs. Publish build time, memory, recall, latency and throughput versus exact across candidate counts and search effort. |
| M6 | Pointwise and LambdaMART ranking | Audit chronological, exposure-supported feature/label joins, group validity and candidate inclusion. Train both variants and report held-out validation metrics against retrieval-only using the same candidate generator. |
| M7 | Diversity re-ranking | Test MMR limits, duplicate removal and short lists. Sweep relevance weights and report NDCG, diversity, coverage and novelty against unchanged ranked lists at the same cutoff. |
| M8 | Rule-based adaptive controller | Exercise fast, balanced, quality and adaptive choices under deterministic time/load fixtures. Test budget boundaries, staged decisions and fallback. Record controller timing and actual profile-level quality/latency before tuning adaptive rules. |
| M9 | Offline evaluation and ablations | Verify metric formulas on hand-built lists. Publish matched multi-seed comparisons, paired uncertainty, cohort coverage and quality–latency frontiers. Report logged exposure separately from sampled and catalogue protocols and make one frozen final test run per selected setting. |
| M10 | FastAPI and load tests | Verify health, validation, artifact loading, cold start, fixed/adaptive results and latency traces via API tests. Run an actual HTTP load sweep with multiple concurrency levels, arrival patterns and budgets. Record p50/p95/p99, throughput, SLO misses, per-stage cost, CPU and memory. |
| M11 | Report and portfolio | Reproduce main tables and figures from recorded run artifacts in the report. Document caveats, operational trade-offs and tested commands. Ground portfolio claims in measured results. |

All planned milestones are complete. The portfolio report assembles the offline and serving results, and the reproduction guide records the commands and pinned inputs. SASRec and a learned controller remain conditional research follow-ups to the mean-pooled tower and rule policy. [Verified progress](PROGRESS.md) · [Portfolio report](docs/portfolio/REPORT.md).
