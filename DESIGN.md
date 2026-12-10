# Adaptive Multi-Stage Recommendation Engine

The engine will choose how much retrieval, ranking, and re-ranking work to perform per video recommendation request. The evaluation target is relevance under a measured latency constraint. [Implementation progress](PROGRESS.md).

## Data and artifact flow

```mermaid
flowchart LR
    L[KuaiRand-Pure standard and random logs] --> P[Chronological data preparation]
    P --> T[Standard train and validation]
    P --> E[Held-out standard and random exposures]
    T --> M[Trained models and item index]
    M --> S[Serving cascade]
    E --> O[Offline evaluation]
    S --> O
    S --> B[HTTP load benchmark]
```

M1 implements data preparation. The pipeline checks observation timestamps and exposure origin, assigns global time intervals, fits ID vocabularies on standard training rows, and writes separate standard and random partitions. M2 adds four CPU baselines and a validation comparison. Every model shares the standard training snapshot and the as-of candidate catalogue for each query. [Data contract](docs/decisions/0001-point-in-time-kuairand.md) · [Baseline protocol](docs/decisions/0002-matched-baseline-validation.md).

For a request at time `t`, history reads use timestamps strictly before `t`, even for exposures within the same millisecond. For ranking, freeze candidate eligibility, features, and cohort definitions at query time. Start each offline query with the catalogue of items seen in standard logs strictly earlier than its timestamp. Run a separately labelled analysis of newly uploaded items using prior-day upload metadata as a proxy for availability. Log membership is an incomplete catalogue proxy and the upload snapshot lacks historical visibility. Measure the fraction of labelled positives outside each eligible candidate set before interpreting ranking metrics.

## Models and serving path

| Component | Design |
| --- | --- |
| Baselines | Shared fit and recommendation interface for random, global and decayed popularity, sparse item–item CF, implicit ALS and BPR. The factorization command uses the same validation queries, eligible IDs, metric definitions and training-label gap as the baseline command. |
| Two towers | Encode user ID and an aggregated past history and item ID with proven as-of metadata. Use PyTorch, checkpoint the best validation model, and export batched item vectors. Keep comparisons between embedding sizes, losses and negative samplers configurable. |
| Retrieval | Use exact FAISS and HNSW on the same embeddings, similarity, and output eligibility rules. Track ANN fidelity and model relevance as separate quantities. Store vector/model version and ID mapping with the index. |
| Ranking | Compare retrieval order, pointwise LightGBM, and LambdaMART. Training examples come from temporally earlier retrieval or out-of-fold predictions, intersected with supported outcomes. Compute history features before the query and include retrieval scores only when generated as they would be at evaluation time. |
| Re-ranking | Apply bounded re-ranking with MMR, category diversity where as-of metadata is available, and novelty or popularity controls based on past data. Deduplicate by raw item ID before truncation. |
| Serving | FastAPI process loads a consistent model/index bundle, validates requests and records feature, search, ranking, re-ranking and controller durations. Batch candidate scoring within a request. Use a filtered popularity fallback for unknown users or insufficient history. |

Implicit ALS uses sparse positive-event counts and solves regularized normal equations on CPU. BPR learns pairwise rankings using one of two point-in-time negative pools. ALS and BPR batch candidate dot products for offline validation, use popularity for a user without learned factors, and fill leftover slots with eligible items that lack learned factors. [Factorization and sampling decisions](docs/decisions/0003-implicit-feedback-factorization.md).

Pure contains no verified slate/request ID in the supplied logs. Evaluate event-level click prediction on observed exposures first. If LambdaMART needs constructed queries, predeclare bounded user–surface time windows, snapshot features and candidates at each window start, and retain outcome-supported candidates observed within the window. Report observed inclusion, group sizes, exclusions and label mixes. Call the groups offline windows and quantify their sensitivity before using those metrics to select the ranker.

## Adaptive computation

| Policy profile | Retrieval candidates | Rank candidates | Re-rank candidates | Return |
| --- | ---: | ---: | ---: | ---: |
| Fast | 100 | 50 | 20 | 10 |
| Balanced | 300 | 150 | 50 | 10 |
| Quality | 1,000 | 500 | 100 | 10 |

Treat these widths as configuration defaults. Profiles also specify HNSW search effort and whether optional stages run. A fixed policy uses its selected profile. The initial adaptive policy selects a feasible retrieval profile using remaining time, queue or in-flight load, history length/activity and latency measurements from prior requests. Once retrieval finishes, use observed elapsed time, score margins or dispersion and validation-calibrated confidence proxies to adjust downstream widths. If estimated headroom falls below the lightest step, return the best available eligible list or invoke the cheap fallback. Use a monotonic clock, include controller and feature costs in the remaining budget, and expose both estimated and actual SLO misses.

Measure end-to-end latency under load to calibrate policy profiles. Stage quantiles help diagnose bottlenecks, and summing them does not establish an end-to-end percentile. Avoid mutating a shared ANN index's search settings across concurrent requests. Keep policy thresholds fixed during evaluation and save the policy version, inputs and selected profile in benchmark traces. Consider a learned controller only if validation shows measurable value over the rules.

## Repository layout

| Location | Responsibility |
| --- | --- |
| `src/readams/data/`, `configs/`, `tests/` | Implemented KuaiRand schema, features, preparation configs, and tests. |
| `src/readams/retrieval/`, `src/readams/evaluation/` | Implemented CPU retrieval baselines and shared validation reporting. Later milestones extend these packages. |
| `src/readams/ranking/`, `src/readams/reranking/`, `src/readams/policy/`, `src/readams/serving/` | Planned ranking, list optimization, controller, and service modules. |
| `data/` | Ignored input and generated data for local experiments. |
| `docs/decisions/`, `docs/learning/` | Assumptions and their consequences, plus verified dataset and modeling notes. |

The CPU path is required for smoke tests. Add PyTorch, FAISS, LightGBM and FastAPI when their milestones begin. Profile neural batch sizes and memory on constrained hardware before choosing CUDA training defaults.
