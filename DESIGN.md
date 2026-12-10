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
| Two towers | Independent PyTorch encoders use user and item IDs, mean-pooled mature positive history, prior exposure aggregates, and eligible upload metadata. Select by standard validation NDCG and export learned item vectors in batches. |
| Retrieval | Exact FAISS Flat and HNSW search use the same M4 item vectors and raw-ID eligibility rules. Immutable bundles store the index, source-vector hash, and ID mapping. HNSW effort can vary per search call. |
| Ranking | Fit pointwise LightGBM and LambdaMART on identical mixed exposure windows. Use a separately trained and selected early retriever for both ranker training and validation. The two objectives and retrieval-only order share the candidate set. |
| Re-ranking | Greedy MMR uses frozen item embeddings and a bounded, deduplicated prefix. An optional novelty blend uses standard-training exposure rarity. Category controls require point-in-time metadata. |
| Serving | FastAPI process loads a consistent model/index bundle, validates requests and records feature, search, ranking, re-ranking and controller durations. Batch candidate scoring within a request. Use a filtered popularity fallback for unknown users or insufficient history. |

Implicit ALS uses sparse positive-event counts and solves regularized normal equations on CPU. BPR learns pairwise rankings using one of two point-in-time negative pools. ALS and BPR batch candidate dot products for offline validation, use popularity for a user without learned factors, and fill leftover slots with eligible items that lack learned factors. [Factorization and sampling decisions](docs/decisions/0003-implicit-feedback-factorization.md).

The two-tower evaluation uses the same query-day catalogue and relevance protocol. It reads users' histories from the frozen standard training snapshot and uses the query timestamp for history, recency, and eligibility. The static item vectors keep catalogue indexing independent of user features and request time. The selected checkpoint and its sorted raw item IDs supply the index input. [Two-tower decisions](docs/decisions/0004-two-tower-retrieval.md).

FAISS Flat provides the exact candidate reference for M5's seeded replay. HNSW's neighbors are evaluated against that reference under the same search width, batch size and availability rules. The saved index bundles support subsequent ranking integration. [FAISS decisions](docs/decisions/0005-faiss-retrieval.md).

Pure contains no verified slate/request ID in the supplied logs. The ranker groups user–surface–day windows, snapshots features and candidates at their anchors, and retains the first resolved outcome per retrieved item within each window. Compare ordering on mixed windows and report pointwise AUC and log loss on all retrieved labeled rows. [Ranking protocol](docs/decisions/0006-exposure-supported-ranking.md).

M7 replays saved M6 rankers on the same supported validation windows. It checks input hashes and baseline metrics, then compares relevance, intra-list diversity, catalogue coverage and novelty at matched cutoffs. The NumPy re-ranker can act on any aligned ranked candidate list with item vectors. [Re-ranking decisions](docs/decisions/0007-bounded-diversity-reranking.md).

## Adaptive computation

| Policy profile | Retrieval candidates | Rank candidates | Re-rank candidates | Return | HNSW effort |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fast | 100 | 50 | 20 | 10 | 128 |
| Balanced | 300 | 150 | 50 | 10 | 384 |
| Quality | 1,000 | 500 | 100 | 10 | 1,024 |

The adaptive policy takes queue time, in-flight load, prior exposure count and calibrated stage costs at admission. It uses actual elapsed monotonic time and the retrieval score gap to choose downstream work. Return the best eligible list available when another stage cannot fit, or use early popularity if retrieval cannot run. The cascade records policy version, stage choices, initial estimated completion and actual elapsed time. HNSW effort is passed per request.

M8 measures fixed-profile costs on an earlier validation slice before measuring adaptive decisions on a later paired slice. Calibration uses stage p95 values as estimates. Reported end-to-end percentiles come from whole requests. M10 measures actual HTTP latency separately from the offline replay. [Controller and replay](docs/decisions/0008-staged-budget-controller.md).

M9 evaluates fixed and adaptive policies on later paired validation windows with frozen M8 costs. It selects a feasible fixed comparator per budget, checks a saved plan before reading the test partitions, and reports catalogue recovery separately from label-supported and sampled diagnostics. Quality intervals keep each user's paired windows together and latency intervals resample whole trials. [Offline evaluation](docs/decisions/0009-frozen-offline-study.md).

## HTTP serving

The service uses the same verified policy artifacts as M9. FastAPI validates requests, and a bounded queue dispatches synchronous inference to worker slots. Actual admission queue time and co-running requests feed the adaptive controller. Health exposes the model fingerprint and minimum query timestamp, and recommendations include their stage traces. The benchmark measures both end-to-end HTTP latency and its server-side components. [Serving and load protocol](docs/decisions/0010-http-serving-and-load.md).

## Repository layout

| Location | Responsibility |
| --- | --- |
| `src/readams/data/`, `configs/`, `tests/` | Implemented KuaiRand schema, features, preparation configs, and tests. |
| `src/readams/retrieval/`, `src/readams/evaluation/` | Implemented CPU retrieval baselines and shared validation, benchmark and final-study reporting. |
| `src/readams/ranking/` | Implemented exposure-supported examples, point-in-time features, and LightGBM models. |
| `src/readams/reranking/` | Implemented bounded MMR and exposure-based novelty. |
| `src/readams/policy/` | Implemented budget rules, model stages and a traced cascade. |
| `src/readams/serving/` | Implemented HTTP service, bounded admission, trace schema and load benchmark. |
| `data/` | Ignored input and generated data for local experiments. |
| `docs/decisions/`, `docs/learning/` | Assumptions and their consequences, plus verified dataset and modeling notes. |
| `docs/portfolio/`, `scripts/build_portfolio.py` | Published synthesis, compact aggregate evidence, pinned source reports and deterministic document and figure build. |

The CPU path is required for smoke tests. Classical baselines run without the optional PyTorch, FAISS and LightGBM extras. Neural retrieval has locked PyTorch CPU and CUDA builds, while vector search and ranking use locked CPU dependencies. FastAPI, Uvicorn and the HTTP benchmark are in the optional serving extra. Profile neural batch sizes and memory on constrained hardware before choosing CUDA training defaults.
