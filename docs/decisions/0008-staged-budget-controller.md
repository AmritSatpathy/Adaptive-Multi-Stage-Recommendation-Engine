# Staged budget controller

The controller and execution path are usable without an HTTP server. `BudgetController` makes decisions from supplied time, load and history inputs. `BudgetCascade` executes the selected stages through a typed interface and uses an injectable monotonic clock. The current model stages use the early M6 tower and HNSW index, the saved M6 pointwise model, and M7 embedding MMR at relevance weight 0.75. The replay verifies M6 source hashes and cutoffs and verifies that HNSW was built from the same item vectors as the M6 Flat reference. The optional raw-ID allow-list is enforced by both HNSW and the popularity fallback.

| Profile | Retrieve | Rank | Re-rank prefix | Return | HNSW `efSearch` |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fast | 100 | 50 | 20 | 10 | 128 |
| Balanced | 300 | 150 | 50 | 10 | 384 |
| Quality | 1,000 | 500 | 100 | 10 | 1,024 |

A fixed policy executes its selected profile for a warm user, including when an overrun is predicted. Users without a trained tower ID or any prior exposure in that snapshot receive early positive-count popularity. An empty search uses the same eligible fallback. Short lists return any available items up to the requested fixed cutoff.

## Staged decisions

At each decision, remaining headroom is the request budget minus already-consumed queue time and monotonic elapsed processing. For proposed work with predicted cost `c`, compare headroom against `reserve + c × (1 + 0.2 × in_flight)`. The multiplier is a rule input for pressure sensitivity. An exact fit is feasible.

1. At admission choose the highest tier whose complete execution is estimated to fit. Users with fewer than five prior exposures are capped at balanced. If a full tier cannot fit, try the fast retrieval estimate alone, then fall back to popularity.
2. After search, recompute headroom and choose an affordable rank width at or below the retrieval tier. A normalized retrieval gap of at least 0.20 lowers the rank-width ceiling by one tier. The gap is the score difference between positions ten and eleven divided by the returned score range. Constant or short score lists have gap zero. This is a heuristic for the stability of the top ten.
3. After ranking, recompute headroom and choose the highest affordable re-ranking tier at or below the ranking tier. When a stage is skipped, return the best current eligible list. Adaptive mode skips optional stages for singleton lists.

Stages are synchronous. A stage already running can exceed the budget, and even fallback can miss a deadline. Report the admission forecast separately from actual completion, with stage choices and actual widths recorded per request. The forecast reflects the initially planned route and can differ from the stages eventually used.

## Calibration and measurement

Use the first two full-validation days by default to measure fixed profiles. Sample positive-supported user–surface–day windows in each exposure regime, warm up the models, and record fixed-profile end-to-end latency and observed-positive catalogue relevance before running adaptive measurement. Compute a pooled per-tier p95 for each stage on requests that executed all three stages. Set the reserve to the largest p95 residual processing time across those tiers with a floor of 0.15 ms. The sum of stage estimates helps admission decisions. Observed end-to-end p95 comes from whole requests.

Freeze those estimates and evaluate the four modes on paired samples from the later validation days. Every mode can return any eligible item from the common early catalogue. Compute Recall and NDCG against all resolved, observed positives in that catalogue for a sampled window, including positives retrieval misses. Labels for returned unobserved items are unavailable. This protocol measures recovery of known positives from the catalogue. M6 and M7 measured ordering inside retrieved, labeled windows. Keep standard and randomized exposure metrics separate and leave the final test held out.

The benchmark uses a serial process with real CPU timings. It tests each configured budget with both zero injected load and a fixture with 0.5 ms already queued and two in-flight requests. The latter affects policy inputs and the reported total. Actual concurrency, throughput, HTTP serialization and network latency are serving experiments. JSONL traces contain the sampled request inputs, stage and controller timings, attained quality, outputs, forecasts and actual misses. Store the traces and report under the ignored data directory.
