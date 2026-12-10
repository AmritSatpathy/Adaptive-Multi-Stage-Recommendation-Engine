# Adaptive Multi-Stage Recommendation Engine

A CPU video recommendation cascade for KuaiRand-Pure, with a frozen offline evaluation and a measured FastAPI load sweep. The project tests how retrieval breadth, ranking and request-time compute affect observable relevance and deadline attainment. [Portfolio report](docs/portfolio/REPORT.md) · [Architecture](DESIGN.md) · [Milestones](PLANS.md).

## Set up and prepare data

Install Python 3.12 and uv, then run `uv sync --locked`. Download the official Pure archive and keep it under the ignored local `data/` directory. [KuaiRand release](https://zenodo.org/records/10439422).

```bash
mkdir -p data/raw
wget -O data/raw/KuaiRand-Pure.tar.gz https://zenodo.org/records/10439422/files/KuaiRand-Pure.tar.gz
printf '%s\n' '0820331067a3784d9691136f772b35a7  data/raw/KuaiRand-Pure.tar.gz' | md5sum -c -
tar -xzf data/raw/KuaiRand-Pure.tar.gz -C data/raw

uv run --locked readams prepare \
  --config configs/kuairand-pure-dev.toml \
  --data-dir data/raw/KuaiRand-Pure/data \
  --output-dir data/prepared/pure-dev

uv run --locked readams prepare \
  --config configs/kuairand-pure.toml \
  --data-dir data/raw/KuaiRand-Pure/data \
  --output-dir data/prepared/pure
```

The development config keeps approximately 2% of users across the two regimes using a seeded hash. It parses the official source files to validate them and sample consistently. Each run writes a new directory containing `standard/` and `random/` train, validation and test CSVs, train-fitted ID maps, catalogue upload dates and a `manifest.json` with schema and split diagnostics. The random training partition is empty with the shipped cutoffs.

The default label `is_click` means click or valid play depending on UI. Edit the TOML `target` to select another published binary outcome. Downstream code should use the manifest's `model_feature_columns` as its numeric feature allowlist. The data contract records the availability assumptions for snapshot fields, held-out data, and catalogue metadata. [Data contract](docs/decisions/0001-point-in-time-kuairand.md).

## Compare retrieval baselines

```bash
uv run --locked readams baselines \
  --bundle data/prepared/pure \
  --output data/experiments/pure-baselines.json
```

Use the `pure-dev` bundle for a smoke run. The command fits random, global popularity, time-decayed popularity and item–item collaborative filtering on a shared training snapshot. It reports Recall@10 and NDCG@10 for standard and randomized validation separately, with candidate and cohort counts. Defaults use a three-day popularity half-life, 100 neighbors per item, a 60-minute training-label gap, and random seeds 42, 123 and 2024. See `readams baselines --help` for overrides. The JSON records the settings, input SHA-256 hashes, split cutoffs and software versions. [Validation protocol](docs/decisions/0002-matched-baseline-validation.md) · [Measured results](docs/learning/kuairand-baseline-results.md).

## Compare matrix factorization

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run --locked readams factorization \
  --bundle data/prepared/pure \
  --output data/experiments/pure-factorization.json
```

This comparison runs all four baselines, implicit ALS, and two BPR training arms using exposed negatives or sampled unobserved items. The default is 24 factors, six ALS iterations and six BPR epochs, with seeds 42, 123 and 2024. The report includes the matched validation metrics and counts of BPR pairs by provenance and epoch. Use `--seed`, `--factors`, `--als-iterations` or `--bpr-epochs` to change the CPU run. The development bundle runs the same pipeline on the sampled data. [Factorization and sampling decisions](docs/decisions/0003-implicit-feedback-factorization.md) · [Measured results](docs/learning/kuairand-factorization-results.md).

## Train two-tower retrieval

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run --locked --extra torch-cpu readams two-tower \
  --bundle data/prepared/pure-dev \
  --output-dir data/experiments/pure-dev-two-tower
```

Use `data/prepared/pure` for the full run. The command selects the checkpoint on standard validation NDCG@10 and evaluates both exposure regimes after reloading it. It writes `best.pt`, `items.npz` and `report.json`. The item export contains aligned raw IDs and float32 embeddings with the similarity setting. The Python checkpoint loader exposes the model and ID maps. User history features are reconstructed from the prepared snapshot.

Use `--pooling none`, `--sampler uniform`, or `--sampler popularity` for the documented ablations. Use `--seed`, `--embedding-dim`, `--similarity`, `--loss`, `--batch-size` and `--epochs` to configure the run. For CUDA, use `--extra torch-cuda` in place of `--extra torch-cpu` and pass `--device cuda`. The CUDA build targets CUDA 12.6 on supported Linux and Windows systems. [Installation guides](https://docs.astral.sh/uv/guides/integration/pytorch/) · [PyTorch builds](https://pytorch.org/get-started/previous-versions/).

[Two-tower data and training decisions](docs/decisions/0004-two-tower-retrieval.md) · [Measured results](docs/learning/kuairand-two-tower-results.md).

## Build and benchmark FAISS retrieval

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run --locked --extra faiss --extra torch-cpu readams ann-benchmark \
  --bundle data/prepared/pure-dev \
  --tower-run data/experiments/pure-dev-two-tower \
  --output data/experiments/pure-dev-faiss.json

OMP_NUM_THREADS=1 uv run --locked --extra faiss readams index-build \
  --items data/experiments/pure-dev-two-tower/items.npz \
  --algorithm hnsw \
  --output-dir data/experiments/pure-dev-hnsw
```

Use the full prepared data and its corresponding M4 output for the full benchmark. The benchmark checks checkpoint and item-vector compatibility, encodes warm standard-validation user-days, and times Flat and HNSW search on the same queries. See `ann-benchmark --help` for candidate counts, search effort, batch sizes and seeds.

`index-build` also supports `--algorithm flat`. Pass the saved directory and a floating-point query matrix in `.npy` format to `index-search --index ... --queries ... --output results.npz`. Provide a shared raw-ID allow-list with `--allowed-ids allowed.npy` and request effort with `--ef-search` for HNSW. Results contain raw `item_ids` and descending `scores`, with `-1` and `-inf` marking missing neighbors. [FAISS decisions](docs/decisions/0005-faiss-retrieval.md) · [Measured results](docs/learning/kuairand-faiss-results.md).

## Fit and evaluate LightGBM ranking

Prepare the usual development bundle, then train an early retriever that finishes selection before the ranker fit interval.

```bash
uv run --locked readams prepare \
  --config configs/kuairand-pure-dev-retriever.toml \
  --data-dir data/raw/KuaiRand-Pure/data \
  --output-dir data/prepared/pure-dev-retriever

OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run --locked --extra torch-cpu readams two-tower \
  --bundle data/prepared/pure-dev-retriever --epochs 2 \
  --output-dir data/experiments/ranking-dev-tower

OMP_NUM_THREADS=1 uv run --locked --extra faiss readams index-build \
  --items data/experiments/ranking-dev-tower/items.npz --algorithm flat \
  --output-dir data/experiments/ranking-dev-flat

OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run --locked --extra ranking --extra faiss --extra torch-cpu readams ranking \
  --bundle data/prepared/pure-dev --early-bundle data/prepared/pure-dev-retriever \
  --tower-run data/experiments/ranking-dev-tower --index data/experiments/ranking-dev-flat \
  --output-dir data/experiments/ranking-dev
```

Use the corresponding full prepared bundle and `configs/kuairand-pure-retriever.toml` for the full run, with new output directories. The ranker writes `pointwise.txt`, `lambdamart.txt` and `report.json`. Both rankers train on identical mixed exposure windows. The report compares them with retrieval order and records candidate inclusion, Recall and NDCG, and pointwise AUC and log loss for each validation exposure regime. Use `--candidate-count`, `--k`, `--rounds` and `--seed` to configure the comparison. [Ranking protocol](docs/decisions/0006-exposure-supported-ranking.md) · [Measured results](docs/learning/kuairand-ranking-results.md).

## Sweep diversity and novelty weights

Use an existing M6 ranker and its exact prepared data, tower and index. The sweep replays the original validation cutoffs and checks the ranker baseline before publishing its comparison.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run --locked --extra ranking --extra faiss --extra torch-cpu readams reranking \
  --bundle data/prepared/pure-dev --early-bundle data/prepared/pure-dev-retriever \
  --tower-run data/experiments/ranking-dev-tower --index data/experiments/ranking-dev-flat \
  --ranking-run data/experiments/ranking-dev --output data/experiments/reranking-dev.json
```

The default sweep uses the saved pointwise model and the first 50 distinct items in each supported list. Use `--ranker lambdamart` to replay the other model, `--limit` to set the candidate prefix, and `--relevance-weights` and `--novelty-weight` to configure the sweep. A novelty weight of zero runs the unchanged ranking and MMR-only arms. The report records Recall, NDCG, intra-list diversity, catalogue coverage, novelty bits, and list lengths in each validation regime. [Re-ranking protocol](docs/decisions/0007-bounded-diversity-reranking.md) · [Measured results](docs/learning/kuairand-reranking-results.md).

## Benchmark the request-budget controller

Build an HNSW index from the same early vectors used by the M6 Flat index and ranker. Run the paired CPU replay with those saved artifacts.

```bash
OMP_NUM_THREADS=1 uv run --locked --extra faiss readams index-build \
  --items data/experiments/ranking-dev-tower/items.npz --algorithm hnsw \
  --output-dir data/experiments/policy-dev-hnsw

OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run --locked --extra ranking --extra faiss --extra torch-cpu readams policy-benchmark \
  --bundle data/prepared/pure-dev --early-bundle data/prepared/pure-dev-retriever \
  --tower-run data/experiments/ranking-dev-tower --index data/experiments/ranking-dev-flat \
  --hnsw-index data/experiments/policy-dev-hnsw --ranking-run data/experiments/ranking-dev \
  --output-dir data/experiments/policy-dev
```

The run writes `report.json` and `trace.jsonl`. Use `--calibration-days`, `--samples-per-regime`, `--budgets-ms`, and `--seed` to reproduce a workload. The serial replay measures stage and processing time and supplies deterministic queue and in-flight load fixtures. [Protocol](docs/decisions/0008-staged-budget-controller.md) · [Measured results](docs/learning/kuairand-policy-results.md).

## Run the offline study and frozen final replay

Pass the same prepared data, tower, Flat and HNSW indexes, and pointwise model used in the M8 benchmark. For the full study, use the corresponding full paths for each argument.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run --locked --extra ranking --extra faiss --extra torch-cpu readams offline-study \
  --phase validation --bundle data/prepared/pure-dev --early-bundle data/prepared/pure-dev-retriever \
  --tower-run data/experiments/ranking-dev-tower --index data/experiments/ranking-dev-flat \
  --hnsw-index data/experiments/policy-dev-hnsw --ranking-run data/experiments/ranking-dev \
  --policy-run data/experiments/policy-dev --study-dir data/experiments/study-dev
```

Validation writes `plan.json`, `report.json`, `trace.jsonl`, and `frontier.svg`. For a frozen final run, repeat the command with `--phase test` and the same artifact paths and study directory. The final phase takes the settings and comparators from the plan, then writes its results to the `final/` subdirectory. Use validation or synthetic data to develop and tune. Seeds, budgets, sample counts and bootstrap draws can be configured during validation. [Study protocol](docs/decisions/0009-frozen-offline-study.md) · [Measured results](docs/learning/kuairand-offline-study-results.md).

## Serve and benchmark over HTTP

Use the same prepared data, index and model artifacts as the M8 calibration and M9 validation plan. Start the server in one terminal.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run --locked --extra serving --extra ranking --extra faiss --extra torch-cpu readams serve \
  --bundle data/prepared/pure --early-bundle data/prepared/pure-retriever \
  --tower-run data/experiments/m6-full-early-tower --index data/experiments/m6-full-early-flat \
  --hnsw-index data/experiments/m8-full-early-hnsw --ranking-run data/experiments/m6-full-ranking \
  --policy-run data/experiments/m8-full-sweep
```

In another terminal, check readiness, request recommendations, or run the paired HTTP sweep.

```bash
curl -fsS http://127.0.0.1:8000/health
curl -fsS http://127.0.0.1:8000/recommend -H 'Content-Type: application/json' \
  -d '{"user_id":42,"tab":1,"mode":"adaptive","budget_ms":16}'

uv run --locked --extra serving readams load-benchmark \
  --study-dir data/experiments/m9-full-study --output-dir data/experiments/http-reference
```

The server defaults to two worker slots and sixteen waiting requests. Use `--slots` and `--queue-capacity` to configure admission. Supply the same `--port` to both commands when changing the default.

The benchmark writes `report.json` and `trace.jsonl`. Configure it with `--concurrency`, `--patterns`, `--budgets-ms`, `--modes`, `--requests`, `--rate-rps` or `--seed`. To reproduce the overload sweep, add `--requests 160 --concurrency 32 --patterns closed burst --budgets-ms 8 16 --rate-rps 400` and choose a fresh output directory. [API contract](docs/decisions/0010-http-serving-and-load.md) · [Measured HTTP results](docs/learning/kuairand-http-results.md).

## Rebuild the portfolio report

Generate the published tables and SVGs from the checked-in aggregate evidence. This command uses the base environment.

```bash
uv run --locked python scripts/build_portfolio.py --output-dir /tmp/readams-portfolio
```

Add `--runs data/experiments` to verify the original aggregate reports against their pinned SHA-256 values and reconstruct the evidence snapshot. [Exact commands and artifact handoffs](docs/portfolio/REPRODUCE.md).

## Verify

```bash
uv run --locked --extra serving --extra ranking --extra faiss --extra torch-cpu pytest -q
uv run --locked ruff check .
uv run --locked ruff format --check src scripts tests
```

The tests use synthetic fixtures and run on CPU. A base install runs the tests that use the core dependencies, with FAISS, PyTorch and LightGBM module tests skipped. [Official release audit](docs/learning/kuairand-pure-audit.md) · [Research](RESEARCH.md) · [Experiment design](EXPERIMENTS.md).
