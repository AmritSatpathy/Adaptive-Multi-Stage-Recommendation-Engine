# Adaptive Multi-Stage Recommendation Engine

A video recommendation project investigating how to allocate retrieval and ranking work under a serving latency budget. The current implementation prepares KuaiRand-Pure with point-in-time features and compares CPU retrieval baselines and matrix factorization on validation. [Progress](PROGRESS.md) · [Architecture](DESIGN.md) · [Milestones](PLANS.md).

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

## Verify

```bash
uv run --locked pytest -q
uv run --locked ruff check .
uv run --locked ruff format --check src tests
```

The tests use synthetic fixtures and run on CPU. [Official release audit](docs/learning/kuairand-pure-audit.md) · [Research](RESEARCH.md) · [Experiment design](EXPERIMENTS.md).
