# Reproduce the portfolio evidence

## Rebuild the published report

Use Python 3.12 and the repository's uv lockfile. The report build needs the base dependencies, the checked-in [aggregate snapshot](evidence.json) and the [template](template.md). It uses no user-level traces, dataset, model weights or network service.

```bash
uv sync --locked
uv run --locked python scripts/build_portfolio.py --output-dir /tmp/readams-portfolio
```

The output contains the Markdown report, its compact evidence and two SVG figures. For verification against the archived original aggregate reports, use `--runs` with the directory containing the paths in the [source manifest](sources.json). Each source hash must match. The script also checks that the final offline report came from the recorded validation plan and that the HTTP runs used the same policy artifacts. Compare the two generated directories to verify parity.

```bash
uv run --locked python scripts/build_portfolio.py --runs data/experiments --output-dir /tmp/readams-portfolio-from-runs
diff -qr /tmp/readams-portfolio /tmp/readams-portfolio-from-runs
```

Use a fresh output directory for each invocation. Exact SVG reproduction uses the same locked Matplotlib and bundled DejaVu font. The original reports remain local under the ignored data directory. Wall-clock results and adaptive choices in a newly timed run can change, so the manifest pins recorded measurements for the published report.

## Run the CPU experiment pipeline

The following commands reproduce the workload and artifact dependencies in a fresh local run. Prepare the full KuaiRand-Pure bundle and verify the source archive as shown in the [setup guide](../../README.md#set-up-and-prepare-data). Run from the repository root.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
run_dir=data/experiments/reproduction
prepared=data/prepared/pure
early=data/prepared/pure-retriever
readams_cpu=(uv run --locked --extra ranking --extra faiss --extra torch-cpu readams)

uv run --locked readams prepare --config configs/kuairand-pure-retriever.toml \
  --data-dir data/raw/KuaiRand-Pure/data --output-dir "$early"

"${readams_cpu[@]}" two-tower --bundle "$prepared" --epochs 3 \
  --output-dir "$run_dir/m4-full-mean-inbatch-42"
"${readams_cpu[@]}" ann-benchmark --bundle "$prepared" \
  --tower-run "$run_dir/m4-full-mean-inbatch-42" --output "$run_dir/m5-full-faiss.json"

"${readams_cpu[@]}" two-tower --bundle "$early" --epochs 2 \
  --output-dir "$run_dir/m6-full-early-tower"
"${readams_cpu[@]}" index-build --items "$run_dir/m6-full-early-tower/items.npz" \
  --algorithm flat --output-dir "$run_dir/m6-full-early-flat"
"${readams_cpu[@]}" index-build --items "$run_dir/m6-full-early-tower/items.npz" \
  --algorithm hnsw --output-dir "$run_dir/m8-full-early-hnsw"

ranker_inputs=(--bundle "$prepared" --early-bundle "$early" \
  --tower-run "$run_dir/m6-full-early-tower" --index "$run_dir/m6-full-early-flat")
"${readams_cpu[@]}" ranking "${ranker_inputs[@]}" --output-dir "$run_dir/m6-full-ranking"
"${readams_cpu[@]}" reranking "${ranker_inputs[@]}" --ranking-run "$run_dir/m6-full-ranking" \
  --output "$run_dir/m7-full-reranking.json"

policy_inputs=("${ranker_inputs[@]}" --hnsw-index "$run_dir/m8-full-early-hnsw" \
  --ranking-run "$run_dir/m6-full-ranking")
"${readams_cpu[@]}" policy-benchmark "${policy_inputs[@]}" --output-dir "$run_dir/m8-full-sweep"
study_inputs=("${policy_inputs[@]}" --policy-run "$run_dir/m8-full-sweep")
"${readams_cpu[@]}" offline-study "${study_inputs[@]}" \
  --phase validation --study-dir "$run_dir/m9-full-study"
```

Review the emitted validation plan. For a separate final evaluation under those frozen settings, change the phase to `test` once in the new study directory.

```bash
"${readams_cpu[@]}" offline-study "${study_inputs[@]}" \
  --phase test --study-dir "$run_dir/m9-full-study"
```

## Replay HTTP traffic

Run the server in the same terminal, using the artifact variables above. Use another terminal for the load client.

```bash
uv run --locked --extra serving --extra ranking --extra faiss --extra torch-cpu \
  readams serve "${study_inputs[@]}" --port 8000 --slots 2 --queue-capacity 16
```

```bash
run_dir=data/experiments/reproduction
curl -fsS http://127.0.0.1:8000/health
uv run --locked --extra serving readams load-benchmark \
  --study-dir "$run_dir/m9-full-study" --output-dir "$run_dir/m10-http-reference"

uv run --locked --extra serving readams load-benchmark \
  --study-dir "$run_dir/m9-full-study" --output-dir "$run_dir/m10-http-smoke" \
  --requests 16 --concurrency 1 4 --patterns closed burst --budgets-ms 16 \
  --modes fast balanced quality adaptive

uv run --locked --extra serving readams load-benchmark \
  --study-dir "$run_dir/m9-full-study" --output-dir "$run_dir/m10-http-overload" \
  --requests 160 --concurrency 32 --patterns closed burst --budgets-ms 8 16 --rate-rps 400
```

The HTTP replay verifies the deployed artifact fingerprint and samples validation request keys. The full experiment writes aggregate reports and local traces. Keep the raw data, model exports and individual request traces in the ignored `data/` directory. [Offline study](../learning/kuairand-offline-study-results.md) · [HTTP results](../learning/kuairand-http-results.md)

## Verify the implementation

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run --locked \
  --extra serving --extra ranking --extra faiss --extra torch-cpu pytest -q
uv run --locked ruff check .
uv run --locked ruff format --check src scripts tests
```
