# KuaiRand-Pure FAISS retrieval benchmark

The full run searched 7,130 item vectors of dimension 32 with cosine similarity from the full M4 checkpoint. Seed 42 selected 512 of 80,265 warm standard-validation user-days. Each backend received the same query vectors and candidate eligibility. The synthetic allow-list contained 1,782 item IDs. HNSW used M = 16 and efConstruction = 100. Each case ran three timed passes after warm-up on one FAISS thread. [Benchmark protocol](../decisions/0005-faiss-retrieval.md).

## Build time and memory

| Index | Build time (ms) | Serialized bytes including raw IDs | Build RSS change (KiB) |
| --- | ---: | ---: | ---: |
| Flat | 1.643 | 969,725 | 512 |
| HNSW | 458.551 | 1,996,162 | 896 |

The serialized byte count includes the native index payload and 64-bit IDs. The RSS change is the observed resident-page change around each in-process build. The HNSW build was measured after Flat. Allocator state and page accounting affect those deltas. The whole benchmark command, including checkpoint replay, peaked at 671,508 KiB RSS and took 54.24 seconds.

## Recall by search effort

Flat is the exact reference with recall 1.000000. Both batch sizes gave the same rounded recall in this run.

| Eligibility | Requested k | HNSW efSearch 32 | efSearch 128 | efSearch 512 |
| --- | ---: | ---: | ---: | ---: |
| Full | 10 | 0.985156 | 1.000000 | 1.000000 |
| Full | 100 | 0.868320 | 0.995918 | 1.000000 |
| Full | 300 | 0.666165 | 0.965775 | 0.999844 |
| Full | 1,000 | 0.323150 | 0.715932 | 0.990293 |
| Allow-list | 10 | 0.948242 | 0.998828 | 1.000000 |
| Allow-list | 100 | 0.593848 | 0.937266 | 0.999687 |
| Allow-list | 300 | 0.278945 | 0.641081 | 0.977298 |
| Allow-list | 1,000 | 0.088037 | 0.224609 | 0.514729 |

## Latency and throughput

Latencies are per search batch. These rows show configurations of interest. The JSON report contains all 64 cases, including the fraction of slots returned.

| Eligibility | Batch | k | Index and effort | p50 (ms) | p95 (ms) | p99 (ms) | Queries/s |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| Full | 1 | 10 | Flat | 0.098 | 0.201 | 0.273 | 8,794 |
| Full | 1 | 10 | HNSW 32 | 0.092 | 0.183 | 0.308 | 9,223 |
| Full | 32 | 10 | Flat | 1.743 | 3.232 | 3.480 | 16,469 |
| Full | 32 | 10 | HNSW 32 | 0.917 | 1.283 | 1.390 | 33,538 |
| Full | 32 | 100 | Flat | 3.577 | 4.743 | 7.341 | 8,395 |
| Full | 32 | 100 | HNSW 128 | 3.188 | 4.194 | 4.531 | 9,515 |
| Full | 32 | 300 | Flat | 5.347 | 6.053 | 6.387 | 5,885 |
| Full | 32 | 300 | HNSW 512 | 13.331 | 15.777 | 16.375 | 2,358 |
| Full | 32 | 1,000 | Flat | 11.159 | 12.775 | 13.686 | 2,843 |
| Full | 32 | 1,000 | HNSW 512 | 22.510 | 26.209 | 29.587 | 1,398 |
| Allow-list | 32 | 10 | Flat | 1.155 | 1.944 | 2.186 | 24,397 |
| Allow-list | 32 | 10 | HNSW 512 | 14.737 | 26.066 | 27.018 | 1,929 |
| Allow-list | 32 | 1,000 | Flat | 9.535 | 10.988 | 11.663 | 3,290 |
| Allow-list | 32 | 1,000 | HNSW 512 | 20.945 | 25.331 | 26.317 | 1,485 |

For unfiltered batches of 32 at k=10, HNSW at effort 32 reduced p95 from 3.232 to 1.283 ms at 98.52% exact-neighbor recall. At k=1,000, unfiltered HNSW at effort 512 cost more than Flat and recovered 99.03% of the exact set. Under the allow-list at that effort it filled 51.83% of requested slots. The measured trade-off depends on candidate width, batch size and eligibility.

## High-effort check at k=1,000

A separate run reused the same seed, workload and eligibility with `--candidate-counts 1000 --batch-sizes 32 --search-efforts 4096`. HNSW filled every slot in both scenarios. Recovering almost the entire exact set at that width incurred high search cost.

| Eligibility | Index and effort | Exact-neighbor recall | p95 (ms) | Queries/s |
| --- | --- | ---: | ---: | ---: |
| Full | Flat | 1.000000 | 12.727 | 2,845 |
| Full | HNSW 4096 | 1.000000 | 347.427 | 113 |
| Allow-list | Flat | 1.000000 | 11.326 | 3,190 |
| Allow-list | HNSW 4096 | 0.999996 | 319.231 | 113 |

## Reproduce

The run used an AMD Ryzen 7 6800HS under WSL2, Python 3.12.3, NumPy 2.5.5, PyTorch 2.14.0+cpu, and FAISS 1.16.1 with its AVX2 build. The full report at `data/experiments/m5-full-faiss.json` has SHA-256 `1d8e9d7adb8fdbbacbb03ed598aa484664a6acb94ac1eb28b4cabf8cfbb469a5`. The high-effort report at `data/experiments/m5-full-ef4096.json` has SHA-256 `3fbb950ca23bbdb0292367572b0605be3fc3d0cd8cc3a14def4d0eb408afedac`. The item export SHA-256 is `7159b2844d7ca0ecaa33db32d97b1b4d6e771829079015e3a6a0371d0d477d23`. Width, effort, filter and batch settings describe this CPU workload. Latencies exclude encoding, ranking, HTTP and production concurrency. [Commands](../../README.md).
