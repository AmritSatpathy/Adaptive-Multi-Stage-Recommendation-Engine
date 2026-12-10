# KuaiRand-Pure HTTP serving measurements

The benchmark ran over loopback TCP on an AMD Ryzen 7 6800HS under WSL2. The server used one Uvicorn process, two inference slots, sixteen waiting requests and one configured native model thread per inference. It loaded the full 6,842-item HNSW catalogue and the same model and policy artifacts as the M9 validation replay. Within each sweep, all settings received the same seeded request list drawn from that validation trace. [HTTP measurement protocol](../decisions/0010-http-serving-and-load.md).

| Sweep | Client concurrency | Arrival patterns | Budgets ms | Modes | Scenarios | Requests | HTTP 200 | HTTP 503 |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| Smoke | 1, 4 | closed, burst | 16 | fast, balanced, quality, adaptive | 16 | 256 | 256 | 0 |
| Reference | 1, 4, 8 | closed, paced, burst | 8, 16, 32 | fast, adaptive | 54 | 6,480 | 6,480 | 0 |
| Overload | 32 | closed, burst | 8, 16 | fast, adaptive | 8 | 1,280 | 967 | 313 |

The reference paced and burst patterns offered 120 requests/s. The overload burst offered 400 requests/s. Closed-loop scenarios admitted requests as connections became available. Warm-up requests are outside the measured counts. None of the three sweeps logged a transport error.

## Reference at a 16 ms budget

RTT measures dispatch through the complete HTTP body and percentiles use successful responses. Scheduled p95 includes client-side scheduling delay for paced and burst arrivals. HTTP misses count responses over the RTT budget and any unsuccessful requests.

| Client concurrency | Pattern | Mode | RTT p50 / p95 / p99 ms | Scheduled p95 ms | Success req/s | HTTP misses |
| ---: | --- | --- | ---: | ---: | ---: | ---: |
| 1 | Burst | Fast | 9.51 / 12.73 / 13.68 | 88.60 | 110.6 | 0.0% |
| 1 | Burst | Adaptive | 11.28 / 14.32 / 15.14 | 252.18 | 95.4 | 0.0% |
| 1 | Closed | Fast | 9.79 / 12.11 / 13.46 | 12.11 | 109.7 | 0.0% |
| 1 | Closed | Adaptive | 11.29 / 13.68 / 14.71 | 13.68 | 96.2 | 0.8% |
| 1 | Paced | Fast | 9.18 / 11.10 / 11.75 | 41.97 | 116.7 | 0.0% |
| 1 | Paced | Adaptive | 11.37 / 12.82 / 13.39 | 225.85 | 97.6 | 0.0% |
| 4 | Burst | Fast | 28.18 / 48.74 / 62.43 | 75.22 | 120.0 | 90.8% |
| 4 | Burst | Adaptive | 23.79 / 29.16 / 84.50 | 70.91 | 120.8 | 90.0% |
| 4 | Closed | Fast | 30.60 / 37.74 / 43.23 | 37.74 | 137.5 | 95.0% |
| 4 | Closed | Adaptive | 19.45 / 25.13 / 28.95 | 25.13 | 202.6 | 85.0% |
| 4 | Paced | Fast | 14.05 / 34.44 / 37.76 | 35.78 | 118.6 | 38.3% |
| 4 | Paced | Adaptive | 18.37 / 27.90 / 31.13 | 28.33 | 119.3 | 66.7% |
| 8 | Burst | Fast | 44.02 / 73.84 / 83.96 | 80.53 | 119.4 | 99.2% |
| 8 | Burst | Adaptive | 30.03 / 42.12 / 43.17 | 46.03 | 123.2 | 93.3% |
| 8 | Closed | Fast | 59.51 / 74.93 / 82.07 | 74.93 | 134.3 | 100.0% |
| 8 | Closed | Adaptive | 22.38 / 88.25 / 107.25 | 88.25 | 269.8 | 97.5% |
| 8 | Paced | Fast | 10.07 / 16.18 / 19.69 | 17.32 | 120.5 | 5.8% |
| 8 | Paced | Adaptive | 16.26 / 23.58 / 24.58 | 23.88 | 119.7 | 54.2% |

At closed concurrency 4 and 16 ms, adaptive completed more requests per second and reduced RTT p95 relative to Fast, while 85% of requests still exceeded budget. At paced concurrency 8 for the same budget, Fast had the lower miss rate. A lower p95 alone did not guarantee more requests meeting their deadlines. The HTTP sweep measures serving behavior for returned items. The frozen offline study measures relevance. [Offline results](kuairand-offline-study-results.md).

### Stage cost and resources

The following measurements are from closed concurrency 4 at 16 ms. Stage p95 uses requests that executed the stage.

| Mode | Server p95 ms | Queue p95 ms | Context p95 ms | Controller p95 ms | Search p95 ms | Rank p95 ms | MMR p95 ms | Server CPU % of one core | Sampled peak RSS MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fast | 32.904 | 15.794 | 0.446 | 0.018 | 10.337 | 8.359 | 3.496 | 123.8 | 945.7 |
| Adaptive | 19.203 | 13.695 | 0.431 | 0.048 | 10.066 | 10.996 | 3.812 | 125.0 | 945.7 |

The reference server's sampled RSS reached 945.7 MiB. Scenario CPU usage ranged from 44.7% to 129.1% of one logical core. Health reported 8.86 seconds from artifact loading through pool initialization, ahead of request warm-up.

## Overload at concurrency 32

The bounded queue rejected 313 of 640 Fast requests and accepted all 640 adaptive requests. The adaptive path frequently exited at retrieval or used popularity fallback. Every attempt missed the 8 or 16 ms end-to-end budget. In this sweep, admission success did not imply deadline success. The server-side and client timings diverged materially at this concurrency.

## Artifacts

The reports contain all measured budgets and detail per-stage timing distributions, exit counts, estimated and actual deadlines, server CPU, and sampled RSS. Timing can vary with scheduling on the shared host. Throughput and tail latency describe a single co-located client and server with a bounded connection pool. Service relevance, remote network timing and multi-process scaling remain outside the loopback benchmark. [Commands](../../README.md).

| Local run | Report SHA-256 | Trace SHA-256 |
| --- | --- | --- |
| `data/experiments/m10-http-smoke` | `b70cf3e621f4c4305063a0d86491f2fc8ecaaeda7a6dd30ed37c16669ab78f85` | `ce61a18799cca2a8844389bde3e149d420e6f2c70aa2b5d15a2ab36d9810ba84` |
| `data/experiments/m10-http-reference` | `8dcae6d2959152ee4d3262d1d49910c5778c63c89d2db652c5cdc811f366436a` | `398c2d1d466a9a9717f7b3bc633f2a8e464c0b1e36eecf34169f445645cde89d` |
| `data/experiments/m10-http-overload` | `6d49d0810f693bc06aa95b50936bb9b18cc6afa19216cef44bb5e2b0f0724dbf` | `92eb2887fe833eaab3b790b1d689db2c93d726879d58ec3cb8b0d4dd18703ae6` |
