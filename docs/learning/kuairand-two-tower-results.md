# KuaiRand-Pure two-tower validation

The tower uses the M2/M3 full-catalogue user-day protocol, an hour of training-label lag, and best standard-validation NDCG@10 for epoch selection. Both validation regimes are evaluated after checkpoint reload. Scores below concern observed positives under logged catalogue support.

## Full validation

The default mean-pooling, in-batch configuration ran on the full catalogue with seed 42. It scored 48,794 standard and 33,017 randomized queries using 7,538–7,546 eligible candidates per day, matching M3.

| Model | Standard Recall@10 | Standard NDCG@10 | Randomized Recall@10 | Randomized NDCG@10 |
| --- | ---: | ---: | ---: | ---: |
| Item–item CF | 0.054446 | 0.030654 | 0.002447 | 0.001243 |
| Implicit ALS, seed 42 | 0.046716 | 0.023064 | 0.001896 | 0.000884 |
| BPR with sampled unobserved items, seed 42 | 0.040365 | 0.021981 | 0.002543 | 0.001267 |
| Two tower, seed 42 | 0.015509 | 0.008322 | 0.002068 | 0.001126 |

The full tower had lower NDCG@10 than item–item CF in both regimes. Standard training loss decreased from 4.420224 to 3.908040, and standard validation NDCG@10 increased across the three epochs. The checkpoint selected epoch 3 and exported 7,130 item vectors with width 32. The full comparison covers one tower seed and one training strategy. [Factorization reference](kuairand-factorization-results.md).

## Development ablations

All arms use 32-dimensional embeddings, a hidden width of 64, batch size 128, cosine similarity, masked softmax, temperature 0.1, Adam learning rate 0.001 and at most three epochs. Results are means of seeds 42, 123 and 2024 over 970 scored standard queries and 532 scored randomized queries. Daily catalogue sizes range from 4,276 to 4,463 candidates.

| Pooling and sampler | Standard Recall@10 | Standard NDCG@10 | Randomized Recall@10 | Randomized NDCG@10 |
| --- | ---: | ---: | ---: | ---: |
| Mean, in-batch | 0.007392 | 0.004045 | 0.001253 | 0.000883 |
| No history embedding, in-batch | 0.007020 | 0.004417 | 0.001253 | 0.000446 |
| Mean, uniform unobserved | 0.027009 | 0.017129 | 0.000940 | 0.000351 |
| Mean, popularity-weighted unobserved | 0.006046 | 0.003309 | 0.002684 | 0.001234 |

| Pooling and sampler | Standard NDCG@10 for seeds 42 / 123 / 2024 | Randomized NDCG@10 for seeds 42 / 123 / 2024 |
| --- | --- | --- |
| Mean, in-batch | 0.003967 / 0.002248 / 0.005920 | 0.000384 / 0.000384 / 0.001880 |
| No history embedding, in-batch | 0.002558 / 0.001918 / 0.008774 | 0.001004 / 0.000333 / 0.000000 |
| Mean, uniform unobserved | 0.016263 / 0.018478 / 0.016647 | 0.000000 / 0.000670 / 0.000384 |
| Mean, popularity-weighted unobserved | 0.004351 / 0.002574 / 0.003001 | 0.001120 / 0.000192 / 0.002390 |

Uniform sampling had the highest mean standard NDCG on development data. The randomized estimates were small and varied across seeds. Pooling and sampler results are specific to this subset, with no paired uncertainty estimates. The in-batch comparison changes the number of negatives as well as their source.

The seeded mean-pooling, in-batch development run re-created byte-identical `report.json`, `best.pt`, and `items.npz`. The report SHA-256 is `527c68aa274f90438a29420c39b0b63185a402c380b5d7affa038618b00737cb`. It exported 2,873 vectors of width 32 from epoch 2.

## Environment and evidence

The full CPU reference run took 244.90 seconds and used 718,456 KiB peak process RSS. It ran on an AMD Ryzen 7 6800HS under WSL2 with one PyTorch, OpenBLAS and OpenMP thread configured. Python was 3.12.3, PyTorch 2.14.0+cpu, NumPy 2.5.5 and pandas 3.1.2. The full report SHA-256 is `0e272b34ab64a63d76573b7f8f64d0a768c6bf2137732cdfe71cad2a8df919c5`. NVML failed to initialize inside and outside the sandbox. CUDA training and resource use remain unverified. [Reproduction commands](../../README.md).
