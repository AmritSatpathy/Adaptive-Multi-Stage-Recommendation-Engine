# FAISS search and retrieval benchmarking

## Indexing and candidate eligibility

Build the exact reference with `IndexFlatIP` and the graph with `IndexHNSWFlat`. Both use float32 inner products. Normalize item and query vectors for cosine similarity, which requires nonzero vectors. Preserve vector magnitudes for dot product. Insert items in sorted raw-ID order and map dense FAISS positions back to raw IDs. Reject duplicate item IDs when building.

The optional raw-ID allow-list applies to the entire search batch. Unknown IDs contribute no eligible positions and repeated entries are collapsed. Flattening the list into internal positions lets Flat use its subset selector and HNSW use membership checks as it traverses the graph. Candidate width is capped at the eligible count. HNSW may return fewer neighbors at a requested effort, in which case remaining positions carry `-1` and `-inf`. Equal scores follow FAISS's tie ordering, including at the top-k boundary. [FAISS search parameters and selectors](https://github.com/facebookresearch/faiss/wiki/Setting-search-parameters-for-one-query).

Pass HNSW `efSearch` through the per-call search parameters. Store graph size, construction effort, default search effort, similarity, dimensions, row count, and checksums with the serialized index and ID map. The source embedding hash identifies the vector snapshot. Load locally produced bundles and validate their checksums and native index layout before using them.

## Benchmark protocol

Replay a seeded sample of warm standard-validation user-days from the selected M4 checkpoint. Use each day's request time for user features and verify indexed items were exposed before validation. Verify the raw ID mapping, source hashes and re-encoded item vectors before timing. Query selection uses exposure records and the trained-user mask, with final test partitions reserved.

Run full-catalogue and independently sampled shared allow-list scenarios. The allow-list models a synthetic catalogue restriction on the same real query vectors. Give both backends the same requests and eligible IDs. Repeat the search cases after warming each backend and vary the order of backend cases across repeats. This protocol times the synchronous retrieval wrapper, including normalization, filter setup and ID translation. It excludes query encoding, index load, ranking, HTTP and queueing.

Recall@k is the size of the intersection of the returned and exact top-k ID sets divided by the exact set size, averaged over queries. Missing slots reduce recall and are also measured in the fill fraction. Equal-score boundary items can change the overlap. Report p50, p95 and p99 per batch and calculate queries per second from timed search calls. Use serialized FAISS bytes plus raw ID bytes for a comparable storage estimate. The Linux RSS change around each in-process index build provides a secondary process-memory observation and includes allocator and page effects.
