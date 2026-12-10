# Bounded diversity re-ranking

Re-rank the top 50 items in upstream score order by default. Keep the first occurrence of each raw ID before taking the prefix, and return at most the requested cutoff. Candidates past the prefix cannot enter the returned list. Score and objective ties retain upstream order. In the offline replay, the upstream ranker breaks ties by retrieval position and then by raw item ID.

Within the prefix, min–max scale the upstream score to `r(i)` in [0, 1]. Constant scores yield zero. Optionally blend it with a catalogue-scaled novelty value `n(i)` to form `u(i) = (1 − α) r(i) + α n(i)`. Choose the first item by maximum utility. For subsequent picks maximize `λ u(i) − (1 − λ) maxⱼ∈S sim(i,j)`, where `S` is the already selected set and `sim(i,j) = (1 + cosine(i,j)) / 2`. A zero vector is treated as cosine zero. The incremental redundancy update requires one prefix-wide vector product per pick and avoids allocating an all-pairs candidate similarity matrix. [Original MMR formulation](https://www.cs.cmu.edu/afs/cs/Web/People/jgc/publication/MMR_DiversityBased_Reranking_SIGIR_1998.pdf).

Use the early tower's frozen item embeddings for cosine similarity. Pure's item tags lack verified historical validity, so the implementation uses learned embedding proximity as its diversity signal. The measure can reflect collaborative similarity and does not assess semantic category balance.

For indexed item `i`, let `cᵢ` count its distinct standard-training exposure keys. Compute `pᵢ = (cᵢ + 1)/(Σⱼ cⱼ + |C|)` on the indexed catalogue `C`, and novelty as `−log₂ pᵢ`. The replay uses the same frozen counts in both validation regimes. Scale those bits once across the catalogue for the utility blend and report raw bits for evaluation. This measures exposure rarity in the observed history. [Self-information in recommender evaluation](https://castells.github.io/papers/recsys2011.pdf#page=3).

## Matched validation

Reload the saved M6 rankers and reconstruct M6's candidates, labels and features with the same chronological replay. The runner checks the input hashes and cutoffs, requires identical support counters, and verifies that the unchanged ranker's Recall and NDCG at the recorded cutoffs match to within 1e-12. Default to the pointwise model based on the M6 validation comparison. The CLI can replay the saved LambdaMART model as well. Report separately for standard and randomized validation. Every arm scores the same mixed user–surface–day windows at the M6 cutoffs. The final test remains reserved. [M6 protocol](0006-exposure-supported-ranking.md).

Sweep relevance weight λ over 0.25, 0.50, 0.75 and 0.90 with and without the same α = 0.20 novelty blend. Include the unchanged ranker's list and a novelty-only adjustment to its scores with λ = 1. Hold the prefix limit and final cutoffs fixed across arms. Derive every cutoff from a single run to the largest cutoff. Each arm can return the same number of candidates, including when short supported lists fill fewer than k slots.

- Recall and NDCG use all observed positives in each retrieved window as their relevance set.
- Intra-list diversity is the mean pairwise `(1 − cosine)/2` among returned items, averaged over lists with at least one pair. Report the pair-list denominator.
- Novelty is the mean item self-information in bits, averaged across returned lists.
- Catalogue coverage counts distinct returned raw IDs across the scored windows, divided by the number of indexed items. Also report average returned length and how often the returned sequence changes relative to the ranker.
