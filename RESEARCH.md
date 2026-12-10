# Research foundation

The project asks when a video recommender should spend more computation on a request. It uses a retrieval, ranking, and re-ranking cascade, measures each stage, and compares adaptive allocation with fixed policies on matched requests. The approach builds on established work in recommendation, retrieval, and adaptive inference.

## Retrieval and recommendation

| Work | Foundation and project implication |
| --- | --- |
| Covington, Adams and Sargin, RecSys 2016 | YouTube describes candidate generation followed by a richer ranking model. Retrieval sets an upper bound on relevance after ranking, so measure candidate recall alongside end-to-end NDCG. The paper describes its deployment in 2016. [Publication](https://research.google/pubs/deep-neural-networks-for-youtube-recommendations/) |
| Hu, Koren and Volinsky, ICDM 2008 | Implicit ALS alternates regularized least squares over user and item factors. The objective is `Σᵤᵢ cᵤᵢ(pᵤᵢ − xᵤᵀyᵢ)² + λ(‖X‖² + ‖Y‖²)`, where `p` marks a positive signal and `c` controls confidence. Low-confidence zeros serve as an optimization convention. Report separately any outcomes with known exposure. [Author manuscript](https://spaces-cdn.owlstown.com/blobs/iny6erd47p1pybgoslfal4yzh8b7) |
| Rendle et al., UAI 2009 | BPR optimizes pairwise preferences through `−log σ(s(u,i) − s(u,j))` plus regularization. Compare pairs built from positive versus exposed outcomes and pairs using sampled unobserved items. Preserve their provenance and sample only from eligible items. [Author preprint](https://arxiv.org/abs/1205.2618) |
| Yi et al., RecSys 2019 | Two towers learn independently computable query and item vectors and score a pair with a dot product. In-batch softmax reduces scoring cost but samples training items according to their batch frequency. Compare uniform, in-batch and popularity-aware negatives. Mask duplicate positives using information available at the query time. A cosine variant normalizes both vectors first. [Publication](https://research.google/pubs/sampling-bias-corrected-neural-modeling-for-large-corpus-item-recommendations/) |
| Kang and McAuley, ICDM 2018 | SASRec uses causal self-attention to model which preceding items matter for next-item prediction. Mean-pooled histories give the initial two-tower implementation a simpler reference. Investigate sequence models after profiling their latency and checking how Pure's truncated histories affect the task. [Author preprint](https://arxiv.org/abs/1808.09781) |
| Malkov and Yashunin, IEEE TPAMI, and Johnson, Douze and Jégou, IEEE Transactions on Big Data | HNSW traverses a hierarchy of proximity graphs. Search effort trades visited nodes for recall. FAISS provides the exact-search reference and indexed search infrastructure. Test both at Pure's catalogue size and measure recall after applying identical eligibility rules. [HNSW](https://arxiv.org/abs/1603.09320) · [FAISS](https://arxiv.org/abs/1702.08734) |

The M2 collaborative baseline computes item–item cosine similarity over a sparse binary user–item matrix of training positives and scores candidates against a user's prior items. It is compared with global positive counts and decayed counts `Σ exp(−ln(2) · age / half_life)`. Exposure frequency can drive all three signals, so the experiment reports standard and randomized relevance separately. [Validation protocol](docs/decisions/0002-matched-baseline-validation.md).

The ALS implementation uses a Gram matrix for the unit-confidence background and adds sparse confidence corrections for positives. BPR uses the gradient of the pairwise logistic loss for each sampled triple. Its exposed and unobserved arms test how the source and availability of negative evidence affect matched catalogue recovery. [Factorization and sampling decisions](docs/decisions/0003-implicit-feedback-factorization.md).

The two-tower implementation separates query and item encoders, then scores their dot product or cosine similarity. The masked softmax compares a positive with valid alternatives, while the BPR loss averages pairwise logistic terms. The in-batch arm uses popularity as implicitly induced by positive batches. The explicit popularity arm instead samples from the strictly prior exposure stream. Neither arm applies a sampling-probability correction in M4. [Two-tower decisions](docs/decisions/0004-two-tower-retrieval.md).

M5 measures HNSW candidate fidelity as the fraction of exact top-k neighbors it recovers. Cosine search uses normalized vectors and the same inner-product metric in both FAISS indexes. Catalogue size, candidate count, batch size, and filter selectivity influence the cost of this comparison. [FAISS index choices](https://github.com/facebookresearch/faiss/wiki/Faiss-indexes) · [Measured comparison](docs/learning/kuairand-faiss-results.md).

## Ranking and adaptive computation

| Work | Foundation and project implication |
| --- | --- |
| Burges, MSR technical report 2010, and Ke et al., NeurIPS 2017 | LambdaRank scales pairwise gradients by the change in a ranking metric under a swap. LambdaMART uses gradient-boosted trees to fit these gradients. LightGBM supplies the implementation. Compare with pointwise binary cross-entropy on the same exposure-labelled examples, and define query groups before training. [LambdaMART](https://www.microsoft.com/en-us/research/publication/from-ranknet-to-lambdarank-to-lambdamart-an-overview/) · [LightGBM](https://papers.neurips.cc/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html) |
| Carbonell and Goldstein, SIGIR 1998 | Maximal Marginal Relevance selects the next item by maximizing `λ relevance(i) − (1 − λ) maxⱼ∈S similarity(i,j)` for selected set `S`. Calibrate score scales before changing `λ`, and measure NDCG, coverage and intra-list diversity on the same lists. [Author manuscript](https://www.cs.cmu.edu/afs/cs/Web/People/jgc/publication/MMR_DiversityBased_Reranking_SIGIR_1998.pdf) |
| Huang et al., ICLR 2018 | MSDNet uses early exits and allocates more inference to harder inputs under a compute budget. The analogous experiment here is to cap work by request budget and use measured ambiguity to allocate remaining headroom. The paper studies image classification. [Author preprint](https://arxiv.org/abs/1703.09844) |
| CascadeRec and MARS, 2026 preprints | These recent systems describe adaptive, request-dependent work in recommendation cascades. They use different models, workloads and environments from this project. The deployment and performance reports are authors' claims and have had no independent verification in this review. [CascadeRec](https://arxiv.org/abs/2611.08566) · [MARS](https://arxiv.org/abs/2611.24006) |

M6 contrasts binary cross-entropy with NDCG-weighted within-window pair gradients on identical observed outcomes. The early retriever sets which exposures can enter either objective. Conditional NDCG can rise even when that retrieval step captures only a fraction of the logged positives, so report both quantities. [Exposure-supported comparison](docs/learning/kuairand-ranking-results.md).

M7 estimates intra-list diversity from pairwise distances in the frozen item embedding space. Its popularity control uses smoothed exposure self-information, a proxy for how rarely an indexed item appeared in the standard training history. Those measurements complement NDCG on the same supported windows. [Novelty and diversity metrics](https://castells.github.io/papers/recsys2011.pdf) · [Project protocol](docs/decisions/0007-bounded-diversity-reranking.md).

M8 uses staged rules for request difficulty and remaining time. An observed retrieval score gap can lower the rank width, and calibrated stage costs constrain what work starts next. Evaluate the final list against all eligible logged positives in each paired window and measure whole-request latency alongside stage estimates. [Request-budget protocol](docs/decisions/0008-staged-budget-controller.md).

## Exposure and evaluation

- KuaiRand's intervention replaces selected logged feed positions with randomly chosen items from a defined pool. Pure retains events for pool items and supplies incomplete histories. Its `is_click` field includes valid plays for one UI. Treat results as conditional on the documented population, surfaces and pool. [Dataset paper](https://arxiv.org/abs/2208.08696) · [Official schema](https://github.com/chongminggao/KuaiRand)
- Schnabel et al. model recommendations as treatments. Inverse propensity weighting uses terms such as `observed_loss / exposure_probability` under support, correctly specified propensities and the relevant identification assumptions. Near-zero support can make estimates unstable. Start with descriptive performance on randomized logged exposures and record the applicable population and support. [ICML 2016](https://proceedings.mlr.press/v48/schnabel16.html)
- Li et al. use replay for contextual bandits with randomized logging, accepting events where a target policy matches the logged action. Verify action space, assignment and context semantics before replay. A single randomized position cannot identify the value of an arbitrary top-k slate. [WWW 2011](https://arxiv.org/abs/1003.5956)
- Krichene and Rendle show that sampled ranking metrics can disagree with their full-catalogue counterparts. Report protocols separately and freeze sampled candidates, eligibility, and seeds across models. [KDD 2020](https://arxiv.org/abs/1912.02263)

The offline study keeps catalogue recovery, logged mixed windows and sampled candidate ordering separate because their candidate pools and label support differ. Paired user resampling preserves windows from the same person when estimating quality differences. Latency resampling uses whole serial trials. [Offline study protocol](docs/decisions/0009-frozen-offline-study.md).

M10 measures the gap between controller estimates, inference latency and client-observed service latency. The loopback load sweep varies client concurrency, arrival shape and deadline on matched validation request keys. Admission rejections count toward missed deadlines. [Load methodology](docs/decisions/0010-http-serving-and-load.md).

The measured answers and their remaining limits are summarized in the [portfolio report](docs/portfolio/REPORT.md).

## Testable questions

1. Under a shared request replay and the same p95 latency cap, does adaptive computation improve NDCG@10 relative to the strongest feasible fixed policy?
2. At matched recommendation quality, does adaptation reduce p95 latency or raise SLO attainment after counting the controller and any retrieval already performed?
3. Do effects vary by user history length, catalogue eligibility, exposure regime, or load? Does the policy degrade any of the predeclared cohorts?
4. On Pure's catalogue, when does HNSW save wall-clock time over exact FAISS search at comparable candidate recall?

The linked titles and initial method descriptions were checked against publisher pages or author manuscripts. Experimental claims from the literature have not been replicated here. The IEEE and ACM pages for implicit ALS and MMR had limited access during the review. The linked author copies were available.
