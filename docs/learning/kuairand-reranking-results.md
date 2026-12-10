# KuaiRand-Pure diversity re-ranking validation

The full and development runs use the corresponding saved M6 pointwise ranker and frozen early tower. Both use exact top-1,000 retrieval, a ranked prefix limit of 50, and the same seed-42 source artifacts as M6. The sweep has no additional sampling or training. Novelty arms use a weight of 0.20. The baseline reproduced M6 Recall and NDCG in both regimes at both cutoffs. [Protocol and metric definitions](../decisions/0007-bounded-diversity-reranking.md).

## Candidate support

| Run | Indexed items | Standard mixed windows | Randomized mixed windows |
| --- | ---: | ---: | ---: |
| Full | 6,842 | 3,558 | 3,891 |
| Development | 2,268 | 67 | 88 |

In full validation the average returned list length at k=10 was 2.74 on standard exposures and 3.40 on randomized exposures. The largest retrieved labeled group had 16 and 31 items, respectively. The default prefix limit therefore did not bind. The share of observed positives retrieved before re-ranking was 34.80% on standard and 15.69% on randomized exposures. These same supported windows and retrieved positives enter every arm. [Ranking support](kuairand-ranking-results.md).

## Full validation results

Each cell shows @3 / @10. Diversity is normalized mean pairwise cosine distance, coverage is the percent of indexed IDs returned at least once, and novelty is mean exposure self-information in bits.

### Standard exposures

| Arm | NDCG | Recall | Diversity | Catalogue coverage | Novelty bits |
| --- | ---: | ---: | ---: | ---: | ---: |
| Pointwise baseline | 0.807839 / 0.831668 | 0.944952 / 0.998990 | 0.080574 / 0.081212 | 22.17% / 23.19% | 11.00748 / 10.99623 |
| MMR 0.25 | 0.808777 / 0.832016 | 0.945749 / 0.999043 | 0.081395 / 0.081221 | 22.10% / 23.19% | 11.00385 / 10.99618 |
| MMR 0.50 | 0.808200 / 0.831888 | 0.945123 / 0.999018 | 0.080945 / 0.081214 | 22.16% / 23.19% | 11.00660 / 10.99627 |
| MMR 0.75 | 0.808404 / 0.831867 | 0.945402 / 0.998990 | 0.080739 / 0.081212 | 22.14% / 23.19% | 11.00795 / 10.99623 |
| MMR 0.90 | 0.808338 / 0.831800 | 0.945402 / 0.998990 | 0.080710 / 0.081212 | 22.16% / 23.19% | 11.00838 / 10.99623 |
| Novelty only | 0.807786 / 0.831203 | 0.945447 / 0.999018 | 0.080602 / 0.081214 | 22.20% / 23.19% | 11.01696 / 10.99627 |
| MMR 0.25 + novelty | 0.808382 / 0.831349 | 0.946449 / 0.999074 | 0.081484 / 0.081222 | 22.16% / 23.19% | 11.01185 / 10.99625 |
| MMR 0.50 + novelty | 0.807875 / 0.831242 | 0.945509 / 0.999018 | 0.080881 / 0.081214 | 22.20% / 23.19% | 11.01477 / 10.99627 |
| MMR 0.75 + novelty | 0.808460 / 0.831334 | 0.946241 / 0.999018 | 0.080704 / 0.081214 | 22.19% / 23.19% | 11.01641 / 10.99627 |
| MMR 0.90 + novelty | 0.808084 / 0.831240 | 0.945902 / 0.999018 | 0.080619 / 0.081214 | 22.20% / 23.19% | 11.01670 / 10.99627 |

### Randomized exposures

| Arm | NDCG | Recall | Diversity | Catalogue coverage | Novelty bits |
| --- | ---: | ---: | ---: | ---: | ---: |
| Pointwise baseline | 0.725052 / 0.774697 | 0.884767 / 0.998514 | 0.081788 / 0.082014 | 41.70% / 45.07% | 13.48616 / 13.57154 |
| MMR 0.25 | 0.724911 / 0.774249 | 0.885615 / 0.998471 | 0.083343 / 0.082031 | 41.57% / 45.07% | 13.48699 / 13.57178 |
| MMR 0.50 | 0.725230 / 0.774480 | 0.885602 / 0.998514 | 0.082395 / 0.082020 | 41.63% / 45.07% | 13.48894 / 13.57176 |
| MMR 0.75 | 0.724855 / 0.774477 | 0.884810 / 0.998514 | 0.081975 / 0.082020 | 41.70% / 45.07% | 13.48685 / 13.57176 |
| MMR 0.90 | 0.725003 / 0.774594 | 0.884853 / 0.998514 | 0.081884 / 0.082014 | 41.71% / 45.07% | 13.48611 / 13.57154 |
| Novelty only | 0.721667 / 0.772454 | 0.882512 / 0.998385 | 0.081860 / 0.082013 | 41.70% / 45.07% | 13.52365 / 13.57252 |
| MMR 0.25 + novelty | 0.722098 / 0.772403 | 0.883559 / 0.998449 | 0.083629 / 0.082038 | 41.63% / 45.07% | 13.52036 / 13.57281 |
| MMR 0.50 + novelty | 0.721539 / 0.772351 | 0.882323 / 0.998385 | 0.082524 / 0.082024 | 41.73% / 45.09% | 13.52197 / 13.57280 |
| MMR 0.75 + novelty | 0.721935 / 0.772376 | 0.883261 / 0.998514 | 0.082136 / 0.082020 | 41.71% / 45.07% | 13.52374 / 13.57258 |
| MMR 0.90 + novelty | 0.721598 / 0.772320 | 0.882704 / 0.998514 | 0.081905 / 0.082019 | 41.71% / 45.07% | 13.52395 / 13.57248 |

MMR at λ = 0.25 raised diversity@3 by 0.000821 on standard and 0.001555 on randomized validation, changing 6.49% and 11.08% of returned sequences. Its NDCG@3 rose by 0.000938 on standard validation and fell by 0.000141 on randomized validation. At k=10 the pointwise baseline covered 1,587 indexed items on standard exposures and 3,084 on randomized exposures. MMR alone left those counts unchanged. The best observed randomized coverage in this sweep was one additional item with MMR 0.50 and novelty.

Novelty alone increased novelty@3 from 11.00749 to 11.01696 bits on standard validation and from 13.48616 to 13.52365 bits on randomized validation. Randomized NDCG@3 fell from 0.725052 to 0.721667. In the smaller development run, MMR at λ = 0.25 changed 5.97% of standard top-three sequences and 12.50% of randomized ones. Its standard NDCG@3 moved from 0.752145 to 0.751863 and its randomized NDCG@3 stayed at 0.704335.

The measured changes are descriptive. The early retriever and logged-exposure support limit the eligible lists, and top-ten lists rarely require a choice about which items to include. The experiment does not establish effects on live recommendation slates, semantic category coverage, or serving latency. Paired uncertainty and final-test evaluation are reserved for M9.

## Reproduce

Use the M7 command with the corresponding prepared bundles and M6 artifact directories. The development rerun produced a byte-identical JSON report. [Commands](../../README.md).

| Local run | Report SHA-256 |
| --- | --- |
| `data/experiments/m7-full-reranking.json` | `ffe2999274a804f09c536f4fb4a89ced9f886c8f6628db67b25206acf4c484f0` |
| `data/experiments/m7-dev-reranking.json` | `1a1381cb26314fa4b0f71c1725fb2a4646785ea9de794d3ed0ffe667247fecb4` |
