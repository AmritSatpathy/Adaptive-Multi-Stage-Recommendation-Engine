# Matched validation for the retrieval baselines

## Candidate and query construction

Construct one query per user and UTC+08:00 day with any validation exposure, separately for the standard and randomized logs. The request time is the start of that day or the validation boundary if later. Its catalogue consists of raw IDs with a standard exposure strictly before the request. Earlier standard validation timestamps and IDs can admit an item to the catalogue. Earlier validation feedback stays out of the fit and user profile. Items previously exposed to the query user remain eligible for repeat recommendation.

Build relevance from distinct items with a resolved positive label for that user on the same day. Keep repeated same-label exposure records once per `(time_ms, user_id, video_id, tab)`, and discard both label alternatives at conflicting keys. Keep the underlying exposure identity for eligibility and counts. Rows outside catalogue support and queries without any eligible positive are reported. Recall uses the number of eligible known positives. NDCG discounts each hit at rank `r` by `1/log₂(r+1)` and divides by the ideal DCG given the same positives and cutoff. Both metrics average over queries with an eligible positive. This design keeps unobserved items unknown while measuring recovery of observed positives.

## Training snapshot

Fit on standard training feedback dated strictly before the validation boundary minus a configurable gap. The default 60 minutes exceeds the largest sum of logged play, profile and comment durations in a full training row, 1,036,952 ms. KuaiRand-Pure supplies interaction times and engagement durations, with no separate per-outcome availability clock. The gap is an assumption about reporting delay. The released exposure time still controls catalogue admission and the training-exposed cohort.

| Model | Decision |
| --- | --- |
| Random | Uniform ranked sample of eligible item IDs without replacement. Seed with the experiment seed, raw user ID and request timestamp. |
| Popularity | Count resolved positive training exposure events for each item. |
| Decayed popularity | Weight each positive event by `2^(−age_days / half_life_days)` as of the validation boundary. The snapshot is fixed and advancing the reference time multiplies all scores by the same constant. |
| Item–item CF | Use binary user–item training positives. Divide pairwise distinct-user co-occurrence by the product of item-vector norms. Remove self-similarities, retain the strongest neighbors per source item, and average affinity across the user's distinct positive items. Use global popularity when a candidate has zero affinity. |

Use increasing raw item ID for deterministic score or neighbor ties. Items absent from training are eligible once observed in standard logs, with a zero baseline popularity prior and no CF neighbors. A user with no mature training positives gets the popularity ordering from CF.

## Interpretation

The user-day pools exposures across surfaces for a catalogue-recovery task. It provides a shared ranking target even though the release lacks real request slates. The standard regime reflects logged serving selection. The randomized regime measures recovery of known positives from the intervention pool and recorded contexts. The regimes have different coverage and positive counts, and neither measures online policy lift. The development user sample changes the collaborative graph and available catalogue, so use it for smoke tests only. M2 reports descriptive validation comparisons, with paired uncertainty and final test analysis planned for M9.
