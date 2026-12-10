# Point-in-time features for KuaiRand-Pure

## Decision

Use `time_ms` as the ordering clock. Starter cutoffs are April 22 and May 1, 2022 at midnight UTC+08:00, with train before the first cutoff, validation between the cutoffs, and test starting at the second cutoff. Keep ties together at both boundaries. Use a hash of raw user ID and seed for development sampling across the two exposure regimes, then apply the same cutoff rules.

Retain the known release columns and set `label` from the configured binary outcome. The default `is_click` represents the published mixed click/valid-play label. Remove exact duplicate log rows within each regime after combining the two standard files. For history counts, treat rows sharing `(time_ms, user_id, video_id, tab)` as one exposure even if outcome fields differ. Without a stable event identifier, log variants with conflicting outcomes require a separate resolution policy before supervised training.

Fit sorted user and item ID vocabularies on standard training exposures. Indices start at one and zero encodes an ID missing from training. Use raw IDs for temporal joins so unrelated cold IDs retain distinct state. Encoded indices are categorical lookup keys. Use `*_has_history` to distinguish no prior observed exposure from an ID outside training vocabulary.

Online features use standard exposures strictly earlier than the scored event time, including earlier held-out standard exposure identities for rolling-history replay. Held-out feedback and random exposure rows do not update these histories. At a time tie, all events see the same strictly earlier history for their respective keys. The pipeline outputs exposure counts, `log1p` counts, and `log1p` elapsed hours since the last exposure with a presence flag. This fixed transformation requires no fit window. A missing history produces zero features and a false flag.

Video age uses the basic metadata upload date when it precedes the request's UTC+08:00 date. A same-day, future, missing or unparseable upload date produces zero age and a false flag. The date is a coarse publication proxy. The age assumption requires the source's date to describe initial publication.

Profile raw user snapshots and basic item metadata, but exclude undated user features and mutable item fields from model inputs. Exclude the released video statistics table, whose month-aggregated exposure and engagement counts have no per-row as-of cutoff. Current-row engagements, tab and raw calendar fields remain diagnostic or label data and are outside the feature allowlist. [Official data dictionary](https://github.com/chongminggao/KuaiRand#data-descriptions).

## Consequences

The strict exposure joins and explicit feature allowlist support leakage regression tests. Freezing histories at the training boundary would define a different evaluation protocol. Point-in-time behavior features using feedback require a defensible outcome availability time and will need a separate decision. Pure truncates the original sequence, which limits both history coverage and offline policy evaluation. [KuaiRand-Pure guidance](https://github.com/chongminggao/KuaiRand#which-version-should-i-use).
