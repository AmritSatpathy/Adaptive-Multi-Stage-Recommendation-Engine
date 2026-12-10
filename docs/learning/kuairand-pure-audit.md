# KuaiRand-Pure release audit

Downloaded the official Pure archive and matched its published MD5 `0820331067a3784d9691136f772b35a7`. Preparation records a SHA-256 and the inferred schema for each extracted input in its manifest. [Official release](https://zenodo.org/records/10439422).

## Observed source files

| Source | Rows | Columns | Observations |
| --- | ---: | ---: | --- |
| Standard April 8–21 | 1,141,112 | 19 | All integer log columns. 15,609 exact duplicate rows. |
| Standard April 22–May 8 | 295,497 | 19 | Same schema. 6,378 exact duplicate rows. |
| Random April 22–May 8 | 1,186,059 | 19 | Same schema. `is_rand=1` throughout. 10 exact duplicate rows. |
| User features | 27,285 | 31 | Unique user keys. `onehot_feat4` has 874 missing values, and `onehot_feat12` through `onehot_feat17` have 714 each. `is_live_streamer` has 21,127 values of `-124`. Treat the sentinel as unverified in the raw snapshot. |
| Basic video features | 7,583 | 12 | Unique video keys. `video_duration`, `music_type` and `tag` have 239, 203 and 96 missing values. All upload dates parsed. |
| Video statistics | 7,583 | 52 | Unique video keys. Month-averaged engagement and exposure statistics are excluded from the prepared features. |

The raw files are grouped by user rather than globally sorted. Converting `time_ms` to UTC+08:00 calendar dates disagreed with the raw `date` in 9,210 earlier-standard rows, 2,716 later-standard rows, and 8,627 random rows. Timestamp ordering yielded some training rows from the later standard file. The first timestamp in the archive is April 9 at 11:46:03.278 UTC+08:00. Use the timestamp cutoffs when reproducing M1 and keep the raw date for diagnostics. The dataset's `is_click` definition depends on UI. [Official field definitions](https://github.com/chongminggao/KuaiRand#data-descriptions).

The full bundle removed 21,987 exact standard duplicates and 10 random duplicates. After that removal, 1,486 standard rows share an observable exposure key with an earlier row. History counts collapse these keys without consulting target values. The outcomes remain available for inspection, with conflict handling deferred to supervised training. All logged IDs join to the corresponding snapshot table. The 186,878 retained training exposures with unavailable age occurred on the video's recorded upload date.

## Observed partitions

The validation and test boundaries were April 22 and May 1 at midnight UTC+08:00. Cold users and items in the table are counts of rows whose raw ID is outside the standard training vocabulary.

| Regime | Split | Full rows | Positive rate | Cold user rows | Cold item rows | Development rows |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Standard | Train | 1,125,689 | 46.73% | 0 | 0 | 22,079 |
| Standard | Validation | 158,284 | 45.17% | 3,220 | 21 | 3,093 |
| Standard | Test | 130,649 | 45.06% | 4,809 | 10 | 2,678 |
| Random | Train | 0 | — | 0 | 0 | 0 |
| Random | Validation | 401,054 | 16.77% | 6,709 | 2,315 | 8,997 |
| Random | Test | 784,995 | 18.05% | 24,207 | 4,579 | 16,608 |

The standard training set contains 26,211 distinct users and 7,538 distinct items. The development training set contains 552 users and 4,276 items. Exposure rates describe the retained partitions and combine surfaces and outcome semantics. A difference between exposure-regime rates cannot establish a policy effect.

## Execution

Both configurations completed using the documented commands with local temporary paths. The full bundle occupied 141,856,465 bytes and the development bundle 2,600,548 bytes. One full CPU preparation run took 47.36 s elapsed and 1,328,396 KiB peak process RSS on an AMD Ryzen 7 6800HS under WSL, with Python 3.12.3, NumPy 2.5.5 and pandas 3.1.2. [Preparation commands](../../README.md) · [Configurations](../../configs/).
