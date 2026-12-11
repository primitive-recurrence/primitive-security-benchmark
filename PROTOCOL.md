# Primitive security benchmark v1

Frozen protocol for a single evaluation of an offline, numeric-feature detector. Each row receives a risk score. Average precision (AP) for the adverse class is the primary endpoint. Higher is better. This panel measures ranking on historical records. It cannot establish isolation, incident-response performance or universal leadership.

| Task | Source and positive class | Split |
| --- | --- | --- |
| Payment-card fraud | [Worldline and ULB via TensorFlow](https://www.tensorflow.org/tutorials/structured_data/imbalanced_data), Class 1 | First 60% of elapsed time to fit, next 20% to validate, final 20% to test. Time excluded from features. First occurrence retained for each exact feature vector across the timeline. |
| Website phishing | [UCI Phishing Websites](https://archive.ics.uci.edu/dataset/327/phishing+websites), Result -1 | Group by SHA-256 of canonical features. First eight digest bytes modulo 100 assign 0–59 to fit, 60–79 to validation and 80–99 to test. |
| Email spam | [UCI Spambase](https://archive.ics.uci.edu/dataset/94/spambase), class 1 | Same feature-group split. Identical vectors, including conflicting labels, stay in the same partition. |

All arms receive identical labeled rows and fields within each task. For fraud, keep all training positives and a seeded (417) uniform sample of up to 20,000 training negatives. Validation and test preserve the retained population prevalence. Static datasets lack entity and collection-time keys. Exact feature grouping cannot establish sender-, site- or campaign-level independence. Card identities are unavailable and the card data spans only two days.

The Primitive candidate learns numerical predicate trees from the fit partition. Compare a native signal graph with and without seeded Arnold cat-map feature pairs. Choose graph and number of trees (32, 64 or 96) by validation AP, using the simpler candidate on ties. Freeze its serialized node graph before comparing test scores. No external pretrained model is used in candidate fitting or inference.

Independent benchmark opponents are standardized logistic regression (C 0.1 or 1), random forest and extra trees (160 trees, minimum leaf size 1 or 3), and histogram gradient boosting (150 iterations, 15 or 31 leaves). Select each family's configuration by validation AP. Report every family's test AP plus prevalence, ROC AUC, confusion counts and precision/recall at a threshold chosen to maximize validation F1. Primary wins require beating all four matched opponents on test AP. Secondary measures cannot substitute for that criterion.

For uncertainty, use 500 paired bootstrap replicates for the AP difference against the strongest observed test opponent. Resample exact-feature groups on static tasks and contiguous 15-minute time blocks on fraud. Report percentile 95% intervals, conditional on fitted models and observed opponent selection. These exploratory intervals are neither simultaneous comparisons nor a global leaderboard certificate. No iterative tuning on the released holdout. Preserve losing runs. New claims following test inspection require fresh untouched data.

The public files comprise the protocol, dataset fingerprints, baseline and scoring code, row-level prediction receipts identified by original row number, and aggregate scores. Source archives, raw features, production events and private model internals stay outside this repository.
