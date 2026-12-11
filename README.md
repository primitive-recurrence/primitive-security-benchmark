# Primitive security detection benchmark

Primitive led one of three tasks on observed average precision (AP). All three paired 95% bootstrap intervals for its difference from the strongest measured opponent include zero. The [evaluation protocol](https://github.com/primitive-recurrence/primitive-security-benchmark/blob/dfd14be80b9072ef90fff1346134fa9ebc2e9060/PROTOCOL.md) was published before fitting and test evaluation.

| Historical task | Test rows (positive) | Primitive | Logistic | Random forest | Extra trees | Histogram boosting | Primitive minus best opponent, 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Card fraud | 70,695 (97) | **0.78746** | 0.73593 | 0.78093 | 0.78558 | 0.77618 | +0.00188 [−0.02404, +0.03191] |
| Website phishing | 2,330 (1,019) | 0.98823 | 0.97151 | 0.98681 | 0.98669 | **0.98897** | −0.00075 [−0.00284, +0.00125] |
| Email spam | 925 (383) | 0.97035 | 0.95550 | 0.97214 | **0.97929** | 0.96725 | −0.00894 [−0.02564, +0.00348] |

AP summarizes precision across the ranked list as recall increases. Each task uses a separately trained Primitive graph with the same candidate-building procedure. Training used the public fit rows and zero external model weights. Validation selected the seeded cat-map features for all three tasks, stopping at 64 trees for fraud and 96 trees for phishing and spam. Validation selection alone cannot establish the independent contribution of those features on future records.

## Verify every score

From this directory with Python 3.12, run:

```sh
python -m pip install -r requirements.txt
python verify.py
```

The verifier downloads the three numeric datasets into the local cache, verifies their SHA-256 hashes, reconstructs test row IDs, classes and bootstrap groups, and checks all 15 score series, operating-point confusion matrices and three paired intervals. The original source row ID is zero-based after the header, before filtering. Each compressed CSV contains only row IDs, labels, group IDs and classifier outputs.

The JSON receipts also contain the validation sweep, chosen thresholds, graph and prediction hashes, repeated inference counts, elapsed time and raw cumulative meter readings. Energy covers the host CPU package and discrete GPU board during batch inference on Windows, including concurrent and idle draw. Other components and wall input are unknown. Retraining each comparator uses the code in `baselines.py`. The full experiment accepts the private Primitive implementation explicitly:

```sh
python run.py --cache cache --detector /path/to/primitive-harness/src/security/radar.py --models fresh-models --out fresh-results
```

Public verification establishes what the deposited predictions scored. Retraining the Primitive candidate requires access to its private implementation. There was one collection, one chronological fraud holdout and one feature-group holdout per static corpus. No production telemetry or home-network identifiers are included. [Dataset sources and split definitions](PROTOCOL.md) · [Full receipts](results/)
