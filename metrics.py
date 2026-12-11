"""Scoring and clustered paired resampling for frozen test predictions."""
import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score


def threshold(y, scores):
    p, r, cut = precision_recall_curve(y, scores)
    f = 2*p[:-1]*r[:-1] / np.maximum(1e-15, p[:-1]+r[:-1])
    return float(cut[np.argmax(f)])


def metrics(y, scores, cut):
    yes = scores >= cut
    tp = int(np.sum(yes & (y == 1)))
    fp = int(np.sum(yes & (y == 0)))
    fn = int(np.sum(~yes & (y == 1)))
    return dict(ap=float(average_precision_score(y, scores)), auc=float(roc_auc_score(y, scores)),
                threshold=cut, tp=tp, fp=fp, fn=fn, tn=int(len(y)-tp-fp-fn),
                precision=tp/max(1,tp+fp), recall=tp/max(1,tp+fn))


def interval(y, candidate, opponent, groups):
    rng = np.random.default_rng(417)
    _, idx = np.unique(groups, return_inverse=True)
    count = int(idx.max()+1)
    deltas = []
    for _ in range(500):
        weights = np.bincount(rng.integers(count, size=count), minlength=count)[idx]
        if weights[y == 1].sum() and weights[y == 0].sum():
            a, b = [average_precision_score(y, s, sample_weight=weights) for s in (candidate, opponent)]
            deltas.append(float(a-b))
    return np.percentile(deltas, [2.5, 97.5]).tolist()
