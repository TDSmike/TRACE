"""NumPy implementation of Table 1, pi0.5, LIBERO-10 (Appendix A).

An episode is one observation. Time is the zero-based replan index divided
by the last replan index, matching the archived Table 1 calculation.
"""

from dataclasses import dataclass
import numpy as np


def auc(scores, labels):
    """Mann-Whitney AUC with half credit for ties."""
    x = np.asarray(scores, float)
    y = np.asarray(labels, bool)
    pos, neg = x[y], np.sort(x[~y])
    if not len(pos) or not len(neg):
        return None
    ranks = np.searchsorted(neg, pos, "left") + np.searchsorted(neg, pos, "right")
    return float(ranks.mean() / (2 * len(neg)))


@dataclass(frozen=True)
class Episodes:
    scores: np.ndarray
    lengths: np.ndarray
    failure: np.ndarray

    @classmethod
    def build(cls, sequences, labels):
        lengths = np.array([len(x) for x in sequences], dtype=int)
        labels = np.asarray(labels)
        if not lengths.size or min(lengths) < 1 or labels.shape != lengths.shape:
            raise ValueError("Need one label per nonempty score sequence")
        if not np.isin(labels, (0, 1)).all():
            raise ValueError("Use failure=1 and success=0")
        scores = np.zeros((len(lengths), max(lengths)))
        for i, seq in enumerate(sequences):
            scores[i, : lengths[i]] = seq
        if not np.isfinite(scores).all() or scores.min() < 0 or scores.max() > 1:
            raise ValueError("Failure probabilities must be finite and in [0, 1]")
        return cls(scores, lengths, labels.astype(bool))


def _smooth(data, alpha):
    smooth = data.scores.copy()
    for i in range(1, smooth.shape[1]):
        smooth[:, i] = alpha * data.scores[:, i] + (1 - alpha) * smooth[:, i - 1]
    smooth[np.arange(smooth.shape[1]) >= data.lengths[:, None]] = -np.inf
    return smooth


def _confirmed(smooth, k):
    # The last k scores must all exceed the threshold. End padding cannot fire.
    if k > smooth.shape[1]:
        return np.full((len(smooth), 1), -np.inf)
    return np.lib.stride_tricks.sliding_window_view(smooth, k, axis=1).min(axis=-1)


def _measures(data, confirmed, k, thr):
    above = confirmed > thr
    fired = above.any(axis=1)
    first = above.argmax(axis=1) + k - 1
    pos = data.failure
    tp, fp = int(fired[pos].sum()), int(fired[~pos].sum())
    fpr = float(fired[~pos].mean()) if (~pos).any() else None
    recall = float(fired[pos].mean()) if pos.any() else None
    bacc = twa = None
    if fpr is not None and recall is not None:
        bacc = (recall + 1 - fpr) / 2
        credit = fired * (1 - first / np.maximum(data.lengths - 1, 1))
        twa = float((credit[pos].mean() + 1 - fpr) / 2)
    return dict(
        bacc=bacc,
        twa=twa,
        fpr=fpr,
        recall=recall,
        tp=tp,
        fp=fp,
        tn=int((~pos).sum()) - fp,
        fn=int(pos.sum()) - tp,
    )


def calibrate(validation):
    """Maximize validation TWA with FPR <= 15%. Keep the first grid point on ties."""
    if np.unique(validation.failure).size != 2:
        raise ValueError("Seen validation requires both outcomes for calibration")
    best, rule = -1.0, None
    for k in range(1, 6):
        for alpha in (1.0, 0.7, 0.5, 0.3):
            confirmed = _confirmed(_smooth(validation, alpha), k)
            for m in range(300, 991, 5):
                thr = m / 1000
                r = _measures(validation, confirmed, k, thr)
                if r["fpr"] <= 0.15 and r["twa"] > best:
                    best = r["twa"]
                    rule = dict(thr=thr, k=k, alpha=alpha, gate=0.0)
    if rule is None:
        raise ValueError("No validation rule satisfies the Table 1 FPR cap")
    return rule


def evaluate(data, rule):
    """Apply one frozen ungated rule, with no access to the calibration search."""
    k, alpha, thr = rule["k"], rule["alpha"], rule["thr"]
    if rule.get("gate") or not (isinstance(k, int) and k >= 1 and 0 < alpha <= 1 and 0 <= thr <= 1):
        raise ValueError("Expected an ungated rule with valid k, alpha and thr")
    confirmed = _confirmed(_smooth(data, alpha), k)
    return dict(
        n=len(data.failure),
        n_fail=int(data.failure.sum()),
        auc=auc(data.scores.max(axis=1), data.failure),
        **_measures(data, confirmed, k, thr),
    )
