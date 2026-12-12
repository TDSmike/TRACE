"""Paper S(layer), with explicit rank tie handling and a legacy-reproduction mode."""

import numpy as np


def ranks(x, policy="average"):
    x = np.asarray(x, float)
    if policy == "historical":
        return np.argsort(np.argsort(x)).astype(float)
    assert policy == "average"
    order = np.argsort(x, kind="stable")
    out = np.empty(len(x), float)
    i = 0
    while i < len(x):
        j = i + 1
        while j < len(x) and x[order[j]] == x[order[i]]:
            j += 1
        out[order[i:j]] = (i + j - 1) / 2
        i = j
    return out


def spearman(a, b, policy="average"):
    ra = ranks(a, policy)
    rb = ranks(b, policy)
    ra -= ra.mean()
    rb -= rb.mean()
    d = np.sqrt(np.dot(ra, ra) * np.dot(rb, rb))
    return float(np.dot(ra, rb) / d) if d > 0 else 0.0


def trajectory_score(row, col, rank_policy="average"):
    row = np.asarray(row)
    col = np.asarray(col)
    assert (
        len(row) == len(col) and len(row) > 0 and np.isfinite(row).all() and np.isfinite(col).all()
    )
    t = np.arange(len(row))
    mono = -(spearman(row, t, rank_policy) + spearman(col, t, rank_policy)) / 2
    k = max(1, len(row) // 5)
    disp = -((row[-k:].mean() - row[:k].mean()) + (col[-k:].mean() - col[:k].mean())) / 2
    return dict(
        mono=float(mono), disp=float(disp), score=float(np.sqrt(max(mono, 0) * max(disp, 0)))
    )


def trajectories(A):
    """A: [R, H, H] head-mean attention blocks -> (com_row, com_col, blk_row, blk_col), each [R]."""
    from layer_features import STATIC_FEATURE_NAMES, heatmap_features

    IDX = {n: i for i, n in enumerate(STATIC_FEATURE_NAMES)}
    PEAKS = [(IDX[f"peak{k}_row"], IDX[f"peak{k}_col"], IDX[f"peak{k}_w"]) for k in range(3)]
    cr, cc, br, bc = [], [], [], []
    for r in range(A.shape[0]):
        f = heatmap_features(A[r])
        cr.append(f[IDX["row_com"]])
        cc.append(f[IDX["col_com"]])
        w = np.array([max(float(f[iw]), 0.0) for _, _, iw in PEAKS])
        if w.sum() > 1e-8:
            br.append(sum(float(f[ir]) * wk for (ir, _, _), wk in zip(PEAKS, w)) / w.sum())
            bc.append(sum(float(f[ic]) * wk for (_, ic, _), wk in zip(PEAKS, w)) / w.sum())
        else:  # no peaks found -- fall back to the center of mass
            br.append(f[IDX["row_com"]])
            bc.append(f[IDX["col_com"]])
    return (np.asarray(cr), np.asarray(cc), np.asarray(br), np.asarray(bc))
