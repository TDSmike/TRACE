"""Map one HxH action->action attention heatmap to a small fixed-length feature vector.

Design (see README.md): the progress signal in layer-12 attention is a low-order spatial
phenomenon -- the attention's center of mass slides toward the top-left corner and the total
action-on-action mass shrinks as the task completes. So we describe each heatmap with:

  * robust global moments   : mean (row/col CoM), spread (std), orientation (corr), entropy, mass
  * multi-center structure   : K fixed peaks  (cx, cy, weight, spread)  -- "weight=0" == absent peak
                               (peaks are sorted by weight so slot identity is stable for the LSTM)

Everything is normalized to be roughly in [0,1] / [-1,1] and scale-free in H, so the same
extractor works for any action horizon. Velocity (Delta-CoM) is added at the *sequence* level in
dataset.py, since it needs the previous frame.
"""

import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter

K_PEAKS = 3  # fixed number of "centers" -> fixed input dim; missing ones get weight 0


def _static_names():
    names = ["row_com", "col_com", "std_row", "std_col", "corr", "entropy", "block_mass"]
    for k in range(K_PEAKS):
        names += [f"peak{k}_row", f"peak{k}_col", f"peak{k}_w", f"peak{k}_spread"]
    return names


STATIC_FEATURE_NAMES = _static_names()
STATIC_DIM = len(STATIC_FEATURE_NAMES)  # 7 + 4*K_PEAKS


def heatmap_features(A, k_peaks=K_PEAKS, smooth=1.0, min_dist=8, win=5):
    """A: [H, H] non-negative attention block (rows=query action idx, cols=key action idx).

    Returns: 1D float32 vector of length STATIC_DIM.
    """
    A = np.asarray(A, dtype=np.float64)
    H = A.shape[0]
    tot = A.sum() + 1e-12
    P = A / tot  # 2D distribution over (query i, key j)
    ii = np.arange(H, dtype=np.float64)

    # --- global moments (robust core, no clustering needed) ---
    rmarg, cmarg = P.sum(1), P.sum(0)
    mi = float((ii * rmarg).sum())  # row center of mass (query axis, "up/down")
    mj = float((ii * cmarg).sum())  # col center of mass (key axis, "left/right")
    si = float(np.sqrt(max((ii * ii * rmarg).sum() - mi * mi, 0.0)))
    sj = float(np.sqrt(max((ii * ii * cmarg).sum() - mj * mj, 0.0)))
    II, JJ = np.meshgrid(ii, ii, indexing="ij")
    cov = float((P * (II - mi) * (JJ - mj)).sum())
    corr = cov / (si * sj + 1e-9)  # orientation / diagonal-ness in [-1, 1]
    nz = P[P > 0]
    entropy = float(-(nz * np.log(nz)).sum() / np.log(H * H))  # normalized spread in [0, 1]
    block_mass = float(tot / H)  # avg per-query action-on-action mass in [0, 1]

    feats = [mi / (H - 1), mj / (H - 1), si / (H - 1), sj / (H - 1), corr, entropy, block_mass]

    # --- multi-center peaks (deterministic: smooth -> local maxima -> NMS -> top-K by mass) ---
    Ps = gaussian_filter(P, sigma=smooth) if smooth > 0 else P
    is_max = (Ps == maximum_filter(Ps, size=3)) & (Ps > 0)
    cand = np.argwhere(is_max)
    vals = Ps[cand[:, 0], cand[:, 1]]
    chosen = []
    for idx in np.argsort(-vals):  # strongest first, greedy NMS
        r, c = cand[idx]
        if all((r - rc) ** 2 + (c - cc) ** 2 >= min_dist**2 for rc, cc in chosen):
            chosen.append((int(r), int(c)))
        if len(chosen) >= k_peaks:
            break

    peaks = []
    for r, c in chosen:
        r0, r1 = max(0, r - win), min(H, r + win + 1)
        c0, c1 = max(0, c - win), min(H, c + win + 1)
        sub = P[r0:r1, c0:c1]
        w = float(sub.sum())  # local mass held by this blob
        ssum = sub.sum() + 1e-12
        ri, ci = np.arange(r0, r1, dtype=np.float64), np.arange(c0, c1, dtype=np.float64)
        lmr = (sub.sum(1) * ri).sum() / ssum
        lmc = (sub.sum(0) * ci).sum() / ssum
        sp = float(
            np.sqrt(
                ((sub.sum(1) * (ri - lmr) ** 2).sum() + (sub.sum(0) * (ci - lmc) ** 2).sum()) / ssum
            )
        )
        peaks.append((w, r / (H - 1), c / (H - 1), sp / (H - 1)))
    peaks.sort(key=lambda p: -p[0])  # stable slot order: dominant blob first

    for k in range(k_peaks):
        if k < len(peaks):
            w, pr, pc, sp = peaks[k]
            feats += [pr, pc, w, sp]
        else:
            feats += [0.0, 0.0, 0.0, 0.0]  # absent peak -> weight 0

    return np.asarray(feats, dtype=np.float32)
