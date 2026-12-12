"""Load per-episode attention .npz dumps into (map-sequence, progress-label, outcome) records.

npz schema (written by scripts/collect_data.py):
    attn:         [R, heads, H, H] fp16 (denoise-averaged)  or legacy [R, D, heads, H, H]
    replan_steps: [R]   env timestep at each replan
    total_steps:  scalar final rollout length
    success:      bool

Progress label: t / total_steps in [0, 1]. Episode filenames encode suite/task/episode/outcome,
e.g. ``attn_l12_libero_10_task3_ep15_s7_failure_<slug>.npz``.
"""

import glob
import os

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence


def task_of(name):
    """'attn_l12_libero_10_task8_ep15_...' -> 8"""
    try:
        return int(name.split("_task")[1].split("_")[0])
    except (IndexError, ValueError):
        return -1


def ep_of(name):
    """'..._task8_ep15_...' -> 15"""
    try:
        return int(name.split("_ep")[1].split("_")[0])
    except (IndexError, ValueError):
        return -1


def suite_of(name):
    """'attn_l<N>_libero_goal_task0_...' -> 'libero_goal'"""
    try:
        return name.split("_", 2)[2].split("_task")[0]
    except Exception:  # noqa: BLE001
        return "?"


def load_rollout(path, crop=80):
    """-> (maps [R, heads, c, c] fp16, progress [R] f32, success bool)."""
    z = np.load(path, allow_pickle=False)
    A = z["attn"].astype(np.float32)
    if A.ndim == 5:  # legacy dumps keep the denoise axis
        A = A.mean(axis=1)  # -> [R, heads, H, H]
    if crop and crop < A.shape[-1]:
        A = A[:, :, :crop, :crop]
    t = z["replan_steps"].astype(np.float64)
    total = float(z["total_steps"]) if "total_steps" in z.files else float(t[-1])
    progress = np.clip(t / max(total, 1.0), 0.0, 1.0).astype(np.float32)
    return A.astype(np.float16), progress, bool(z["success"])


def load_dataset(root, crop=80, success_only=False, cache=True, verbose=True):
    """Load every *.npz under root -> list of {name, maps, y, success}. Per-file preprocessing is
    cached next to the data (keyed on source mtime) so re-runs over large corpora are fast."""
    cache_dir = os.path.join(root, "_feat_cache")
    if cache:
        os.makedirs(cache_dir, exist_ok=True)
    tag = f".maps8_v{crop}"
    seqs = []
    for f in sorted(glob.glob(os.path.join(root, "*.npz"))):
        cpath = os.path.join(cache_dir, os.path.basename(f) + tag + ".npz")
        try:
            if cache and os.path.exists(cpath) and os.path.getmtime(cpath) >= os.path.getmtime(f):
                c = np.load(cpath)
                maps, prog, ok = c["maps"], c["y"], bool(c["success"])
            else:
                maps, prog, ok = load_rollout(f, crop=crop)
                if cache:
                    np.savez(cpath, maps=maps, y=prog, success=ok)
        except Exception as e:
            raise ValueError(f"Cannot read rollout {f}") from e
        if (
            maps.ndim != 4
            or maps.shape[-1] != maps.shape[-2]
            or not len(maps)
            or len(maps) != len(prog)
            or not np.isfinite(maps).all()
            or not np.isfinite(prog).all()
        ):
            raise ValueError(f"Invalid maps or timestamps in {f}")
        if success_only and not ok:
            continue
        seqs.append({"name": os.path.basename(f), "maps": maps, "y": prog, "success": ok})
    if verbose:
        print(
            f"loaded {len(seqs)} rollouts, maps[{seqs[0]['maps'].shape[1]},{crop},{crop}]"
            if seqs
            else "loaded 0 rollouts"
        )
    return seqs


def standardize_fit(seqs):
    """Per-head (channel) mean/std over all train frames & pixels -> ([C], [C])."""
    nch = seqs[0]["maps"].shape[1]
    s = np.zeros(nch, np.float64)
    ss = np.zeros(nch, np.float64)
    n = 0
    for seq in seqs:
        m = seq["maps"].astype(np.float32)  # [R, C, h, w]
        s += m.sum(axis=(0, 2, 3))
        ss += (m * m).sum(axis=(0, 2, 3))
        n += m.shape[0] * m.shape[2] * m.shape[3]
    mu = s / max(n, 1)
    var = np.clip(ss / max(n, 1) - mu * mu, 1e-12, None)
    return mu.astype(np.float32), (np.sqrt(var) + 1e-6).astype(np.float32)


def normalize(maps, stats):
    return (maps.astype(np.float32) - stats[0][None, :, None, None]) / stats[1][None, :, None, None]


def collate(batch, device, stats, early_w=0.0):
    """-> (Maps [B,T,C,h,w], Yp progress, Yf failure label, Msucc success mask, Wfail loss weight),
    all padded to the longest sequence; masks are 0 on padding."""
    ms = [torch.tensor(normalize(b["maps"], stats)) for b in batch]
    ys = [torch.tensor(b["y"]) for b in batch]
    lens = torch.tensor([len(x) for x in ms])
    Maps = pad_sequence(ms, batch_first=True)
    Yp = pad_sequence(ys, batch_first=True)
    T = Maps.shape[1]
    M = (torch.arange(T)[None, :] < lens[:, None]).float()
    yf = torch.tensor([0.0 if b["success"] else 1.0 for b in batch])
    Yf = yf[:, None] * torch.ones(T)[None, :]
    succ = (
        torch.tensor([1.0 if b["success"] else 0.0 for b in batch])[:, None]
        * torch.ones(T)[None, :]
    )
    W = torch.ones(len(batch), T)
    if early_w > 0:  # up-weight early frames of failures
        frac = torch.arange(T)[None, :] / (lens[:, None].float() * 0.5).clamp(min=1)
        W = W + early_w * (1.0 - frac).clamp(min=0.0) * yf[:, None]
    return Maps.to(device), Yp.to(device), Yf.to(device), (M * succ).to(device), (M * W).to(device)
