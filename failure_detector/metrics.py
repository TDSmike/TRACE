"""Torch inference helpers shared by training and frozen-rule evaluation."""

import numpy as np
import torch

from .data import normalize
from .protocol import Episodes


def score_rollouts(model, seqs, stats, device):
    model.eval()
    return Episodes.build(
        [p_fail_sequence(model, seq, stats, device) for seq in seqs],
        [int(not seq["success"]) for seq in seqs],
    )


@torch.no_grad()
def p_fail_sequence(model, seq, stats, device):
    """Per-frame failure probability for one rollout -> [R] numpy."""
    maps = torch.tensor(normalize(seq["maps"], stats))[None].to(device)
    _, logit = model(maps)
    return torch.sigmoid(logit)[0].float().cpu().numpy()


@torch.no_grad()
def progress_mae(model, succ_seqs, stats, device):
    """MAE of the (monotone) progress head on success rollouts."""
    maes = []
    for s in succ_seqs:
        maps = torch.tensor(normalize(s["maps"], stats))[None].to(device)
        prog, _ = model(maps)
        p = np.maximum.accumulate(np.clip(prog[0].float().cpu().numpy(), 0, 1))
        maes.append(float(np.mean(np.abs(p - s["y"]))))
    return float(np.mean(maes)) if maes else float("nan")
