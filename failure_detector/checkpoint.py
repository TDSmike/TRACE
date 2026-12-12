"""Single home for the detector checkpoint schema.

Release schema (tensors and primitives only, loadable with ``torch.load(weights_only=True)``):
    state_dict   model weights
    arch         {in_channels, embed_dim, d_model, n_heads, depth, ffn, dropout}
    crop         map crop used at training time
    map_mu/map_sd  per-head normalization stats (tensors [C])
    suite_rules  optional {suite: {thr, k, alpha, gate}} calibrated firing rules
    meta         optional training metadata (best epoch/AUC, task split, ...)

``load`` also accepts the legacy research-checkpoint layout (cfg dict with ``heads``/``proj_dim``,
top-level ``embed_dim``/``hidden_in``) when it only contains safe tensor and primitive types.
"""

import numpy as np
import torch

from .model import FailureTransformer


def save(path, state_dict, arch, crop, map_mu, map_sd, suite_rules=None, meta=None):
    torch.save(
        {
            "state_dict": {k: v.detach().cpu() for k, v in state_dict.items()},
            "arch": dict(arch),
            "crop": int(crop),
            "map_mu": torch.as_tensor(np.asarray(map_mu, np.float32)),
            "map_sd": torch.as_tensor(np.asarray(map_sd, np.float32)),
            "suite_rules": suite_rules,
            "meta": meta,
        },
        path,
    )


def load(path, device="cpu"):
    """-> dict with keys: model (eval mode), arch, crop, map_mu, map_sd (numpy), suite_rules, meta."""
    ck = torch.load(path, map_location="cpu", weights_only=True)

    if "arch" in ck:
        arch = ck["arch"]
    else:  # legacy layout
        assert ck.get("hidden_in", 0) in (0, None), (
            "hidden-state fusion checkpoints are not supported"
        )
        cfg = ck["cfg"]
        arch = {
            "in_channels": 8,
            "embed_dim": ck["embed_dim"],
            "d_model": cfg["d_model"],
            "n_heads": cfg["heads"],
            "depth": cfg["depth"],
            "ffn": cfg["ffn"],
            "dropout": cfg["dropout"],
        }

    model = FailureTransformer(**arch).to(device)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return {
        "model": model,
        "arch": dict(arch),
        "crop": int(ck["crop"]),
        "map_mu": np.asarray(ck["map_mu"], np.float32),
        "map_sd": np.asarray(ck["map_sd"], np.float32),
        "suite_rules": ck.get("suite_rules"),
        "meta": ck.get("meta"),
    }
