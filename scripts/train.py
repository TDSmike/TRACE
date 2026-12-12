"""Train the failure detector under the seen/unseen task-split protocol.

    python scripts/train.py --config configs/default.yaml [group.key=value ...]

Splits LIBERO-10 rollouts into seen tasks (up to n_per_task training episodes each; the rest
become the seen validation set) and fully held-out unseen tasks. The best seen-val AUC
checkpoint is kept; the final report covers both evaluation sets.
"""

import argparse
import json
import math
import pathlib
import sys

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from failure_detector import checkpoint as ckpt
from failure_detector.config import load_config
from failure_detector.data import collate, load_dataset, standardize_fit, suite_of, task_of
from failure_detector.metrics import p_fail_sequence, progress_mae, score_rollouts
from failure_detector.protocol import auc, calibrate, evaluate
from failure_detector.model import FailureTransformer


def partition(seqs, seen_tasks, unseen_tasks):
    seen = [s for s in seqs if task_of(s["name"]) in seen_tasks]
    unseen = [s for s in seqs if task_of(s["name"]) in unseen_tasks]
    return seen, unseen


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("overrides", nargs="*", help="config overrides, e.g. training.epochs=5")
    args = ap.parse_args(argv)
    cfg = load_config(args.config, args.overrides)
    tc, mc, dc = cfg.training, cfg.model, cfg.data

    torch.manual_seed(tc.seed)
    np.random.seed(tc.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir = pathlib.Path(cfg.paths.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "detector.pt"

    unseen_tasks = set(tc.unseen_tasks)
    if not unseen_tasks or not unseen_tasks < set(range(10)):
        ap.error("training.unseen_tasks must be a non-empty subset of task ids 0..9")
    seen_tasks = set(range(10)) - unseen_tasks

    if min(tc.epochs, tc.batch_size, tc.eval_every, tc.n_per_task) < 1:
        ap.error("Training counts must be positive")
    seqs = load_dataset(cfg.paths.data_root, crop=dc.crop, cache=dc.cache, verbose=False)
    if dc.suite_filter:
        seqs = [s for s in seqs if suite_of(s["name"]) == dc.suite_filter]
    seqs = [s for s in seqs if s["name"].startswith(f"attn_l{dc.layer}_")]
    if not seqs:
        raise SystemExit(f"no usable rollouts found under {cfg.paths.data_root}")
    # data.crop is an upper bound: with a shorter action horizon the maps stay at their native
    # size, and that size is what evaluation/online inference must use
    eff_crop = seqs[0]["maps"].shape[-1]
    seen_all, unseen_all = partition(seqs, seen_tasks, unseen_tasks)

    rng = np.random.RandomState(tc.seed)
    tr, sv = [], []
    for t in sorted(seen_tasks):
        pool = [s for s in seen_all if task_of(s["name"]) == t]
        idx = rng.permutation(len(pool))
        n_train = min(tc.n_per_task, len(pool))
        tr.extend([pool[i] for i in idx[:n_train]])
        sv.extend([pool[i] for i in idx[n_train:]])
    print(
        f"train {len(tr)} (fail {sum(not s['success'] for s in tr)})  "
        f"seen-val {len(sv)} (fail {sum(not s['success'] for s in sv)})  "
        f"unseen {len(unseen_all)} (fail {sum(not s['success'] for s in unseen_all)})  "
        f"seen tasks {sorted(seen_tasks)} / unseen {sorted(unseen_tasks)}"
    )

    if not tr or not sv or not unseen_all:
        ap.error(
            "Empty train/seen-val/unseen split. Set training.n_per_task below the available "
            "rollout count per seen task. The Table 1 run used 100 per seen task."
        )
    if any(len({s["success"] for s in group}) < 2 for group in (tr, sv)):
        ap.error("Training and seen validation each require successes and failures")
    if len({suite_of(s["name"]) for s in seqs}) != 1:
        ap.error("Select one suite for Table 1 calibration")
    suite = suite_of(tr[0]["name"])
    splits = {
        key: [s["name"] for s in group]
        for key, group in (("train", tr), ("seen_val", sv), ("unseen_test", unseen_all))
    }
    stats = standardize_fit(tr)

    n_fr_fail = sum(len(s["y"]) for s in tr if not s["success"])
    n_fr_succ = sum(len(s["y"]) for s in tr if s["success"])
    pos_weight = torch.tensor(n_fr_succ / max(n_fr_fail, 1)).to(dev)

    arch = {
        "in_channels": mc.in_channels,
        "embed_dim": mc.embed_dim,
        "d_model": mc.d_model,
        "n_heads": mc.n_heads,
        "depth": mc.depth,
        "ffn": mc.ffn,
        "dropout": mc.dropout,
    }
    model = FailureTransformer(**arch).to(dev)
    print(
        f"params={sum(p.numel() for p in model.parameters()) / 1e3:.0f}k  "
        f"pos_weight={pos_weight.item():.1f}"
    )

    opt = torch.optim.AdamW(model.parameters(), lr=tc.lr, weight_decay=tc.weight_decay)
    bce = nn.BCEWithLogitsLoss(reduction="none", pos_weight=pos_weight)
    huber = nn.HuberLoss(delta=0.1, reduction="none")

    steps_per = max(1, math.ceil(len(tr) / tc.batch_size))
    total_steps = tc.epochs * steps_per

    def lr_at(step):  # linear warmup + cosine decay
        if step < tc.warmup_epochs * steps_per:
            return step / max(1, tc.warmup_epochs * steps_per)
        frac = (step - tc.warmup_epochs * steps_per) / max(
            1, total_steps - tc.warmup_epochs * steps_per
        )
        return 0.5 * (1 + math.cos(math.pi * frac))

    use_amp = dev == "cuda"
    best_auc, best_sd, best_ep, gstep = -1.0, None, 0, 0
    for ep in range(tc.epochs):
        model.train()
        order = np.random.permutation(len(tr))
        for i in range(0, len(tr), tc.batch_size):
            batch = [tr[j] for j in order[i : i + tc.batch_size]]
            Maps, Yp, Yf, Msucc, Wfail = collate(batch, dev, stats, early_w=tc.early_w)
            for g in opt.param_groups:
                g["lr"] = tc.lr * lr_at(gstep)
            opt.zero_grad()
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
                prog, logit = model(Maps)
            prog, logit = prog.float(), logit.float()
            l_fail = (bce(logit, Yf) * Wfail).sum() / Wfail.sum().clamp(min=1)
            l_prog = (huber(prog, Yp) * Msucc).sum() / Msucc.sum().clamp(min=1)
            if tc.mono > 0:  # progress must not decrease on successes
                dec = torch.relu(prog[:, :-1] - prog[:, 1:]) * Msucc[:, 1:]
                l_mono = dec.sum() / Msucc[:, 1:].sum().clamp(min=1)
            else:
                l_mono = 0.0
            loss = l_fail + tc.lam_progress * l_prog + tc.mono * l_mono
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            gstep += 1

        if (ep + 1) % tc.eval_every == 0 or ep == tc.epochs - 1:
            model.eval()
            pfs = {id(s): p_fail_sequence(model, s, stats, dev) for s in sv}
            a = auc([float(pfs[id(s)].max()) for s in sv], [0 if s["success"] else 1 for s in sv])
            if a > best_auc:
                best_auc, best_ep = a, ep + 1
                best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                meta = {
                    "best_auc": best_auc,
                    "best_epoch": best_ep,
                    "seen_tasks": sorted(seen_tasks),
                    "unseen_tasks": sorted(unseen_tasks),
                    "n_per_task": tc.n_per_task,
                    "train_count": len(tr),
                    "seed": tc.seed,
                }
            mae = progress_mae(model, [s for s in sv if s["success"]], stats, dev)
            print(
                f"  ep{ep + 1:3d}  seen-val failAUC={a:.3f}  progMAE={mae:.3f}  "
                f"(best={best_auc:.3f} @ep{best_ep})"
            )

    model.load_state_dict(best_sd)
    model.eval()
    print(f"\nbest failAUC (seen-val) = {best_auc:.4f} @epoch {best_ep}  -> {out_path}")

    validation = score_rollouts(model, sv, stats, dev)
    rule = calibrate(validation)
    meta.update(suite=suite, layer=dc.layer, splits=splits, protocol="table1_pi05_v1")
    ckpt.save(
        out_path, best_sd, arch, eff_crop, stats[0], stats[1], suite_rules={suite: rule}, meta=meta
    )
    print(f"Validation rule for {suite}: {rule}")
    results = {
        **meta,
        "rule": rule,
        "seen_val": evaluate(validation, rule),
        "unseen_test": evaluate(score_rollouts(model, unseen_all, stats, dev), rule),
    }
    for split in ("seen_val", "unseen_test"):
        print(split, results[split])
    (out_dir / "train_results.json").write_text(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
