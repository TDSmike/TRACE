"""Evaluate a frozen checkpoint on its held-out records or an explicit external set."""

import argparse
import json
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from failure_detector import checkpoint
from failure_detector.config import load_config
from failure_detector.data import load_dataset, suite_of
from failure_detector.detector import resolve_rule
from failure_detector.metrics import score_rollouts
from failure_detector.protocol import evaluate


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config")
    ap.add_argument("--results")
    ap.add_argument(
        "--split", choices=("seen_val", "unseen_test", "external"), default="unseen_test"
    )
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_intermixed_args(argv)
    cfg = load_config(args.config, args.overrides)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ck = checkpoint.load(cfg.paths.checkpoint, device)
    meta = ck["meta"] or {}
    suite = cfg.data.suite_filter or meta.get("suite")
    rule = resolve_rule(ck["suite_rules"], suite)
    layer = meta.get("layer", cfg.data.layer)
    if layer != cfg.data.layer:
        ap.error(f"Checkpoint requires data.layer={layer}")
    rows = load_dataset(cfg.paths.data_root, crop=ck["crop"], cache=cfg.data.cache, verbose=False)
    by_name = {
        s["name"]: s
        for s in rows
        if suite_of(s["name"]) == suite and s["name"].startswith(f"attn_l{layer}_")
    }
    splits = meta.get("splits", {})
    if args.split == "external":
        if set(by_name).intersection(splits.get("train", []) + splits.get("seen_val", [])):
            ap.error("External set overlaps known training or calibration filenames")
        seqs = list(by_name.values())
    else:
        names = splits.get(args.split)
        if not names:
            ap.error("No saved split. For independent data supply --split external.")
        missing = set(names) - by_name.keys()
        if missing:
            ap.error(f"Missing {len(missing)} records from the frozen {args.split} split")
        seqs = [by_name[name] for name in names]
    if not seqs:
        ap.error("No matching data")
    data = score_rollouts(ck["model"], seqs, (ck["map_mu"], ck["map_sd"]), device)
    stats = evaluate(data, rule)
    print(f"{args.split} n={stats['n']} AUC={stats['auc']} bACC={stats['bacc']} TWA={stats['twa']}")
    payload = {"split": args.split, "suite": suite, "rule": rule, "metrics": stats}
    if args.results:
        Path(args.results).write_text(json.dumps(payload, indent=2, allow_nan=False))
    return payload


if __name__ == "__main__":
    main()
