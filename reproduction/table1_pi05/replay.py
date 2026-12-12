"""Reproduce the TRACE pi0.5 row of Table 1 using only NumPy and archived scores."""

import gzip
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
# Import the same NumPy module as train.py without importing the torch runtime.
sys.path.insert(0, str(ROOT.parents[1] / "failure_detector"))
from protocol import Episodes, calibrate, evaluate


def load(seed, split):
    with gzip.open(ROOT / "scores" / f"seed{seed}_{split}.json.gz", "rt") as f:
        rows = json.load(f)
    unseen = split == "test_unseen"
    if len(rows) != (315 if unseen else 223) or any(
        (r["task"] in {0, 3, 9}) != unseen for r in rows
    ):
        raise ValueError("Unexpected Table 1 split")
    return Episodes.build([r["scores"] for r in rows], [r["label"] for r in rows])


def main():
    results = []
    for seed in range(3):
        val = load(seed, "val_seen")
        rule = calibrate(val)
        test = load(seed, "test_unseen")
        metrics = [evaluate(part, rule) for part in (val, test)]
        results.append([[row[key] for key in ("auc", "bacc", "twa")] for row in metrics])
        print(f"seed={seed} rule={rule}", np.round(results[-1], 6))
    mean = np.mean(results, axis=0)
    print("Rows: seen validation, unseen test. Columns: AUC, bACC, TWA")
    print(mean)
    np.testing.assert_allclose(
        mean, [[0.990, 0.934, 0.699], [0.964, 0.864, 0.616]], atol=0.0005, rtol=0
    )


if __name__ == "__main__":
    main()
