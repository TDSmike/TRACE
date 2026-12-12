"""Paper Section 5 and Appendix A. Only successful training runs may enter the screen."""

import argparse
import json
from pathlib import Path

import numpy as np

from paper_layer_score import trajectories, trajectory_score


def screen(root, names, rank_policy="average"):
    if not names or len(names) != len(set(names)):
        raise ValueError("Supply distinct training filenames")
    layers = None
    records = []
    for name in names:
        if Path(name).name != name:
            raise ValueError("Expected a filename relative to the attention directory")
        with np.load(root / name, allow_pickle=False) as z:
            if not bool(z["success"]):
                continue
            key = "attn_by_layer" if "attn_by_layer" in z else "screen_maps"
            maps = z[key].astype(np.float32)
            current = z["screen_layers"].tolist()
        if layers is None:
            layers = current
        if (
            not current
            or current != layers
            or len(set(current)) != len(current)
            or maps.ndim != 4
            or maps.shape[1] != len(layers)
            or maps.shape[2] != maps.shape[3]
            or maps.shape[2] < 2
            or not len(maps)
            or not np.isfinite(maps).all()
            or maps.min() < 0
        ):
            raise ValueError(f"Inconsistent screen layers or invalid maps in {name}")
        for i, layer in enumerate(layers):
            cr, cc, br, bc = trajectories(maps[:, i])
            com = trajectory_score(cr, cc, rank_policy)
            blocks = trajectory_score(br, bc, rank_policy)
            records.append(
                dict(
                    name=name,
                    layer=layer,
                    com=com,
                    blocks=blocks,
                    score=com["score"] + blocks["score"],
                )
            )
    if not records:
        raise ValueError("No successful training episodes")
    means = {
        layer: float(np.mean([r["score"] for r in records if r["layer"] == layer]))
        for layer in layers
    }
    return dict(
        rank_policy=rank_policy,
        mean_score=means,
        selected_layer=max(means, key=means.get),
        successful_episodes=len(records) // len(layers),
        records=records,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument(
        "--splits", required=True, type=Path, help="train_results.json or split JSON"
    )
    parser.add_argument("--rank-policy", choices=["average", "historical"], default="average")
    parser.add_argument("--out", type=Path, default=Path("layer_results.json"))
    args = parser.parse_args()
    manifest = json.loads(args.splits.read_text())
    splits = manifest.get("splits", manifest)
    names = splits["train"]
    for key, group in splits.items():
        if key != "train" and set(names).intersection(group):
            parser.error(f"Training filenames overlap {key}")
    result = screen(args.root, names, args.rank_policy)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False))
    print("Selected layer", result["selected_layer"], "mean S", result["mean_score"])


if __name__ == "__main__":
    main()
