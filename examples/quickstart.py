"""Train a tiny CPU detector on synthetic maps and replay one held-out trial."""

import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from failure_detector import Detector, checkpoint


def make_data(folder):
    rng = np.random.default_rng(4)
    for task in range(10):
        for episode in range(4):
            fail = (episode + task) % 2 == 1
            maps = rng.uniform(0, 0.1, (10, 8, 16, 16))
            if fail:
                maps[2:, :, :6, :6] += 0.5
            outcome = "failure" if fail else "success"
            name = f"attn_l12_libero_10_task{task}_ep{episode}_s7_{outcome}_demo.npz"
            np.savez(
                folder / name,
                attn=maps.astype(np.float16),
                replan_steps=10 + 5 * np.arange(10),
                total_steps=60,
                success=not fail,
            )


def main():
    with TemporaryDirectory() as d:
        folder = Path(d)
        make_data(folder)
        common = [f"paths.data_root={folder}", "data.cache=false", "data.crop=16"]
        subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts/train.py"),
                *common,
                f"paths.output_dir={folder}",
                "model.d_model=32",
                "model.embed_dim=24",
                "model.n_heads=2",
                "model.depth=2",
                "model.ffn=48",
                "training.epochs=4",
                "training.warmup_epochs=1",
                "training.eval_every=2",
                "training.batch_size=4",
                "training.n_per_task=2",
            ],
            check=True,
        )
        path = folder / "detector.pt"
        subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts/eval_offline.py"),
                *common,
                f"paths.checkpoint={path}",
            ],
            check=True,
        )
        ck = checkpoint.load(path)
        detector = Detector(
            ck["model"],
            ck["map_mu"],
            ck["map_sd"],
            ck["crop"],
            **ck["suite_rules"]["libero_10"],
            device="cpu",
            cuda_graph=False,
        )
        print("Synthetic trial (unseen task 0)")
        with np.load(next(folder.glob("*task0_ep1_*.npz"))) as record:
            for i, attention in enumerate(record["attn"]):
                out = detector.observe(attention)
                print(f"replan {i:02d}   risk {out['p_fail']:.3f}   alarm {detector.fired()}")


if __name__ == "__main__":
    main()
