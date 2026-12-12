"""End-to-end smoke test on synthetic data: collect-format npz -> train -> checkpoint ->
offline eval -> online-style detector loop. CPU, tiny model, a few seconds."""

import json
import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "scripts"))

from failure_detector import checkpoint as ckpt
from failure_detector.detector import Detector

H, HEADS, CROP = 20, 8, 16


def _write_synthetic(root: pathlib.Path, n_per_task=2, T=8, seed=0):
    """Failure episodes get a brighter upper-left block so the tiny model can separate them."""
    rng = np.random.default_rng(seed)
    for task in range(10):
        for ep in range(n_per_task):
            fail = (task + ep) % 2 == 1
            attn = rng.uniform(0.0, 0.1, size=(T, HEADS, H, H)).astype(np.float32)
            if fail:
                attn[:, :, :6, :6] += 0.5
            name = (
                f"attn_l12_libero_10_task{task}_ep{ep}_s7_"
                f"{'failure' if fail else 'success'}_demo.npz"
            )
            np.savez(
                root / name,
                attn=attn.astype(np.float16),
                replan_steps=np.arange(T) * 5 + 10,
                total_steps=T * 5 + 10,
                success=not fail,
            )


OVERRIDES = [
    "model.embed_dim=24",
    "model.d_model=32",
    "model.n_heads=2",
    "model.depth=2",
    "model.ffn=48",
    "model.dropout=0.1",
    "data.crop=16",
    "data.cache=false",
    "training.epochs=2",
    "training.warmup_epochs=1",
    "training.eval_every=1",
    "training.n_per_task=1",
    "training.batch_size=4",
]


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    root = tmp_path_factory.mktemp("data")
    out = tmp_path_factory.mktemp("out")
    _write_synthetic(root)

    import train

    train.main(
        [
            "--config",
            str(pathlib.Path(__file__).resolve().parent.parent / "configs/default.yaml"),
            f"paths.data_root={root}",
            f"paths.output_dir={out}",
            *OVERRIDES,
        ]
    )
    return root, out


def test_train_writes_loadable_checkpoint(trained):
    root, out = trained
    path = out / "detector.pt"
    assert path.exists()
    ck = ckpt.load(path)  # strict load + eval mode
    assert ck["crop"] == 16 and ck["map_mu"].shape == (HEADS,)
    assert ck["meta"]["best_epoch"] >= 1
    assert "libero_10" in (ck["suite_rules"] or {})  # seen-val-selected firing rule
    assert (out / "train_results.json").exists()
    results = json.loads((out / "train_results.json").read_text())
    assert results["unseen_tasks"] == [0, 3, 9]


def test_eval_offline_runs(trained, capsys):
    root, out = trained
    import eval_offline

    eval_offline.main(
        [
            "--config",
            str(pathlib.Path(__file__).resolve().parent.parent / "configs/default.yaml"),
            f"paths.data_root={root}",
            f"paths.checkpoint={out / 'detector.pt'}",
            "data.cache=false",
            "--results",
            str(out / "eval.json"),
        ]
    )
    assert "AUC=" in capsys.readouterr().out
    assert (out / "eval.json").exists()


def test_detector_loop_on_synthetic_episode(trained):
    root, out = trained
    ck = ckpt.load(out / "detector.pt")
    det = Detector(
        ck["model"],
        ck["map_mu"],
        ck["map_sd"],
        ck["crop"],
        thr=0.5,
        k=2,
        alpha=1.0,
        device="cpu",
        cuda_graph=False,
    )
    rng = np.random.default_rng(1)
    fail_map = rng.uniform(0.0, 0.1, size=(HEADS, H, H)).astype(np.float32)
    fail_map[:, :6, :6] += 0.5
    fired = False
    for _ in range(6):
        out_d = det.observe(fail_map)
        assert set(out_d) == {"progress", "p_fail", "ewma"}
        fired = fired or det.fired()
    assert det.n_frames == 6
    assert isinstance(det.risk(fail_map), float)


def test_split_and_frozen_rule_roundtrip(trained):
    import eval_offline

    root, out = trained
    trained_results = json.loads((out / "train_results.json").read_text())
    splits = trained_results["splits"]
    assert [len(splits[key]) for key in ("train", "seen_val", "unseen_test")] == [7, 7, 6]
    assert len(set().union(*splits.values())) == 20
    for split in ("seen_val", "unseen_test"):
        args = [
            f"paths.data_root={root}",
            f"paths.checkpoint={out / 'detector.pt'}",
            "data.cache=false",
            "--split",
            split,
        ]
        replay = eval_offline.main(args)
        assert replay["rule"] == trained_results["rule"]
        assert replay["metrics"] == trained_results[split]
    with pytest.raises(SystemExit):
        eval_offline.main(args[:-1] + ["external"])


def test_empty_validation_is_rejected(tmp_path):
    import train

    _write_synthetic(tmp_path)
    with pytest.raises(SystemExit):
        train.main(
            [f"paths.data_root={tmp_path}", f"paths.output_dir={tmp_path}", "data.cache=false"]
        )
