"""Numerical and data isolation checks for the paper protocol."""

import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from failure_detector.protocol import Episodes, auc, calibrate, evaluate

ROOT = Path(__file__).resolve().parents[1]


def test_table1_from_scores():
    text = subprocess.check_output(
        [sys.executable, str(ROOT / "reproduction/table1_pi05/replay.py")], text=True
    )
    for thr, k, alpha in ((0.865, 2, 1.0), (0.9, 2, 1.0), (0.94, 4, 0.7)):
        assert f"'thr': {thr}, 'k': {k}, 'alpha': {alpha}" in text


def test_ties_and_undefined_auc():
    assert auc([1.0, 1.0], [0, 1]) == 0.5
    assert auc([1.0, 1.0], [1, 0]) == 0.5
    assert auc([0.2], [1]) is None


def test_strict_confirmation_padding_and_misses():
    episodes = Episodes.build([[0.5, 0.9], [0.9], [0.9, 0.9, 0.1], [0.1, 0.1]], [0, 0, 1, 1])
    r = evaluate(episodes, dict(thr=0.5, k=2, alpha=1.0))
    assert (r["tp"], r["fp"], r["tn"], r["fn"]) == (1, 0, 2, 1)
    assert r["twa"] == 0.625
    assert evaluate(episodes, dict(thr=0.1, k=5, alpha=0.7))["tp"] == 0


def test_calibration_rejects_invalid_data():
    with pytest.raises(ValueError):
        calibrate(Episodes.build([[0.5], [0.6]], [1, 1]))
    with pytest.raises(ValueError):
        Episodes.build([[np.nan]], [0])
    with pytest.raises(ValueError, match="No validation rule"):
        calibrate(Episodes.build([[1.0] * 6, [1.0] * 6], [0, 1]))


def test_calibration_does_not_reoptimize_on_test():
    val = Episodes.build([[0.2, 0.2], [0.8, 0.8]], [0, 1])
    test = Episodes.build([[0.2, 0.2], [0.25, 0.25]], [0, 1])
    rule = calibrate(val)
    assert evaluate(val, rule)["bacc"] == 1
    assert evaluate(test, rule)["bacc"] == 0.5


def test_layer_screen(tmp_path):
    maps = np.zeros((10, 2, 16, 16))
    for i in range(10):
        maps[i, 0, i, i] = 1
        maps[i, 1, 14 - i, 14 - i] = 1
    np.savez(tmp_path / "ok.npz", success=True, attn_by_layer=maps, screen_layers=[6, 12])
    np.savez(tmp_path / "fail.npz", success=False)
    splits = tmp_path / "splits.json"
    splits.write_text(json.dumps({"train": ["ok.npz", "fail.npz"], "unseen_test": ["missing.npz"]}))
    out = tmp_path / "out.json"
    cmd = [
        sys.executable,
        str(ROOT / "tools/select_layer.py"),
        str(tmp_path),
        "--splits",
        str(splits),
        "--out",
        str(out),
    ]
    subprocess.run(cmd, check=True)
    result = json.loads(out.read_text())
    assert result["successful_episodes"] == 1 and result["selected_layer"] == 12
    assert result["mean_score"]["6"] == 0
    splits.write_text(json.dumps({"train": ["ok.npz"], "seen_val": ["ok.npz"]}))
    assert subprocess.run(cmd, capture_output=True).returncode != 0


def test_offline_matches_online_counter():
    from failure_detector.detector import Detector
    from types import SimpleNamespace

    values = [0.5, 0.8, 0.1, 0.9, 0.95, 0.99]
    rule = dict(alpha=0.7, k=2, thr=0.6)
    state = SimpleNamespace(gate=0, run_over=0)
    for i, value in enumerate(values):
        state.ewma = value if not i else rule["alpha"] * value + (1 - rule["alpha"]) * state.ewma
        state.thr, state.k = rule["thr"], rule["k"]
        if Detector.fired(state):
            break
    assert i == 4
    data = Episodes.build([values, [0.1] * len(values)], [1, 0])
    assert evaluate(data, rule)["twa"] == pytest.approx(1 - 0.5 * i / (len(values) - 1))
