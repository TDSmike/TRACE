"""Detector-level parity across inference backends (full / kv_cache / cuda_graph) plus the
firing-rule and preprocessing contracts."""

import numpy as np
import pytest
import torch

from failure_detector.detector import Detector, resolve_rule
from failure_detector.model import FailureTransformer

ATOL = 1e-5
HEADS, HW, CROP = 8, 12, 10


def _model(device="cpu"):
    torch.manual_seed(0)
    m = FailureTransformer(in_channels=HEADS, embed_dim=24, d_model=32, n_heads=2, depth=2, ffn=48)
    return m.eval().to(device)


def _det(model, **kw):
    args = dict(
        map_mu=np.zeros(HEADS, np.float32),
        map_sd=np.ones(HEADS, np.float32),
        crop=CROP,
        thr=0.5,
        k=2,
        alpha=0.3,
        device="cpu",
        cuda_graph=False,
    )
    args.update(kw)
    return Detector(model, **args)


def _assert_obs_close(a, b, atol=ATOL):
    assert a.keys() == b.keys()
    for key in a:
        assert abs(a[key] - b[key]) < atol, f"{key}: {a[key]} vs {b[key]}"


def test_backend_selection():
    model = _model()
    assert _det(model, kv_cache=True).backend == "kv_cache"
    assert _det(model, kv_cache=False).backend == "full"


def test_cached_matches_full():
    rng = np.random.default_rng(1)
    model = _model()
    cached, full = _det(model, kv_cache=True), _det(model, kv_cache=False)
    for _ in range(12):
        m = rng.normal(size=(HEADS, HW, HW)).astype(np.float32)
        _assert_obs_close(cached.observe(m), full.observe(m))
        assert cached.fired() == full.fired()
        cand = rng.normal(size=(HEADS, HW, HW)).astype(np.float32)
        assert abs(cached.risk(cand) - full.risk(cand)) < ATOL


def test_truncate_then_continue_parity():
    rng = np.random.default_rng(2)
    model = _model()
    cached, full = _det(model, kv_cache=True), _det(model, kv_cache=False)
    stream = [rng.normal(size=(HEADS, HW, HW)).astype(np.float32) for _ in range(17)]
    for m in stream[:12]:
        cached.observe(m), full.observe(m)
    cached.truncate(7), full.truncate(7)
    assert cached.cache.seq_len == 7 and cached.n_frames == 7
    for m in stream[12:]:
        _assert_obs_close(cached.observe(m), full.observe(m))


def test_risk_does_not_mutate():
    rng = np.random.default_rng(3)
    det = _det(_model())
    for _ in range(5):
        det.observe(rng.normal(size=(HEADS, HW, HW)).astype(np.float32))
    ewma = det.ewma
    det.risk(rng.normal(size=(HEADS, HW, HW)).astype(np.float32))
    assert det.n_frames == 5 and det.cache.seq_len == 5 and det.ewma == ewma


def test_fire_step_regression():
    """Both backends must fire at the same step for a threshold that makes firing nontrivial."""
    rng = np.random.default_rng(4)
    model = _model()
    stream = [rng.normal(size=(HEADS, HW, HW)).astype(np.float32) for _ in range(25)]

    probe = _det(model, alpha=1.0)
    p_fails = [probe.observe(m)["p_fail"] for m in stream]
    thr = float(np.quantile(p_fails, 0.6))

    def first_fire(det):
        for t, m in enumerate(stream):
            det.observe(m)
            if det.fired():
                return t
        return None

    assert first_fire(_det(model, alpha=1.0, thr=thr, kv_cache=True)) == first_fire(
        _det(model, alpha=1.0, thr=thr, kv_cache=False)
    )


def test_gate_arms_late():
    det = _det(_model(), thr=-1.0, k=1, gate=0.5, max_replans=10)  # thr=-1 -> always over threshold
    rng = np.random.default_rng(5)
    fires = []
    for _ in range(6):
        det.observe(rng.normal(size=(HEADS, HW, HW)).astype(np.float32))
        fires.append(det.fired())
    assert fires == [False, False, False, False, True, True]  # armed from frame 5 (0.5 * 10)


def test_tensor_input_matches_numpy_input():
    rng = np.random.default_rng(6)
    model = _model()
    as_np, as_tensor = _det(model), _det(model)
    for _ in range(8):
        m = rng.normal(size=(HEADS, HW, HW)).astype(np.float32)
        _assert_obs_close(as_np.observe(m), as_tensor.observe(torch.from_numpy(m)))


def test_maps_smaller_than_crop():
    """A policy with a shorter action horizon yields maps smaller than crop -- they pass
    through uncropped and every backend still runs."""
    rng = np.random.default_rng(9)
    model = _model()
    for kv in (True, False):
        det = _det(model, crop=64, kv_cache=kv)  # crop > map size -> no cropping
        for _ in range(4):
            out = det.observe(rng.normal(size=(HEADS, HW, HW)).astype(np.float32))
        assert det.n_frames == 4 and 0.0 <= out["p_fail"] <= 1.0


def test_resolve_rule():
    rules = {"libero_10": {"thr": 0.98, "k": 3, "alpha": 0.3, "gate": 0.0}}
    assert resolve_rule(rules, "libero_10")["thr"] == 0.98
    with pytest.raises(ValueError):
        resolve_rule(rules, "libero_goal")
    task_rules = {"libero_10": {"5": {"thr": 0.5, "k": 1, "alpha": 1.0, "gate": 0.0}}}
    assert resolve_rule(rules, "libero_10", task_id=5, task_rules=task_rules)["thr"] == 0.5


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_cuda_graph_matches_kv_cache():
    rng = np.random.default_rng(7)
    model = _model("cuda")
    graph = _det(model, device="cuda", cuda_graph=True, graph_max_len=32)
    kv = _det(model, device="cuda", cuda_graph=False)
    assert graph.backend == "cuda_graph" and kv.backend == "kv_cache"
    for _ in range(12):
        m = rng.normal(size=(HEADS, HW, HW)).astype(np.float32)
        _assert_obs_close(graph.observe(m), kv.observe(m), atol=1e-4)
        assert graph.fired() == kv.fired()
        cand = rng.normal(size=(HEADS, HW, HW)).astype(np.float32)
        assert abs(graph.risk(cand) - kv.risk(cand)) < 1e-4
    graph.truncate(5), kv.truncate(5)
    for _ in range(3):
        m = rng.normal(size=(HEADS, HW, HW)).astype(np.float32)
        _assert_obs_close(graph.observe(m), kv.observe(m), atol=1e-4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_cuda_graph_maps_smaller_than_crop():
    """The graph is captured lazily from the first frame's actual size, so maps smaller than
    crop (shorter action horizon) work on the cuda_graph backend too."""
    rng = np.random.default_rng(10)
    model = _model("cuda")
    graph = _det(model, crop=64, device="cuda", cuda_graph=True, graph_max_len=16)
    kv = _det(model, crop=64, device="cuda")
    for _ in range(5):
        m = rng.normal(size=(HEADS, HW, HW)).astype(np.float32)
        _assert_obs_close(graph.observe(m), kv.observe(m), atol=1e-4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_cuda_graph_reset():
    rng = np.random.default_rng(8)
    model = _model("cuda")
    det = _det(model, device="cuda", cuda_graph=True, graph_max_len=32)
    stream = [rng.normal(size=(HEADS, HW, HW)).astype(np.float32) for _ in range(4)]
    first = [det.observe(m)["p_fail"] for m in stream]
    det.reset()
    assert det.n_frames == 0
    second = [det.observe(m)["p_fail"] for m in stream]
    assert all(abs(a - b) < 1e-6 for a, b in zip(first, second))
