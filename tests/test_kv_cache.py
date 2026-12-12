"""KV-cache parity: forward_cached/step_cached must reproduce the full forward exactly."""

import pytest
import torch

from failure_detector.model import FailureTransformer, _rope_tables

ATOL = 1e-5
T, CROP = 17, 12


def _model():
    torch.manual_seed(0)
    m = FailureTransformer(in_channels=8, embed_dim=24, d_model=32, n_heads=2, depth=2, ffn=48)
    return m.eval()


def test_rope_tables_offset():
    cos, sin = _rope_tables(T, 8, "cpu")
    cos_off, sin_off = _rope_tables(T - 5, 8, "cpu", start=5)
    assert torch.equal(cos[5:], cos_off) and torch.equal(sin[5:], sin_off)


def test_forward_regression_and_grad():
    """forward() == forward_cached(x, None) in eval; forward still differentiable in train mode."""
    model = _model()
    maps = torch.randn(2, T, 8, CROP, CROP)
    prog, logit = model(maps)
    prog_c, logit_c, cache = model.forward_cached(maps)
    assert torch.equal(prog, prog_c) and torch.equal(logit, logit_c)
    assert cache.seq_len == T and len(cache.layers) == 2

    model.train()
    p, l = model(maps)
    (p.sum() + l.sum()).backward()
    assert model.blocks[0].attn.qkv.weight.grad is not None


def test_incremental_matches_full():
    model = _model()
    torch.manual_seed(1)
    maps = torch.randn(1, T, 8, CROP, CROP)
    prog_full, logit_full = model(maps)

    cache = None
    for t in range(T):
        prog, logit, cache = model.forward_cached(maps[:, t : t + 1], cache)
        assert torch.allclose(prog[0, -1], prog_full[0, t], atol=ATOL)
        assert torch.allclose(logit[0, -1], logit_full[0, t], atol=ATOL)
    assert cache.seq_len == T


def test_prefill_then_continue():
    model = _model()
    torch.manual_seed(2)
    maps = torch.randn(1, T, 8, CROP, CROP)
    prog_full, logit_full = model(maps)

    _, _, cache = model.forward_cached(maps[:, :10])  # prefill 10 frames in one call
    for t in range(10, T):
        prog, logit, cache = model.forward_cached(maps[:, t : t + 1], cache)
        assert torch.allclose(prog[0, -1], prog_full[0, t], atol=ATOL)
        assert torch.allclose(logit[0, -1], logit_full[0, t], atol=ATOL)


def test_truncate_then_continue():
    """Cache 12 frames, rewind to 7, continue with 5 fresh frames == full forward on the splice."""
    model = _model()
    torch.manual_seed(3)
    orig, fresh = torch.randn(1, 12, 8, CROP, CROP), torch.randn(1, 5, 8, CROP, CROP)
    _, _, cache = model.forward_cached(orig)
    cache = cache.truncate(7)
    assert cache.seq_len == 7

    prog_full, logit_full = model(torch.cat([orig[:, :7], fresh], dim=1))
    for t in range(5):
        prog, logit, cache = model.forward_cached(fresh[:, t : t + 1], cache)
        assert torch.allclose(prog[0, -1], prog_full[0, 7 + t], atol=ATOL)
        assert torch.allclose(logit[0, -1], logit_full[0, 7 + t], atol=ATOL)


def test_cache_is_immutable():
    """A step against a cache whose result is discarded leaves the cache untouched (risk/peek)."""
    model = _model()
    torch.manual_seed(4)
    _, _, cache = model.forward_cached(torch.randn(1, 6, 8, CROP, CROP))
    snapshot = [(k.clone(), v.clone()) for k, v in cache.layers]

    model.forward_cached(torch.randn(1, 1, 8, CROP, CROP), cache)
    assert cache.seq_len == 6
    for (k0, v0), (k1, v1) in zip(snapshot, cache.layers):
        assert torch.equal(k0, k1) and torch.equal(v0, v1)


def test_step_cached_matches_full():
    model = _model()
    torch.manual_seed(5)
    maps = torch.randn(1, T, 8, CROP, CROP)
    with torch.no_grad():
        prog_full, logit_full = model(maps)
    pf_full = torch.sigmoid(logit_full)

    cache = None
    for t in range(T):
        p, f, cache = model.step_cached(maps[:, t : t + 1], cache)
        assert abs(p - float(prog_full[0, t])) < ATOL
        assert abs(f - float(pf_full[0, t])) < ATOL


def test_guards():
    model = _model()
    _, _, cache = model.forward_cached(torch.randn(1, 4, 8, CROP, CROP))
    with pytest.raises(AssertionError):  # multi-frame step against a cache
        model.forward_cached(torch.randn(1, 2, 8, CROP, CROP), cache)
    model.train()
    with pytest.raises(AssertionError):  # cache path is eval-only
        model.forward_cached(torch.randn(1, 1, 8, CROP, CROP))
