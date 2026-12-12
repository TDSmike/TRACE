"""CudaGraphCachedStep parity vs forward_cached: full episode, peek non-mutation, rewind.

GPU-only. In environments with heavy pytest plugins, run with
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 to keep collection clean.
"""

import pytest
import torch

from failure_detector.cuda_graph import CudaGraphCachedStep
from failure_detector.model import FailureTransformer

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
ATOL = 1e-4
CROP, T = 24, 40


@pytest.fixture(scope="module")
def setup():
    torch.manual_seed(0)
    model = FailureTransformer(8, 48, 32, 2, 2, 64).cuda().eval()
    step = CudaGraphCachedStep(model, crop=CROP, max_len=64, device="cuda")
    torch.manual_seed(1)
    frames = torch.randn(T, 8, CROP, CROP, device="cuda")
    return model, step, frames


def _ref(model, frames):
    with torch.no_grad():
        prog, logit = model(frames[None])
    return prog[0], torch.sigmoid(logit[0])


def test_episode_parity(setup):
    model, step, frames = setup
    step.rewind(0)
    prog_ref, pf_ref = _ref(model, frames)
    for t in range(T):
        out = step.observe(frames[t]).tolist()
        assert abs(out[0] - float(prog_ref[t])) < ATOL, f"progress t={t}"
        assert abs(out[1] - float(pf_ref[t])) < ATOL, f"p_fail t={t}"
    assert step.seq_len == T


def test_peek_does_not_commit(setup):
    model, step, frames = setup
    step.rewind(0)
    for t in range(10):
        step.observe(frames[t])
    peeked = step.peek(frames[20]).tolist()
    assert step.seq_len == 10
    # committing a different frame afterwards matches the from-scratch reference
    prog_ref, pf_ref = _ref(model, torch.cat([frames[:10], frames[30:31]]))
    out = step.observe(frames[30]).tolist()
    assert abs(out[0] - float(prog_ref[10])) < ATOL and abs(out[1] - float(pf_ref[10])) < ATOL
    # and the peek itself equals the from-scratch score of frames[:10] + frames[20]
    prog_p, pf_p = _ref(model, torch.cat([frames[:10], frames[20:21]]))
    assert abs(peeked[0] - float(prog_p[10])) < ATOL and abs(peeked[1] - float(pf_p[10])) < ATOL


def test_rewind_then_continue(setup):
    model, step, frames = setup
    step.rewind(0)
    for t in range(15):
        step.observe(frames[t])
    step.rewind(7)
    prog_ref, pf_ref = _ref(model, torch.cat([frames[:7], frames[25:30]]))
    for j in range(5):
        out = step.observe(frames[25 + j]).tolist()
        assert abs(out[0] - float(prog_ref[7 + j])) < ATOL
        assert abs(out[1] - float(pf_ref[7 + j])) < ATOL


def test_cache_full_raises(setup):
    model, step, frames = setup
    step.rewind(0)
    for t in range(64):
        step.observe(frames[t % T])
    with pytest.raises(RuntimeError):
        step.observe(frames[0])
    step.rewind(0)
