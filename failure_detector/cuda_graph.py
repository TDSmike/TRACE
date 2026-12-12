"""CUDA-graph online step for FailureTransformer.

Profiling showed the KV-cached step is dominated by host dispatch (~120 tiny kernel launches for
<1 ms of GPU work). This wrapper makes every shape static -- a preallocated ring K/V cache of
max_len slots with an additive -inf mask over unwritten slots -- and captures the whole step
(CNN encode -> blocks -> heads) into one CUDA graph, so each online step is a single replay.

Numerics: masked slots contribute exp(-inf) = 0 to the softmax, so attention over the padded
buffers equals exact-length attention; slot i always holds the key rotated at absolute position
i, so rewind(n) has the same prefix semantics as KVCache.truncate(n).

Usage:
    step = CudaGraphCachedStep(model, crop=80, max_len=160, device="cuda")
    out = step.observe(prepared_frame)   # [2] GPU tensor: (progress_t, p_fail_t); no host sync
    p, f = out.tolist()                  # one tiny D2H when the fire rule needs scalars
    step.rewind(n)                       # rollback / new episode (n=0)
    out = step.peek(candidate_frame)     # score a candidate: state restored, nothing committed
"""

import torch

from .model import _rope_tables

NEG_INF = float("-inf")


class CudaGraphCachedStep:
    def __init__(self, model, crop, max_len=160, device="cuda", warmup_iters=3):
        assert not model.training, "eval() the model first"
        self.model = model
        self.max_len = max_len
        self.device = torch.device(device)
        self._n = 0  # python mirror of pos (no GPU readback)

        d, heads, depth = model.head_dim, model.blocks[0].attn.n_heads, len(model.blocks)
        dtype = next(model.parameters()).dtype
        cos, sin = _rope_tables(max_len, d, self.device)
        self._cos, self._sin = cos.to(dtype), sin.to(dtype)  # [max_len, d/2]
        self._arange = torch.arange(max_len, device=self.device)
        self.pos = torch.zeros(1, dtype=torch.long, device=self.device)
        self.k_buf = [
            torch.zeros(1, heads, max_len, d, device=self.device, dtype=dtype) for _ in range(depth)
        ]
        self.v_buf = [
            torch.zeros(1, heads, max_len, d, device=self.device, dtype=dtype) for _ in range(depth)
        ]
        in_ch = model.cnn.net[0][0].in_channels
        self.frame_in = torch.zeros(1, 1, in_ch, crop, crop, device=self.device, dtype=dtype)
        self.out = torch.zeros(2, device=self.device)  # (progress, p_fail), always fp32

        self._graph = None
        self._capture(warmup_iters)

    # ---- the static-shape step (everything reads/writes the tensors above) ----
    def _step(self):
        m = self.model
        f = self.frame_in
        h = m.cnn(f.reshape(1, *f.shape[2:])).reshape(1, 1, -1)
        x = m.in_proj(h)

        cos = self._cos.index_select(0, self.pos)  # [1, d/2] at the new absolute position
        sin = self._sin.index_select(0, self.pos)
        half = m.head_dim // 2
        valid = self._arange <= self.pos  # new slot included (written below)
        attn_mask = torch.where(valid, 0.0, NEG_INF).to(x.dtype)[None, None, None]  # [1,1,1,max]

        for i, blk in enumerate(m.blocks):
            xn = blk.ln1(x)
            B, T, D = 1, 1, xn.shape[-1]
            qkv = blk.attn.qkv(xn).reshape(B, T, 3, blk.attn.n_heads, blk.attn.head_dim)
            qkv = qkv.permute(2, 0, 3, 1, 4)
            q, k, v = qkv[0], qkv[1], qkv[2]  # [1, h, 1, hd]

            def rope(t):
                t1, t2 = t[..., :half], t[..., half:]
                c, s = cos[None, None], sin[None, None]
                return torch.cat([t1 * c - t2 * s, t1 * s + t2 * c], dim=-1)

            q, k = rope(q), rope(k)
            self.k_buf[i].index_copy_(2, self.pos, k)
            self.v_buf[i].index_copy_(2, self.pos, v)
            o = torch.nn.functional.scaled_dot_product_attention(
                q, self.k_buf[i], self.v_buf[i], attn_mask=attn_mask, dropout_p=0.0
            )
            x = x + blk.attn.proj(o.transpose(1, 2).reshape(B, T, D))
            x = x + blk.mlp(blk.ln2(x))

        hh = m.ln_f(x)
        prog = torch.sigmoid(m.prog_head(hh))[0, -1, 0]
        pf = torch.sigmoid(m.fail_head(hh))[0, -1, 0]
        self.out.copy_(torch.stack([prog, pf]))
        self.pos.add_(1)

    def _capture(self, warmup_iters):
        s = torch.cuda.Stream(self.device)
        s.wait_stream(torch.cuda.current_stream(self.device))
        with torch.no_grad(), torch.cuda.stream(s):
            for _ in range(warmup_iters):
                self._step()
        torch.cuda.current_stream(self.device).wait_stream(s)
        torch.cuda.synchronize(self.device)
        self.pos.zero_()
        self._graph = torch.cuda.CUDAGraph()
        with torch.no_grad(), torch.cuda.graph(self._graph):
            self._step()
        self.pos.zero_()  # warmup/capture wrote garbage slots
        for kb, vb in zip(self.k_buf, self.v_buf):
            kb.zero_()
            vb.zero_()

    # ---- public API ----
    def observe(self, frame):
        """frame: prepared map [in_ch,c,c] (or [1,1,in_ch,c,c]) -> out [2] GPU tensor.
        Commits the frame to the cache. No host synchronization."""
        if self._n >= self.max_len:
            raise RuntimeError(f"cache full (max_len={self.max_len}); rewind() or raise max_len")
        self.frame_in.copy_(frame.reshape(self.frame_in.shape))
        self._graph.replay()
        self._n += 1
        return self.out

    def peek(self, frame):
        """Score a candidate frame WITHOUT committing it: the slot write is masked out once pos
        is restored, and the next observe() overwrites it."""
        out = self.observe(frame).clone()
        self._n -= 1
        self.pos.fill_(self._n)
        return out

    def rewind(self, n=0):
        """Rollback to the first n frames (0 = new episode). Same semantics as KVCache.truncate:
        slots >= n are masked until overwritten."""
        assert 0 <= n <= self._n
        self._n = n
        self.pos.fill_(n)

    @property
    def seq_len(self):
        return self._n
