"""Failure detector: per-frame attention-map CNN + causal RoPE transformer with two heads.

Each frame is one denoise-averaged action->action attention map [heads, H, H]; the 8 heads are
CNN input channels. A causal transformer (rotary, relative positions) runs over the per-frame
embeddings and two linear heads emit a supervised failure probability (main output) and a task
progress estimate (auxiliary). Strict causality makes every per-frame output valid online.

forward() re-encodes the whole sequence (training / offline eval). forward_cached()/step_cached()
keep a KVCache so each online step encodes only the new frame, with numerically matching outputs.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def _rope_tables(seq_len, head_dim, device, base=10000.0, start=0):
    """cos/sin tables for rotary embeddings at absolute positions start..start+seq_len-1."""
    half = head_dim // 2
    inv = 1.0 / (base ** (torch.arange(0, half, device=device).float() / half))
    ang = torch.outer(torch.arange(start, start + seq_len, device=device).float(), inv)
    return ang.cos(), ang.sin()


def _rope_cached(module, seq_len, device, start=0, chunk=256):
    """Slice cos/sin for positions start..start+seq_len-1 from a lazily grown table cached on
    the module (plain attribute, no state_dict impact). The table is position-only, so caching
    is exact; rebuilding it per online step is measurable overhead."""
    tab = getattr(module, "_rope_tab", None)
    need = start + seq_len
    if tab is None or tab[0].shape[0] < need or tab[0].device != device:
        n = ((max(need, chunk) + chunk - 1) // chunk) * chunk
        module._rope_tab = _rope_tables(n, module.head_dim, device)
        tab = module._rope_tab
    return tab[0][start:need], tab[1][start:need]


def _apply_rope(x, cos, sin):
    """x: [B, n_heads, T, head_dim]; cos/sin: [T, head_dim//2]."""
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    cos = cos[None, None]
    sin = sin[None, None]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


class KVCache:
    """Per-layer post-RoPE (k, v), each [B, n_heads, S, head_dim]. Functional: incremental calls
    return a NEW cache and never mutate existing tensors, so a caller can score a candidate frame
    by simply discarding the returned cache, and `truncate` is a prefix slice (keys carry their
    absolute-position rotation, which a prefix keeps valid). All tensors must share one dtype --
    mixing dtypes across steps (e.g. autocast) fails loudly in torch.cat."""

    __slots__ = ("layers", "seq_len")

    def __init__(self, layers, seq_len):
        self.layers = layers  # list[(k, v)], len == depth
        self.seq_len = seq_len

    def truncate(self, n):
        """First n positions as a new cache (self if already <= n)."""
        if n >= self.seq_len:
            return self
        return KVCache([(k[:, :, :n], v[:, :, :n]) for k, v in self.layers], n)


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model, n_heads, dropout):
        super().__init__()
        assert d_model % n_heads == 0 and (d_model // n_heads) % 2 == 0, (
            "head_dim must be even (RoPE)"
        )
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.dropout = dropout

    def forward(self, x, cos, sin):
        return self.forward_kv(x, cos, sin)[0]

    def forward_kv(self, x, cos, sin, kv=None):
        """x: [B,T,D]; cos/sin: [T, half] at x's ABSOLUTE positions; kv: optional post-RoPE
        (k, v) [B,h,S,hd] cache (requires T == 1). -> (out [B,T,D], (k, v) [B,h,S+T,hd])."""
        B, T, D = x.shape
        qkv = self.qkv(x).reshape(B, T, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # [B, h, T, hd]
        q, k = _apply_rope(q, cos, sin), _apply_rope(k, cos, sin)
        if kv is not None:
            # Cached decode: the single new query attends to every cached key plus itself, so no
            # mask is needed. is_causal=True would be WRONG here -- SDPA aligns its causal mask
            # top-left when q_len != k_len, which would let the new token see only key 0.
            assert T == 1, "KV-cached forward supports one new frame at a time"
            k = torch.cat([kv[0], k], dim=2)
            v = torch.cat([kv[1], v], dim=2)
            out = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0)
        else:
            out = F.scaled_dot_product_attention(
                q, k, v, is_causal=True, dropout_p=self.dropout if self.training else 0.0
            )
        out = out.transpose(1, 2).reshape(B, T, D)
        return self.proj(out), (k, v)


class Block(nn.Module):
    def __init__(self, d_model, n_heads, ffn, dropout):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads, dropout)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, ffn),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x, cos, sin):
        return self.forward_kv(x, cos, sin)[0]

    def forward_kv(self, x, cos, sin, kv=None):
        a, new_kv = self.attn.forward_kv(self.ln1(x), cos, sin, kv)
        x = x + a
        return x + self.mlp(self.ln2(x)), new_kv


class HeadMapCNN(nn.Module):
    """Encode one per-head attention map [N, in_ch, H, W] -> [N, embed_dim].

    The attention heads are INPUT CHANNELS, so the convolution can mix them. GroupNorm (not
    BatchNorm) keeps the encoding independent of batch size and sequence length, so the same
    encoder is valid for one-frame online inference."""

    def __init__(self, in_ch=8, embed_dim=192, dropout=0.15):
        super().__init__()

        def blk(ci, co):
            return nn.Sequential(
                nn.Conv2d(ci, co, 3, stride=2, padding=1), nn.GroupNorm(8, co), nn.GELU()
            )

        self.net = nn.Sequential(blk(in_ch, 32), blk(32, 64), blk(64, 128), nn.AdaptiveAvgPool2d(1))
        self.proj = nn.Sequential(nn.Flatten(), nn.Linear(128, embed_dim), nn.Dropout(dropout))
        self.embed_dim = embed_dim

    def forward(self, x):
        return self.proj(self.net(x))


class FailureTransformer(nn.Module):
    """forward(maps [B, T, in_ch, H, W]) -> (progress [B, T] in (0, 1), fail_logit [B, T])."""

    def __init__(
        self, in_channels=8, embed_dim=192, d_model=128, n_heads=4, depth=3, ffn=256, dropout=0.15
    ):
        super().__init__()
        self.cnn = HeadMapCNN(in_channels, embed_dim, dropout)
        self.in_proj = nn.Linear(embed_dim, d_model)
        self.blocks = nn.ModuleList([Block(d_model, n_heads, ffn, dropout) for _ in range(depth)])
        self.ln_f = nn.LayerNorm(d_model)
        self.prog_head = nn.Linear(d_model, 1)
        self.fail_head = nn.Linear(d_model, 1)
        self.head_dim = d_model // n_heads

    def _encode(self, maps):
        """Per-frame encode [B,T,in_ch,H,W] -> [B,T,d_model]. GroupNorm makes this batch-independent,
        so encoding one new frame equals its slice of a batched encode -- the property both cached
        inference paths rely on."""
        B, T = maps.shape[:2]
        e = self.cnn(maps.reshape(B * T, *maps.shape[2:])).reshape(B, T, -1)
        return self.in_proj(e)

    def forward(self, maps):
        h = self._encode(maps)
        cos, sin = _rope_tables(h.shape[1], self.head_dim, h.device)
        for blk in self.blocks:
            h = blk(h, cos, sin)
        h = self.ln_f(h)
        progress = torch.sigmoid(self.prog_head(h)).squeeze(-1)
        fail_logit = self.fail_head(h).squeeze(-1)
        return progress, fail_logit

    @torch.no_grad()
    def forward_cached(self, maps, cache=None):
        """KV-cached forward over NEW frames only (the CNN encodes just those frames).
        maps: [B,T,in_ch,H,W]; cache None -> prefill (any T, same outputs as forward), else T
        must be 1. -> (progress [B,T], fail_logit [B,T], KVCache)."""
        assert not self.training, "KV-cache path is eval-only (dropout parity)"
        h = self._encode(maps)
        start = 0 if cache is None else cache.seq_len
        cos, sin = _rope_cached(self, h.shape[1], h.device, start=start)
        new_layers = []
        for i, blk in enumerate(self.blocks):
            h, kv = blk.forward_kv(h, cos, sin, None if cache is None else cache.layers[i])
            new_layers.append(kv)
        h = self.ln_f(h)
        progress = torch.sigmoid(self.prog_head(h)).squeeze(-1)
        fail_logit = self.fail_head(h).squeeze(-1)
        return progress, fail_logit, KVCache(new_layers, start + maps.shape[1])

    @torch.no_grad()
    def step_cached(self, maps_t, cache=None):
        """One online step: maps_t = NEW frame [1,1,in_ch,H,W] (or [1,t,...] prefill when cache is
        None) -> (progress_t, p_fail_t, new_cache). One combined D2H sync for both scalars."""
        prog, logit, cache = self.forward_cached(maps_t, cache)
        last = torch.stack([prog[0, -1], torch.sigmoid(logit[0, -1])]).cpu()
        return float(last[0]), float(last[1]), cache
