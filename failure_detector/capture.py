"""Forward hook that records the action->action attention of the policy's action expert.

pi0/pi0.5 is a mixture of experts: the prefix (images + language) runs through the PaliGemma
backbone and is cached as KV; the action tokens run through a separate ``gemma_expert`` that
attends over [prefix KV | action KV]. The action->action attention is therefore the last H
columns/rows of the expert's attention at a given layer (H = action horizon). Under the eager
attention implementation ``self_attn`` returns ``(attn_output, attn_weights)``, so a forward
hook receives the full weights; the expert runs once per flow-matching denoise step, so the
hook fires ``num_denoise_steps`` times per inference.
"""

import numpy as np
import torch


class ActionAttentionCapture:
    """Records the primary layer's full per-head maps; ``extra_layers`` additionally record a
    head-mean [H, H] per layer (used only by the layer-screening utility)."""

    def __init__(
        self,
        model,
        layer: int,
        action_horizon: int,
        extra_layers=None,
        keep_on_device: bool = False,
    ):
        layers_mod = model.paligemma_with_expert.gemma_expert.model.layers
        self.layer = layer
        self._H = action_horizon
        # keep_on_device=True buffers GPU tensors instead of numpy: no .cpu() sync inside the
        # policy's forward, and stack_tensor() hands the maps straight to a GPU consumer.
        self.keep_on_device = keep_on_device
        extra = [L for L in dict.fromkeys(extra_layers or []) if L != layer]
        self.layers = [layer] + extra
        self._modules = {L: layers_mod[L].self_attn for L in self.layers}
        self._handles = []
        self.buf = []  # primary: [heads, H, H] per denoise step
        self.buf_by_layer = {L: [] for L in self.layers}  # per layer: head-mean [H, H] per step

    def _make_hook(self, layer):
        def _hook(_module, _inputs, output):
            attn = output[1]  # [B, heads, q_len, kv_len]
            if attn is None:
                raise RuntimeError(
                    "Action-expert attention weights are None -- the model is not running eager "
                    "attention. Make sure torch.compile is disabled (pytorch_compile_mode=None)."
                )
            a = attn.detach()[0][:, -self._H :, -self._H :]  # action->action -> [heads, H, H]
            if layer == self.layer:
                self.buf.append(
                    a.to(torch.float32)
                    if self.keep_on_device
                    else a.to(torch.float32).cpu().numpy()
                )
            if len(self.layers) > 1:
                hm = a.float().mean(0)
                self.buf_by_layer[layer].append(hm if self.keep_on_device else hm.cpu().numpy())

        return _hook

    def __enter__(self):
        self._handles = [
            self._modules[L].register_forward_hook(self._make_hook(L)) for L in self.layers
        ]
        return self

    def __exit__(self, *exc):
        for h in self._handles:
            h.remove()
        self._handles = []

    def reset(self):
        self.buf = []
        self.buf_by_layer = {L: [] for L in self.layers}

    def stack_tensor(self):
        """[num_denoise, heads, H, H] for the most recent inference; a GPU tensor when
        keep_on_device=True, else numpy."""
        if not self.buf:
            raise RuntimeError("No attention captured during the last inference.")
        return (
            torch.stack(self.buf, dim=0)
            if torch.is_tensor(self.buf[0])
            else np.stack(self.buf, axis=0)
        )

    def stack(self):
        """Like stack_tensor(), but always numpy."""
        out = self.stack_tensor()
        return out.cpu().numpy() if torch.is_tensor(out) else out

    def reduced_by_layer(self):
        """[n_layers, H, H] head+denoise-mean for the most recent inference (self.layers order)."""
        bufs = [self.buf_by_layer[L] for L in self.layers]
        if torch.is_tensor(bufs[0][0]):
            return torch.stack([torch.stack(b, 0).mean(0) for b in bufs], 0).cpu().numpy()
        return np.stack([np.stack(b, 0).mean(0) for b in bufs], 0)
