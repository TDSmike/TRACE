"""Online failure detector: crops/normalizes one attention map per replan step, runs the model,
and applies the calibrated firing rule (EWMA(p_fail) > thr for k consecutive replans, armed only
after gate * max_replans frames).

Three numerically matching inference backends, selected at construction:
  * "cuda_graph" -- one CUDA-graph replay per step (fastest; requires a CUDA model)
  * "kv_cache"   -- incremental KV-cached step, encodes only the new frame
  * "full"       -- re-encode the whole history each step (the training-time forward)
"""

import warnings

import numpy as np
import torch

from .cuda_graph import CudaGraphCachedStep


def resolve_rule(suite_rules, suite_name, task_id=None, task_rules=None):
    """Return a task-specific calibrated rule when available, else the suite rule."""
    if task_rules and suite_name in task_rules and task_id is not None:
        rule = task_rules[suite_name].get(str(task_id), task_rules[suite_name].get(task_id))
        if rule is not None:
            return rule
    if not suite_rules or suite_name not in suite_rules:
        raise ValueError(f"no detector rule for suite '{suite_name}'")
    return suite_rules[suite_name]


class Detector:
    """Owns map preprocessing, temporal history, the inference backend, and the firing rule.

    ``observe`` takes one denoise-averaged attention map [heads, H, H] (numpy, or a torch tensor
    which is normalized on its own device -- feeding the policy's GPU-resident attention avoids
    the GPU->CPU->GPU round trip entirely)."""

    def __init__(
        self,
        model,
        map_mu,
        map_sd,
        crop,
        thr,
        k,
        alpha,
        device="cpu",
        gate=0.0,
        max_replans=None,
        kv_cache=True,
        cuda_graph=False,
        graph_max_len=160,
    ):
        self.model = model
        self.map_mu = np.asarray(map_mu, np.float32)
        self.map_sd = np.asarray(map_sd, np.float32)
        self.crop = crop
        self.thr, self.k, self.alpha = thr, k, alpha
        self.device = device
        self.gate = gate
        self.max_replans = max_replans
        self._graph = None  # built lazily on the first frame
        self._graph_max_len = graph_max_len
        self.backend = "full"
        if cuda_graph and torch.device(device).type == "cuda" and torch.cuda.is_available():
            self.backend = "cuda_graph"
        elif kv_cache and hasattr(model, "forward_cached"):
            self.backend = "kv_cache"
        if cuda_graph and self.backend != "cuda_graph":
            warnings.warn(f"cuda_graph requested but CUDA is unavailable; using '{self.backend}'")
        self.maps = []
        self.cache = None
        self.ewma = None
        self.run_over = 0
        self._mu_t = self._sd_t = None  # device-resident mu/sd for tensor input

    @property
    def n_frames(self):
        return len(self.maps)

    def _prepare(self, attention_map):
        """Crop + normalize one [heads, H, H] map on whichever device it lives on."""
        if torch.is_tensor(attention_map):
            m = attention_map
            if m.ndim != 3:
                raise ValueError(f"expected attention map [heads,H,H], got shape {tuple(m.shape)}")
            if self.crop < m.shape[-1]:
                m = m[:, : self.crop, : self.crop]
            if self._mu_t is None or self._mu_t.device != m.device:
                self._mu_t = torch.as_tensor(self.map_mu, dtype=torch.float32, device=m.device)[
                    :, None, None
                ]
                self._sd_t = torch.as_tensor(self.map_sd, dtype=torch.float32, device=m.device)[
                    :, None, None
                ]
            return (m.float() - self._mu_t) / self._sd_t
        m = np.asarray(attention_map, dtype=np.float32)
        if m.ndim != 3:
            raise ValueError(f"expected attention map [heads,H,H], got shape {m.shape}")
        if self.crop < m.shape[-1]:
            m = m[:, : self.crop, : self.crop]
        return (m - self.map_mu[:, None, None]) / self.map_sd[:, None, None]

    @staticmethod
    def _as_tensor(m):
        return m if torch.is_tensor(m) else torch.as_tensor(m)

    def _graph_step(self, m):
        """The CUDA-graph step is captured lazily from the first frame's ACTUAL spatial size,
        which is smaller than `crop` when the policy's action horizon is shorter than it."""
        size = m.shape[-1]
        if self._graph is None:
            self._graph = CudaGraphCachedStep(
                self.model, crop=size, max_len=self._graph_max_len, device=self.device
            )
        if self._graph.frame_in.shape[-1] != size:
            raise ValueError(
                f"map size {size} does not match the captured graph "
                f"({self._graph.frame_in.shape[-1]}); maps must keep one size per run"
            )
        return self._graph

    def _to_batch(self, maps):
        if torch.is_tensor(maps[0]):
            return torch.stack(list(maps))[None].to(self.device)
        return torch.tensor(np.stack(maps))[None].to(self.device)

    def _run(self, maps):
        with torch.no_grad():
            progress, logit = self.model(self._to_batch(maps))
            last = torch.stack([progress[0, -1], torch.sigmoid(logit[0, -1])]).float().cpu()
        return float(last[0].clamp(0, 1)), float(last[1])

    def _step(self, prepared):
        """KV-cached step on ONE prepared map -> (progress_t, p_fail_t, new_cache). Does not
        mutate self.cache -- the caller decides whether to commit the returned cache."""
        with torch.no_grad():
            progress, logit, new_cache = self.model.forward_cached(
                self._to_batch([prepared]), self.cache
            )
            last = torch.stack([progress[0, -1], torch.sigmoid(logit[0, -1])]).float().cpu()
        return float(last[0].clamp(0, 1)), float(last[1]), new_cache

    def observe(self, attention_map):
        """Commit one map to the episode history and return the model outputs for it."""
        m = self._prepare(attention_map)
        self.maps.append(m)
        if self.backend == "cuda_graph":
            out = self._graph_step(m).observe(self._as_tensor(m)).tolist()
            progress, p_fail = float(np.clip(out[0], 0, 1)), float(out[1])
        elif self.backend == "kv_cache":
            progress, p_fail, self.cache = self._step(m)
        else:
            progress, p_fail = self._run(self.maps)
        self.ewma = (
            p_fail if self.ewma is None else self.alpha * p_fail + (1 - self.alpha) * self.ewma
        )
        return {"progress": progress, "p_fail": p_fail, "ewma": float(self.ewma)}

    def risk(self, attention_map):
        """p_fail of a CANDIDATE map without committing it; detector state is unchanged."""
        m = self._prepare(attention_map)
        if self.backend == "cuda_graph":
            return float(self._graph_step(m).peek(self._as_tensor(m))[1])
        if self.backend == "kv_cache":
            return self._step(m)[1]  # returned cache discarded
        return self._run(self.maps + [m])[1]

    def fired(self, armed=True):
        """Advance the k-consecutive counter (only while armed) and report a fire."""
        if not armed:
            self.run_over = 0
            return False
        if (
            self.gate
            and self.max_replans is not None
            and len(self.maps) < self.gate * self.max_replans
        ):
            self.run_over = 0
            return False
        self.run_over = self.run_over + 1 if self.ewma > self.thr else 0
        return self.run_over >= self.k

    def truncate(self, n):
        """Rewind to the first n frames (rollback); resets the EWMA and fire counter."""
        self.maps = self.maps[:n]
        if self._graph is not None:
            self._graph.rewind(min(max(n, 0), self._graph.seq_len))
        self.cache = None if n <= 0 or self.cache is None else self.cache.truncate(n)
        self.ewma = None
        self.run_over = 0

    def reset(self):
        """Start a new episode."""
        self.truncate(0)
