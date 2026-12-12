"""Nested dataclass configuration loaded from YAML, with dotted-path CLI overrides
(e.g. ``training.epochs=5 optimization.cuda_graph=false``)."""

from __future__ import annotations

import dataclasses
import pathlib

import yaml


@dataclasses.dataclass
class Paths:
    data_root: str = "data/attention"
    checkpoint: str = "outputs/detector.pt"
    output_dir: str = "outputs"
    openpi_config: str = "pi05_libero"
    policy_checkpoint: str = "weights/pi05"


@dataclasses.dataclass
class Model:
    in_channels: int = 8
    embed_dim: int = 192
    d_model: int = 128
    n_heads: int = 4
    depth: int = 3
    ffn: int = 256
    dropout: float = 0.3


@dataclasses.dataclass
class Data:
    crop: int = 80
    layer: int = 12
    num_denoise_steps: int = 10
    suite_filter: str | None = "libero_10"
    cache: bool = True


@dataclasses.dataclass
class Training:
    epochs: int = 20
    batch_size: int = 16
    lr: float = 1e-3
    weight_decay: float = 3e-2
    warmup_epochs: int = 10
    n_per_task: int = 100
    unseen_tasks: list[int] = dataclasses.field(default_factory=lambda: [0, 3, 9])
    lam_progress: float = 1.0
    mono: float = 0.5
    early_w: float = 0.0
    eval_every: int = 5
    seed: int = 0


@dataclasses.dataclass
class Online:
    rule: str = "auto"
    thr: float | None = None
    k: int | None = None
    alpha: float | None = None
    gate: float | None = None
    replan_steps: int = 5
    action_horizon: int = 80
    num_steps_wait: int = 10
    resize_size: int = 224
    seed: int = 7
    device: str = "cuda:0"


@dataclasses.dataclass
class Optimization:
    kv_cache: bool = True
    cuda_graph: bool = True
    graph_max_len: int = 160


@dataclasses.dataclass
class Config:
    paths: Paths = dataclasses.field(default_factory=Paths)
    model: Model = dataclasses.field(default_factory=Model)
    data: Data = dataclasses.field(default_factory=Data)
    training: Training = dataclasses.field(default_factory=Training)
    online: Online = dataclasses.field(default_factory=Online)
    optimization: Optimization = dataclasses.field(default_factory=Optimization)


def _coerce(current, raw: str):
    """Parse an override string into the type of the value it replaces."""
    if raw.lower() in ("null", "none", "~"):
        return None
    if isinstance(current, bool) or raw.lower() in ("true", "false"):
        return raw.lower() == "true"
    if isinstance(current, int) and not isinstance(current, bool):
        return int(raw)
    if isinstance(current, float):
        return float(raw)
    if isinstance(current, list):
        return yaml.safe_load(raw)
    if current is None:
        return yaml.safe_load(raw)
    return raw


def _apply(cfg: Config, group: str, key: str, value):
    if not hasattr(cfg, group):
        raise KeyError(f"unknown config group '{group}'")
    section = getattr(cfg, group)
    if not hasattr(section, key):
        raise KeyError(f"unknown config key '{group}.{key}'")
    setattr(section, key, value)


def load_config(path: str | None = None, overrides: list[str] | None = None) -> Config:
    """Build a Config from defaults, then a YAML file, then ``group.key=value`` overrides."""
    cfg = Config()
    if path:
        raw = yaml.safe_load(pathlib.Path(path).read_text()) or {}
        for group, mapping in raw.items():
            for key, value in (mapping or {}).items():
                _apply(cfg, group, key, value)
    for item in overrides or []:
        if "=" not in item or "." not in item.split("=", 1)[0]:
            raise ValueError(f"override must look like group.key=value, got '{item}'")
        dotted, raw_val = item.split("=", 1)
        group, key = dotted.split(".", 1)
        current = getattr(getattr(cfg, group), key) if hasattr(cfg, group) else None
        _apply(cfg, group, key, _coerce(current, raw_val))

    if cfg.data.crop <= 0:
        raise ValueError("data.crop must be positive")
    if cfg.optimization.cuda_graph and not cfg.optimization.kv_cache:
        print(
            "note: cuda_graph implies cached execution; kv_cache=false only affects the non-graph fallback"
        )
    return cfg
