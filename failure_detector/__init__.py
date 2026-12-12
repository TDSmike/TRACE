"""TRACE: attention-based runtime failure detection for flow-matching VLA policies."""

from .config import Config, load_config
from .detector import Detector, resolve_rule
from .model import FailureTransformer, KVCache

__version__ = "1.0.0"
__all__ = ["Config", "load_config", "Detector", "resolve_rule", "FailureTransformer", "KVCache"]
