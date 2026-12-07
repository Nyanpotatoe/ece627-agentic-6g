"""YAML config loading."""
import copy
from pathlib import Path

import yaml

DEFAULT_PATH = Path(__file__).resolve().parents[2] / "configs" / "default.yaml"


def _merge(a, b):
    for k, v in b.items():
        if isinstance(v, dict) and isinstance(a.get(k), dict):
            _merge(a[k], v)
        else:
            a[k] = copy.deepcopy(v)


def load_config(path=None, **overrides):
    """Load the YAML config (default configs/default.yaml); overrides deep-merge at top level."""
    with open(path or DEFAULT_PATH) as f:
        cfg = yaml.safe_load(f)
    _merge(cfg, overrides)
    return cfg
