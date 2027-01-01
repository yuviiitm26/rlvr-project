"""
YAML Configuration Loader for RLVR Training & Evaluation.

Supports loading experiment presets from `configs/*.yaml` while letting
explicit CLI flags override any YAML setting.
"""

from pathlib import Path
from typing import Any, Dict


def load_yaml_config(config_path: str) -> Dict[str, Any]:
    """Load a YAML configuration file and return a plain dictionary."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    try:
        import yaml
    except ImportError as exc:
        raise ImportError(
            "PyYAML is required to load --config files. Install it with: pip install pyyaml"
        ) from exc

    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}

    if not isinstance(data, dict):
        raise ValueError(f"Expected top-level YAML mapping in {config_path}, got {type(data).__name__}")
    return data


def apply_config_to_args(args, config_dict: Dict[str, Any], cli_provided: set[str]):
    """
    Populate argparse Namespace fields from a flat or sectioned YAML config,
    preserving any flag explicitly passed on the command line.
    """
    flat: Dict[str, Any] = {}
    for key, val in config_dict.items():
        if key == "reward":
            # Keep nested reward weights dictionary intact
            flat["reward_weights"] = val if isinstance(val, dict) else {}
        elif isinstance(val, dict):
            for sub_k, sub_v in val.items():
                flat[sub_k] = sub_v
        else:
            flat[key] = val

    for key, val in flat.items():
        if key in cli_provided:
            continue
        if hasattr(args, key) or key == "reward_weights":
            setattr(args, key, val)

    return args
