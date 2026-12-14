"""Model instantiation from a run config."""

from pathlib import Path
from typing import Any, Dict, Optional

import torch
import torch.nn as nn
from qcardia_models import build_model

from .config_handler import InferenceConfig

WEIGHTS_NAMES = ("last_model.pt", "best_model.pt")


def determine_model_type(config: Dict) -> str:
    """Return "unet" or "transformer" for a run config.

    Decided by the presence of an st_attention block, the part of the model
    that needs context frames.
    """
    parsed = config if isinstance(config, InferenceConfig) else InferenceConfig(config)
    return "transformer" if parsed.st_attention is not None else "unet"


def load_model_from_config(
    config: Dict, wandb_run_path: Path, device: str = "cpu"
) -> nn.Module:
    """Build the model a config describes and load its weights.

    Args:
        config: Run config, raw or already parsed into an InferenceConfig.
        wandb_run_path: Run directory holding the weights, either directly or
            in a files/ subdirectory.
        device: Device to load onto.

    Returns:
        The model, in eval mode.
    """
    parsed = config if isinstance(config, InferenceConfig) else InferenceConfig(config)

    model = build_model(parsed.config)

    candidates = [wandb_run_path / name for name in WEIGHTS_NAMES]
    candidates += [wandb_run_path / "files" / name for name in WEIGHTS_NAMES]
    weights_path = next((p for p in candidates if p.exists()), None)
    if weights_path is None:
        raise FileNotFoundError(
            f"No {' or '.join(WEIGHTS_NAMES)} in {wandb_run_path} or its files/ "
            f"subdirectory."
        )

    model.load_state_dict(
        torch.load(weights_path, map_location=device, weights_only=False)
    )
    return model.to(device).eval()


def resolve_lax_model_path(
    lax_model_path: Optional[Path], raw_config: Dict[str, Any], wandb_run_path: Path
) -> Path:
    """Resolve the weights used to pre-segment the long-axis view.

    Falls back to the conditioned model's own `weights_path`, the
    unconditioned checkpoint it was initialised from. Configs written by a
    run that started from scratch record that field as the string "none",
    so an unset value arrives here as text rather than as None.
    """
    if lax_model_path is not None:
        return Path(lax_model_path)

    model_config = raw_config.get("model", {})
    if isinstance(model_config, dict) and "value" in model_config:
        model_config = model_config["value"]
    weights_path = (
        model_config.get("weights_path") if isinstance(model_config, dict) else None
    )
    if weights_path and str(weights_path).lower() not in ("none", "null", ""):
        return Path(weights_path)
    raise ValueError(
        f"No long-axis segmentation model given, and the model at "
        f"{wandb_run_path} records model.weights_path as {weights_path!r}, so "
        f"there is nothing to fall back on. Pass lax_model_path explicitly."
    )
