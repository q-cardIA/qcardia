"""Config parsing for inference.

Reads the config["model"] layout (see qcardia_models.config) and unwraps the
nesting WandB adds when it exports a run config.
"""

from typing import Any, Dict

from qcardia_models.config import get_model_config


class InferenceConfig:
    """The subset of a run config that inference needs.

    Example:
        >>> config = InferenceConfig(yaml.safe_load(config_path.read_text()))
        >>> config.needs_context()
        True
    """

    def __init__(self, raw_config: Dict[str, Any]):
        # The unwrapped run config, which qcardia_models.build_model reads
        self.config = unwrap_wandb_config(raw_config)
        model = get_model_config(self.config)
        data = self.config.get("data", {})

        unet = _required(model, "unet")
        self.nr_image_channels = unet.get("nr_image_channels", 1)
        self.channels_list = _required(unet, "channels_list")
        self.nr_classes = _required(unet, "nr_output_classes")
        self.nr_output_scales = unet.get("nr_output_scales", -1)
        self.st_attention = model.get("st_attention")

        context = data.get("context") or {}
        spatial = context.get("spatial") or {}
        temporal = context.get("temporal") or {}
        self.spatial_window = spatial.get("size", 0)
        self.temporal_window = temporal.get("size", 0)
        self.spatial_stride = spatial.get("stride", 1)
        self.temporal_stride = temporal.get("stride", 1)

        lax_conditioning = model.get("lax_conditioning")
        self.la_vector_dim = (lax_conditioning or {}).get("vector_dim")
        self.la_vector_integration = "film" if lax_conditioning else None

        self.target_size = _required(data, "target_size")
        self.target_pixdim = _required(data, "target_pixdim")
        self.image_grid_sample_mode = data.get("image_grid_sample_mode", "bilinear")

        self.decode_all_context = bool(
            (self.st_attention or {}).get("decode_all_context", False)
        )

    def needs_context(self) -> bool:
        """Whether the model consumes neighbouring slices or frames."""
        return self.spatial_window > 0 or self.temporal_window > 0


def _required(section: Dict[str, Any], key: str) -> Any:
    if key not in section:
        raise ValueError(f"Required config field missing: {key}")
    return section[key]


def unwrap_wandb_config(config: Dict[str, Any]) -> Dict[str, Any]:
    """Strip the {"value": ...} wrapper WandB puts around every top-level key."""
    if not isinstance(config, dict):
        return config
    if not any(
        isinstance(v, dict) and "value" in v for v in list(config.values())[:5]
    ):
        return config
    return {
        key: value["value"] if isinstance(value, dict) and "value" in value else value
        for key, value in config.items()
    }
