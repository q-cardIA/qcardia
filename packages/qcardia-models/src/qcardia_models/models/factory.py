"""Build a model from a run config."""

from collections.abc import Mapping

from torch import nn

from qcardia_models.config import get_model_config
from qcardia_models.models.networks.u_net2d import UNet2d

MODEL_NAMES = ("unet2d",)


def build_model(config: Mapping) -> nn.Module:
    """Build the model that a run config describes.

    `model.name` selects the network.

    Args:
        config: The run config, with a `model` section. A WandB export must be
            unwrapped first.

    Returns:
        The model, in training mode, on the CPU.

    Raises:
        ValueError: If the name is unknown or the `unet` block is incomplete.
    """
    model = get_model_config(config)
    name = model["name"]
    if name not in MODEL_NAMES:
        msg = f"Unknown model name {name!r}, expected one of {MODEL_NAMES}"
        raise ValueError(msg)
    unet = model.get("unet") or {}
    for key in ("channels_list", "nr_output_classes"):
        if key not in unet:
            msg = f"The 'model.unet' config block needs {key!r}"
            raise ValueError(msg)
    return UNet2d(
        nr_input_channels=unet.get("nr_image_channels", 1),
        channels_list=list(unet["channels_list"]),
        nr_output_classes=unet["nr_output_classes"],
        nr_output_scales=unet.get("nr_output_scales", -1),
    )
