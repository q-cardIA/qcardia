"""Build a model from a run config.

Each model name has one builder function in `BUILDERS`. To add a model, write a
builder and add it there.
"""

from collections.abc import Callable, Mapping

from torch import nn

from qcardia_models.config import get_model_config
from qcardia_models.models.networks.encoder_mlp import EncoderMLP2d
from qcardia_models.models.networks.u_net2d import UNet2d


def build_model(config: Mapping) -> nn.Module:
    """Build the model that a run config describes.

    `model.name` selects the builder in `BUILDERS`.

    Args:
        config: The run config, with a `model` section. A WandB export must be
            unwrapped first.

    Returns:
        The model, in training mode, on the CPU.

    Raises:
        ValueError: If the name is unknown or a block misses a required key.
    """
    model = get_model_config(config)
    name = model["name"]
    if name not in BUILDERS:
        msg = f"Unknown model name {name!r}, expected one of {tuple(BUILDERS)}"
        raise ValueError(msg)
    return BUILDERS[name](model, config)


def _build_unet2d(model: Mapping, config: Mapping) -> nn.Module:  # noqa: ARG001
    """Build `UNet2d` from the `model.unet` block."""
    unet = _block(model, "unet", "channels_list", "nr_output_classes")
    return UNet2d(
        nr_input_channels=unet.get("nr_image_channels", 1),
        channels_list=list(unet["channels_list"]),
        nr_output_classes=unet["nr_output_classes"],
        nr_output_scales=unet.get("nr_output_scales", -1),
    )


def _build_encoder_mlp2d(model: Mapping, config: Mapping) -> nn.Module:  # noqa: ARG001
    """Build `EncoderMLP2d` from the `model.encoder` and `model.mlp` blocks."""
    encoder = _block(model, "encoder", "channels_list")
    mlp = _block(model, "mlp", "channels_list")
    return EncoderMLP2d(
        nr_input_channels=encoder.get("nr_image_channels", 1),
        encoder_channels_list=list(encoder["channels_list"]),
        mlp_channels_list=list(mlp["channels_list"]),
        mlp_relu_slope=mlp.get("relu_slope", 0.0),
    )


def _block(model: Mapping, name: str, *required: str) -> Mapping:
    """Return the block `model.<name>` and check that it has the required keys."""
    block = model.get(name) or {}
    for key in required:
        if key not in block:
            msg = f"The 'model.{name}' config block needs {key!r}"
            raise ValueError(msg)
    return block


# The builder of each model name. A builder gets the `model` section and the full
# run config (for settings outside `model`, such as `data.target_size`).
BUILDERS: dict[str, Callable[[Mapping, Mapping], nn.Module]] = {
    "unet2d": _build_unet2d,
    "encoder_mlp2d": _build_encoder_mlp2d,
}
