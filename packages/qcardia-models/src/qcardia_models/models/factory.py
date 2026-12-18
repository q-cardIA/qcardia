"""Build a model from a run config.

Each model name has one builder function in `BUILDERS`. To add a model, write a
builder and add it there.
"""

from collections.abc import Callable, Mapping
from typing import Any

from torch import nn

from qcardia_models.config import get_model_config
from qcardia_models.models.networks.encoder_mlp import (
    EncoderMLP2d,
    EncoderMLP2dClassifier,
)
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
        channels_list=unet["channels_list"],
        nr_output_classes=unet["nr_output_classes"],
        nr_output_scales=unet.get("nr_output_scales", 1),
    )


def _build_encoder_mlp2d(model: Mapping, config: Mapping) -> nn.Module:  # noqa: ARG001
    """Build `EncoderMLP2d` from the `model.encoder` and `model.mlp` blocks."""
    return EncoderMLP2d(**_encoder_mlp2d_arguments(model))


def _build_encoder_mlp2d_classifier(
    model: Mapping,
    config: Mapping,  # noqa: ARG001
) -> nn.Module:
    """Build `EncoderMLP2dClassifier` from the `encoder`, `mlp` and `heads` blocks.

    An int `heads.nr_classes` gives one logits tensor. A list gives a list of tensors,
    one for each head, also for a list with one value.
    """
    heads = _block(model, "heads", "nr_classes")
    return EncoderMLP2dClassifier(
        **_encoder_mlp2d_arguments(model), nr_head_classes=heads["nr_classes"]
    )


def _encoder_mlp2d_arguments(model: Mapping) -> dict[str, Any]:
    """Return the `EncoderMLP2d` arguments from the `encoder` and `mlp` blocks."""
    encoder = _block(model, "encoder", "channels_list")
    mlp = _block(model, "mlp", "channels_list")
    return {
        "nr_input_channels": encoder.get("nr_image_channels", 1),
        "encoder_channels_list": encoder["channels_list"],
        "mlp_channels_list": mlp["channels_list"],
        "mlp_relu_slope": mlp.get("relu_slope", 0.0),
    }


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
    "encoder_mlp2d_classifier": _build_encoder_mlp2d_classifier,
}
