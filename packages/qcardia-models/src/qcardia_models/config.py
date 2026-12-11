"""Run config layout for the model settings.

A run config keeps the model settings in one `model` section, and `model.name`
selects the architecture:

    model:
      name: unet2d                # unet2d | encoder_mlp2d
      nr_image_channels: 1
      channels_list: [32, 64, 128, 256, 512, 512, 512]
      nr_output_classes: 4
      nr_output_scales: -1

For `encoder_mlp2d`, `channels_list` is the encoder and `mlp_channels_list` the MLP
head. `upgrade_config` converts the older layouts (`unet:`, `encoder:` with `mlp:`).
"""

import warnings
from collections.abc import Mapping


def upgrade_config(config: Mapping) -> dict:
    """Return a copy of a run config with the model settings in `config["model"]`.

    A config that has a `model` section is returned unchanged (as a shallow copy).
    The older layouts are converted with a DeprecationWarning:
    - `unet: {...}` to `model: {name: unet2d, ...}`
    - `encoder: {...}` and `mlp: {channels_list}` to
      `model: {name: encoder_mlp2d, ..., mlp_channels_list}`

    Args:
        config: The run config, after any WandB unwrapping.

    Returns:
        A shallow copy of the config with a `model` section if one could be made.
    """
    config = dict(config)
    if "model" in config:
        return config
    if "unet" in config:
        config["model"] = {"name": "unet2d", **config.pop("unet")}
        old = "unet"
    elif "encoder" in config and "mlp" in config:
        mlp = config.pop("mlp")
        config["model"] = {
            "name": "encoder_mlp2d",
            **config.pop("encoder"),
            "mlp_channels_list": mlp["channels_list"],
        }
        old = "encoder and mlp"
    else:
        return config
    warnings.warn(
        f"The {old} config section is deprecated; use a model section with "
        f"name: {config['model']['name']}.",
        DeprecationWarning,
        stacklevel=2,
    )
    return config
