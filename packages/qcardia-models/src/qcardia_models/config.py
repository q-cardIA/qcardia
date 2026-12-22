"""Run config layout for the model settings.

A run config keeps the model settings in one `model` section. `model.name`
selects the architecture, and each part of the model has its own block:

    model:
      name: unet2d                # unet2d | encoder_mlp2d | encoder_mlp2d_classifier
      unet:
        nr_image_channels: 1
        channels_list: [32, 64, 128, 256, 512, 512, 512]
        nr_output_classes: 4
        nr_output_scales: 1

    model:
      name: encoder_mlp2d
      encoder:
        nr_image_channels: 1
        channels_list: [32, 64, 128, 256, 512, 512, 512]
      mlp:
        channels_list: [512, 512, 512]

    model:
      name: encoder_mlp2d_classifier
      encoder:
        nr_image_channels: 5
        channels_list: [32, 64, 128, 256, 512]
      mlp:
        channels_list: [512, 256]
      heads:
        nr_classes: [15, 12]      # one value for each head; an int gives one tensor
"""

from collections.abc import Mapping

# Temporary: gives a clear error for configs in the old layout. Remove this dict and the
# loop in `get_model_config` once old run configs are no longer in use.
_OLD_SECTIONS = {
    "unet": (
        "Move the 'unet' section into a 'model' section with a name.",
        "model:\n  name: unet2d\n  unet:\n    nr_image_channels: 1\n"
        "    channels_list: [...]\n    nr_output_classes: 4\n    nr_output_scales: 1",
    ),
    "encoder": (
        "Move the 'encoder' and 'mlp' sections into a 'model' section with a name.",
        "model:\n  name: encoder_mlp2d\n  encoder:\n    nr_image_channels: 1\n"
        "    channels_list: [...]\n  mlp:\n    channels_list: [...]",
    ),
}


def get_model_config(config: Mapping) -> Mapping:
    """Return the `model` section of a run config.

    Args:
        config: The run config, after any WandB unwrapping.

    Returns:
        The `model` section, with the architecture in `name` and one block for
        each part of the model.

    Raises:
        ValueError: If the config has no `model` section or the section has no
            `name`. For the old `unet` and `encoder` sections, the message says
            how to convert them.
    """
    if "model" not in config:
        for section, (fix, example) in _OLD_SECTIONS.items():
            if section in config:
                msg = (
                    f"The '{section}' config section is no longer supported. The "
                    f"model settings must be in a 'model' section with a name. {fix} "
                    f"Expected layout:\n{example}"
                )
                raise ValueError(msg)
        msg = "Config has no 'model' section"
        raise ValueError(msg)
    model = config["model"]
    if "name" not in model:
        msg = "The 'model' config section has no 'name' (for example 'unet2d')"
        raise ValueError(msg)
    return model
