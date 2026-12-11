"""Run config layout for the model settings.

A run config keeps the model settings in one `model` section, and `model.name`
selects the architecture:

    model:
      name: unet2d                # unet2d | encoder_mlp2d
      nr_image_channels: 1
      channels_list: [32, 64, 128, 256, 512, 512, 512]
      nr_output_classes: 4
      nr_output_scales: -1

The keys of the U-Net backbone are flat and mean the same in every model. Each
added component has its own block, such as `mlp` (with `channels_list`) for
`encoder_mlp2d`.
"""

from collections.abc import Mapping

_OLD_SECTIONS = {
    "unet": (
        "Rename 'unet:' to 'model:' and add 'name: unet2d'.",
        "model:\n  name: unet2d\n  nr_image_channels: 1\n  channels_list: [...]\n"
        "  nr_output_classes: 4\n  nr_output_scales: -1",
    ),
    "encoder": (
        "Rename 'encoder:' to 'model:', add 'name: encoder_mlp2d', and move the "
        "'mlp' section into 'model'.",
        "model:\n  name: encoder_mlp2d\n  nr_image_channels: 1\n"
        "  channels_list: [...]\n  mlp:\n    channels_list: [...]",
    ),
}


def get_model_config(config: Mapping) -> Mapping:
    """Return the `model` section of a run config.

    Args:
        config: The run config, after any WandB unwrapping.

    Returns:
        The `model` section.

    Raises:
        ValueError: If the config has no `model` section. For the old `unet` and
            `encoder` sections, the message says how to convert them.
    """
    if "model" in config:
        return config["model"]
    for section, (fix, example) in _OLD_SECTIONS.items():
        if section in config:
            msg = (
                f"The '{section}' config section is no longer supported. The model "
                f"settings must be in a 'model' section with a name. {fix} "
                f"Expected layout:\n{example}"
            )
            raise ValueError(msg)
    msg = "Config has no 'model' section"
    raise ValueError(msg)
