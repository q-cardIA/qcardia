"""2D U-Net for image segmentation.

The encoder is a series of convolutional blocks, where each block after the first halves
the resolution with a stride-2 convolution. The decoder upsamples with transposed
convolutions, adds skip connections by concatenating the encoder features of the same
resolution, and applies a convolutional block. The decoder can output logits at multiple
resolutions for deep supervision.

Typical usage example::

  model = UNet2d(
      nr_input_channels=1,
      channels_list=[32, 64, 128, 256, 512],
      nr_output_classes=4,
      nr_output_scales=-1,
  )
  outputs = model(images)  # list of logits, highest resolution first
  model.set_encoder_requires_grad(False)  # freeze the encoder for finetuning
"""

from collections.abc import Sequence

import torch
from torch import nn

from qcardia_models.models.building_blocks import Decoder, Encoder


class UNet2d(nn.Module):
    """2D U-Net with segmentation outputs at one or more resolutions.

    Attributes:
        encoder: The encoder module.
        decoder: The decoder module.
    """

    def __init__(
        self,
        nr_input_channels: int,
        channels_list: Sequence[int],
        nr_output_classes: int,
        nr_output_scales: int = 1,
    ) -> None:
        """Initializes the U-Net.

        Args:
            nr_input_channels: The number of channels of the input image.
            channels_list: The number of output channels of each encoder block, from the
                highest to the lowest resolution. The decoder uses the same numbers in
                reverse order.
            nr_output_classes: The number of output classes of the segmentation.
            nr_output_scales: The number of output resolutions, starting at the highest
                resolution, at most len(channels_list). 0 gives all resolutions, and a
                negative value -n gives all resolutions except the n lowest, with a
                minimum of 1. Defaults to 1.
        """
        super().__init__()
        self.encoder = Encoder(nr_input_channels, channels_list)
        self.decoder = Decoder(channels_list[::-1], nr_output_classes, nr_output_scales)

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        """Calculates the segmentation logits of the input images.

        Args:
            x: The input images, shape (N, nr_input_channels, H, W), with H and W
                divisible by 2^(len(channels_list) - 1).

        Returns:
            The logits at each output resolution, highest resolution first. Output k has
            shape (N, nr_output_classes, H / 2^k, W / 2^k).
        """
        # The decoder expects the encoder features with the lowest resolution first.
        encoder_features = self.encoder(x)[::-1]
        decoder_outputs = self.decoder(encoder_features[0], encoder_features[1:])
        return decoder_outputs

    def set_encoder_requires_grad(self, requires_grad: bool) -> None:  # noqa: FBT001
        """Sets requires_grad of all encoder parameters.

        Use it to freeze or unfreeze the encoder during training.

        Args:
            requires_grad: The value to set requires_grad to.
        """
        for param in self.encoder.parameters():
            param.requires_grad = requires_grad
