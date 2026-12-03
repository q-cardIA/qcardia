"""Building blocks for U-Net and encoder-MLP networks.

Typical usage example::

  encoder = Encoder(input_channels=1, channels=[32, 64, 128])
  decoder = Decoder(channels=[128, 64, 32], num_classes=4)
  features = encoder(images)[::-1]  # lowest resolution first
  outputs = decoder(features[0], features[1:])  # logits, highest resolution first
"""

from collections.abc import Sequence

import torch
from torch import nn


class Block(nn.Module):
    """Basic convolutional building block of the U-Net.

    The block has two 3x3 convolutions, each followed by batch normalization and a Leaky
    ReLU activation with a negative slope of 0.01.

    Attributes:
        conv1: The first convolutional layer module.
        bn1: The batch normalization module after the first convolutional layer.
        conv2: The second convolutional layer module.
        bn2: The batch normalization module after the second convolutional layer.
        lrelu: The Leaky ReLU activation module.
    """

    def __init__(
        self, input_channels: int, output_channels: int, initial_stride: int = 1
    ) -> None:
        """Initializes the block.

        Args:
            input_channels: The number of input channels of the block.
            output_channels: The number of output channels of the block.
            initial_stride: The stride of the first convolutional layer. A stride of 2
                halves the resolution. Defaults to 1.
        """
        super().__init__()
        self.conv1 = nn.Conv2d(
            input_channels,
            output_channels,
            kernel_size=3,
            stride=initial_stride,
            padding=1,
        )
        self.bn1 = nn.BatchNorm2d(output_channels)
        self.conv2 = nn.Conv2d(
            output_channels, output_channels, kernel_size=3, stride=1, padding=1
        )
        self.bn2 = nn.BatchNorm2d(output_channels)
        self.lrelu = nn.LeakyReLU(0.01)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Performs the forward pass of the block.

        Args:
            x: The input features, shape (N, input_channels, H, W).

        Returns:
            The output features, shape (N, output_channels, H / s, W / s), with s the
            initial_stride.
        """
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.lrelu(x)

        x = self.conv2(x)
        x = self.bn2(x)
        x = self.lrelu(x)

        return x


class Encoder(nn.Module):
    """Encoder of the U-Net.

    The encoder is a series of blocks, where each block after the first halves the
    resolution with a stride-2 convolution.

    Attributes:
        enc_blocks: The list module of the encoder blocks.
    """

    def __init__(self, input_channels: int, channels: Sequence[int]) -> None:
        """Initializes the encoder.

        Args:
            input_channels: The number of channels of the input image.
            channels: The number of output channels of each encoder block, from the
                highest to the lowest resolution.
        """
        super().__init__()
        blocks = [Block(input_channels, channels[0], 1)] + [
            Block(channels[i], channels[i + 1], 2) for i in range(len(channels) - 1)
        ]
        self.enc_blocks = nn.ModuleList(blocks)

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        """Performs the forward pass for all blocks in the encoder.

        Args:
            x: The input images, shape (N, input_channels, H, W).

        Returns:
            The output features of each encoder block, highest resolution first, where
            item k has shape (N, channels[k], H / 2^k, W / 2^k).
        """
        features = []
        for block in self.enc_blocks:
            x = block(x)
            features.append(x)  # save features to concatenate to decoder blocks
        return features


class Decoder(nn.Module):
    """Decoder of the U-Net.

    Each decoder step doubles the resolution with a transposed convolution, concatenates
    the encoder features of the same resolution, and applies a block. A 1x1 convolution
    gives the logits at each output resolution.

    Attributes:
        nr_blocks: An integer number of resolution levels, equal to len(channels).
        upconvs: The list module of the transposed convolutions.
        dec_blocks: The list module of the decoder blocks.
        output_convs: The list module of the 1x1 output convolutions, lowest resolution
            first.
        output_threshold_idx: An integer index of the first decoder step that gives an
            output.
    """

    def __init__(
        self,
        channels: Sequence[int],
        num_classes: int,
        nr_output_scales: int = 1,
    ) -> None:
        """Initializes the decoder.

        Args:
            channels: The number of channels at each resolution level, from the lowest
                to the highest resolution. This is the reversed channels list of the
                encoder.
            num_classes: The number of output classes of the segmentation.
            nr_output_scales: The number of output resolutions, starting at the highest
                resolution, at most len(channels). 0 gives all resolutions, and a
                negative value -n gives all resolutions except the n lowest, with a
                minimum of 1. Defaults to 1.
        """
        super().__init__()

        self.nr_blocks = len(channels)
        self.upconvs = nn.ModuleList(
            [
                nn.ConvTranspose2d(
                    channels[i - 1], channels[i], kernel_size=2, stride=2
                )
                for i in range(1, self.nr_blocks)
            ]
        )

        # Each decoder block has twice as many input channels, because the upsampled
        # features are concatenated with the encoder features of the same resolution.
        self.dec_blocks = nn.ModuleList(
            [Block(2 * channels[i], channels[i]) for i in range(1, self.nr_blocks)]
        )

        if nr_output_scales == 0:
            nr_output_convs = self.nr_blocks
        elif nr_output_scales > 0:
            nr_output_convs = min(self.nr_blocks, nr_output_scales)
        else:
            nr_output_convs = max(1, self.nr_blocks + nr_output_scales)

        self.output_convs = nn.ModuleList(
            [
                nn.Conv2d(channels[self.nr_blocks - i], num_classes, 1)
                for i in range(nr_output_convs, 0, -1)
            ]
        )
        self.output_threshold_idx = self.nr_blocks - nr_output_convs

    def forward(
        self, x: torch.Tensor, encoder_features: Sequence[torch.Tensor]
    ) -> list[torch.Tensor]:
        """Performs the forward pass for all blocks in the decoder.

        Args:
            x: The lowest-resolution encoder features, shape (N, channels[0], h, w).
            encoder_features: The other encoder features, lowest resolution first, where
                item i has shape (N, channels[i + 1], h * 2^(i + 1), w * 2^(i + 1)).

        Returns:
            The logits at each output resolution, highest resolution first, each with
            num_classes channels.
        """
        outputs = []
        for i in range(self.nr_blocks - 1):
            if i >= self.output_threshold_idx:
                outputs.append(self.output_convs[i - self.output_threshold_idx](x))

            # Upsample with a transposed convolution.
            x = self.upconvs[i](x)

            # Concatenate the encoder features of the same resolution (skip connection).
            x = torch.cat([x, encoder_features[i]], dim=1)
            x = self.dec_blocks[i](x)

        # Output at the highest resolution.
        outputs.append(self.output_convs[-1](x))

        return outputs[::-1]


class MultiLayerPerceptron(nn.Module):
    """Multilayer perceptron (MLP) of fully connected layers.

    A Leaky ReLU activation is applied between the layers, and not after the last layer.

    Attributes:
        mlp: The sequential module of the layers and activations.
    """

    def __init__(
        self,
        input_feature_size: int,
        output_feature_size_list: Sequence[int],
        relu_slope: float = 0.0,
    ) -> None:
        """Initializes the MLP.

        Args:
            input_feature_size: The size of the input feature vector.
            output_feature_size_list: The output size of each layer. The last value is
                the output size of the MLP.
            relu_slope: The negative slope of the Leaky ReLU activations. Defaults to
                0.0, which is a standard ReLU.
        """
        super().__init__()
        layers = [nn.Linear(input_feature_size, output_feature_size_list[0])]
        for i in range(1, len(output_feature_size_list)):
            layers.append(nn.LeakyReLU(negative_slope=relu_slope))
            layers.append(
                nn.Linear(output_feature_size_list[i - 1], output_feature_size_list[i])
            )

        self.mlp = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Performs the forward pass of the MLP.

        Args:
            x: The input feature vectors, shape (N, input_feature_size).

        Returns:
            The output feature vectors, shape (N, output_feature_size_list[-1]).
        """
        return self.mlp(x)
