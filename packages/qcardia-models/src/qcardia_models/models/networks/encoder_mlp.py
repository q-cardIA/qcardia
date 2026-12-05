"""2D U-Net encoder with a multilayer perceptron projection head for pretraining.

The encoder is pretrained with a contrastive loss, for example NTXentLoss, for use in
UNet2d.

Typical usage example::

  model = EncoderMLP2d(
      nr_input_channels=1,
      encoder_channels_list=[32, 64, 128, 256, 512],
      mlp_channels_list=[512, 512, 512],
  )
  features = model(images)  # shape (N, 512)
  loss = NTXentLoss()(features, labels)
"""

from collections.abc import Sequence

import torch
from torch import nn

from qcardia_models.models.building_blocks import Encoder, MultiLayerPerceptron


class EncoderMLP2d(nn.Module):
    """2D U-Net encoder with a multilayer perceptron (MLP) projection head.

    The deepest encoder features are reduced to a feature vector with global average
    pooling and flattening, and the MLP projects this vector to the output features.

    Attributes:
        encoder: The U-Net encoder module.
        pooling: The global average pooling module.
        mlp: The MLP projection head module.
    """

    def __init__(
        self,
        nr_input_channels: int,
        encoder_channels_list: Sequence[int],
        mlp_channels_list: Sequence[int],
        mlp_relu_slope: float = 0.0,
    ) -> None:
        """Initializes the encoder and the MLP.

        Args:
            nr_input_channels: The number of channels of the input image.
            encoder_channels_list: The number of output channels of each encoder block.
            mlp_channels_list: The output size of each MLP layer. The last value is the
                size of the output feature vector.
            mlp_relu_slope: The negative slope of the Leaky ReLU activations between the
                MLP layers. Defaults to 0.0, which is a standard ReLU.
        """
        super().__init__()
        self.encoder = Encoder(nr_input_channels, encoder_channels_list)
        self.pooling = nn.AdaptiveAvgPool2d((1, 1))
        self.mlp = MultiLayerPerceptron(
            input_feature_size=encoder_channels_list[-1],
            output_feature_size_list=mlp_channels_list,
            relu_slope=mlp_relu_slope,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Calculates the feature vectors of the input images.

        Args:
            x: The input images, shape (N, nr_input_channels, H, W).

        Returns:
            The feature vectors, shape (N, mlp_channels_list[-1]).
        """
        encoder_features = self.encoder(x)[-1]  # get deepest encoder features only
        pooled_features = self.pooling(encoder_features)  # global average pooling
        flat_features = torch.flatten(pooled_features, start_dim=1)  # flatten features
        return self.mlp(flat_features)
