"""2D U-Net encoder with an MLP head, for pretraining and for classification.

EncoderMLP2d is pretrained with a contrastive loss, for example NTXentLoss, for use in
UNet2d. EncoderMLP2dClassifier adds a Leaky ReLU activation and one or more linear
classification heads to an EncoderMLP2d backbone.

Typical usage example::

  model = EncoderMLP2d(
      nr_input_channels=1,
      encoder_channels_list=[32, 64, 128, 256, 512],
      mlp_channels_list=[512, 512, 512],
  )
  features = model(images)  # shape (N, 512)
  loss = NTXentLoss()(features, labels)

  classifier = EncoderMLP2dClassifier(
      nr_input_channels=1,
      encoder_channels_list=[32, 64, 128, 256, 512],
      mlp_channels_list=[512, 512, 512],
      nr_head_classes=[10, 4],
  )
  first_logits, second_logits = classifier(images)  # shapes (N, 10) and (N, 4)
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
        """Initialize the encoder and the MLP.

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
        """Calculate the feature vectors of the input images.

        Args:
            x: The input images, shape (N, nr_input_channels, H, W).

        Returns:
            The feature vectors, shape (N, mlp_channels_list[-1]).
        """
        encoder_features = self.encoder(x)[-1]  # get deepest encoder features only
        pooled_features = self.pooling(encoder_features)  # global average pooling
        flat_features = torch.flatten(pooled_features, start_dim=1)  # flatten features
        return self.mlp(flat_features)


class EncoderMLP2dClassifier(nn.Module):
    """EncoderMLP2d backbone with one or more separate linear classification heads.

    A Leaky ReLU activation is applied to the feature vectors from the backbone. All
    classification heads get the same activated feature vectors.

    Attributes:
        backbone: The EncoderMLP2d module that calculates the feature vectors.
        feature_activation: The Leaky ReLU activation between the last MLP layer and
            the classification heads.
        return_list: True if forward returns a list of logits tensors, also for one
            head. False if nr_head_classes is an int, then forward returns one tensor.
        classification_heads: The linear classification heads, one for each value of
            nr_head_classes.
    """

    def __init__(
        self,
        nr_input_channels: int,
        encoder_channels_list: Sequence[int],
        mlp_channels_list: Sequence[int],
        nr_head_classes: int | Sequence[int],
        mlp_relu_slope: float = 0.0,
    ) -> None:
        """Initialize the backbone, the activation and the classification heads.

        Args:
            nr_input_channels: The number of channels of the input image.
            encoder_channels_list: The number of output channels of each encoder block.
            mlp_channels_list: The output size of each MLP layer. The last value is the
                size of the feature vector that goes into the classification heads.
            nr_head_classes: The number of classes of the one classification head, or
                a sequence with the number of classes of each classification head. With
                a sequence, forward returns a list, also if it has only one value.
            mlp_relu_slope: The negative slope of the Leaky ReLU activations between the
                MLP layers and between the last MLP layer and the classification heads.
                Defaults to 0.0, which is a standard ReLU.
        """
        super().__init__()
        self.backbone = EncoderMLP2d(
            nr_input_channels=nr_input_channels,
            encoder_channels_list=encoder_channels_list,
            mlp_channels_list=mlp_channels_list,
            mlp_relu_slope=mlp_relu_slope,
        )

        # Activation between the final MLP linear layer and the classification head(s).
        self.feature_activation = nn.LeakyReLU(negative_slope=mlp_relu_slope)

        self.return_list = not isinstance(nr_head_classes, int)

        # Repeat isinstance so that type checkers narrow nr_head_classes. They cannot
        # narrow it with the return_list attribute.
        if isinstance(nr_head_classes, int):
            nr_head_classes = [nr_head_classes]

        if len(nr_head_classes) == 0:
            msg = "nr_head_classes must contain at least one value."
            raise ValueError(msg)

        self.classification_heads = nn.ModuleList(
            [
                nn.Linear(mlp_channels_list[-1], nr_classes)
                for nr_classes in nr_head_classes
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor | list[torch.Tensor]:
        """Get the logits of each classification head for a batch of images.

        Args:
            x: The input images, shape (N, nr_input_channels, H, W).

        Returns:
            The logits, shape (N, nr_classes), if nr_head_classes is an int. If
            nr_head_classes is a sequence, a list with one such tensor for each
            classification head.
        """
        features = self.feature_activation(self.backbone(x))

        logits = [
            classification_head(features)
            for classification_head in self.classification_heads
        ]

        if self.return_list:
            return logits

        return logits[0]
