"""Early stopping and multi-scale loss for model training.

Typical usage example::

  loss_function = MultiScaleLoss(DiceCELoss(0.5, 0.5, [0.0, 1.0, 1.0, 1.0]))
  early_stopper = EarlyStopper(patience=4, min_delta=0.001)
  for epoch in range(nr_epochs):
      # outputs: list of predicted logits, highest resolution first
      loss, cross_entropy, dice = loss_function(outputs, labels)
      ...
      if early_stopper.early_stop(validation_loss):
          break
"""

from collections.abc import Sequence

import numpy as np
import torch
from torch import nn


class EarlyStopper:
    """Early stopping to prevent overfitting during model training.

    An epoch has no improvement when its validation loss is more than min_delta above
    the minimum validation loss. Training stops after patience epochs with no
    improvement since the last new minimum.

    Note: An epoch with a validation loss between the minimum and the minimum plus
    min_delta does not change the counter.

    Attributes:
        patience: An integer number of epochs with no improvement after which training
            stops.
        min_delta: A float tolerance above the minimum validation loss.
        counter: An integer number of epochs with no improvement since the last new
            minimum.
        min_validation_loss: A float with the minimum validation loss so far.
    """

    def __init__(self, patience: int = 2, min_delta: float = 0) -> None:
        """Initializes the early stopper.

        Args:
            patience: The number of epochs with no improvement after which training
                stops. Defaults to 2.
            min_delta: The tolerance above the minimum validation loss. Defaults to 0.
        """
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.min_validation_loss = np.inf

    def early_stop(self, validation_loss: float) -> bool:
        """Updates the state with a validation loss and checks if training should stop.

        Args:
            validation_loss: The validation loss of the current epoch.

        Returns:
            True if training should stop, else False.
        """
        # TODO: https://github.com/q-cardIA/qcardia/issues/79 - Early stopping seems
        # unnecessary and is implemented weirdly; epochs within min_delta above the
        # minimum do not change the counter.
        if validation_loss < self.min_validation_loss:
            self.min_validation_loss = validation_loss
            self.counter = 0
        elif validation_loss > (self.min_validation_loss + self.min_delta):
            self.counter += 1
            if self.counter >= self.patience:
                return True
        return False


class MultiScaleLoss(nn.Module):
    """Multi-scale loss for segmentation models with outputs at multiple resolutions.

    The loss at scale i has the weight 2^-i, and the weights are normalized to sum to 1.
    The labels are downsampled with nearest-exact interpolation to the size of each
    output.

    Attributes:
        loss_function: The loss module applied at each scale.
    """

    def __init__(self, loss_function: nn.Module) -> None:
        """Initializes the multi-scale loss.

        Args:
            loss_function: The loss module to apply at each scale, for example
                DiceCELoss.
        """
        super().__init__()
        self.loss_function = loss_function

    def forward(
        self, outputs: Sequence[torch.Tensor], labels: torch.Tensor
    ) -> torch.Tensor:
        """Calculates the weighted sum of the losses at all scales.

        Args:
            outputs: The predicted masks, highest resolution first, each of shape
                ``(N, C, *spatial)``.
            labels: The ground truth masks at the resolution of outputs[0], shape
                ``(N, C, *spatial)``.

        Returns:
            A tensor with the weighted sum of the losses, of the same shape as the
            output of loss_function.
        """
        # Calculate the loss for the highest resolution output.
        loss = self.loss_function(outputs[0], labels)
        nr_outputs = len(outputs)

        # If there are lower resolution outputs, calculate the loss for each of them.
        if nr_outputs > 1:
            scale_factors = 2.0 ** -torch.arange(nr_outputs)
            loss_weights = scale_factors / torch.sum(scale_factors)
            loss *= loss_weights[0]
            for i in range(1, nr_outputs):
                # Downsample the labels to match the size of the current output.
                downsampled_labels = torch.nn.functional.interpolate(
                    labels, size=outputs[i].shape[2:], mode="nearest-exact"
                )
                loss += (
                    self.loss_function(outputs[i], downsampled_labels) * loss_weights[i]
                )
        return loss
