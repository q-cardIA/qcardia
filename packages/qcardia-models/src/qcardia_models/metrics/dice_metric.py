"""Dice metric for evaluating segmentation models.

Typical usage example for 2D data::

  dice_metric = DiceMetric(included_class_idxs=[1, 2, 3])
  # outputs: logits, shape (N, C, H, W)
  # labels: one-hot ground truth masks, same shape as outputs
  dice_scores = dice_metric(outputs, labels)  # one value per included class
"""

from collections.abc import Sequence

import torch
from torch import nn


class DiceMetric(nn.Module):
    """Dice coefficient metric for segmentation masks.

    The predicted masks are converted to one-hot masks with an argmax over the classes.
    For each sample and included class, the Dice coefficient of the predicted and ground
    truth masks A and B is 2 * sum(A * B) / (sum(A) + sum(B)). It is 1.0 if both masks
    are empty, and 0.0 if only one mask is empty. The Dice coefficients are averaged
    over the batch.

    Attributes:
        included_class_idxs: A sequence of integer indices of the classes to include.
    """

    def __init__(self, included_class_idxs: Sequence[int]) -> None:
        """Initializes the Dice metric.

        Args:
            included_class_idxs: The indices of the classes to include.
        """
        super().__init__()
        self.included_class_idxs = included_class_idxs

    def forward(self, outputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Calculates the Dice coefficient of each included class.

        Args:
            outputs: The predicted logits or probabilities, shape ``(N, C, *spatial)``.
            targets: The one-hot ground truth masks, same shape as outputs.

        Returns:
            A tensor of shape (len(included_class_idxs),) with the Dice coefficient of
            each included class.
        """
        # Get the predicted class indices by taking the argmax of the predicted masks.
        class_idx_preds = torch.argmax(outputs, dim=1, keepdim=True)

        # Convert the predicted class indices to one-hot vectors.
        outputs = torch.scatter(torch.zeros_like(outputs), 1, class_idx_preds, 1.0)

        # Only include the specified classes in the calculation.
        outputs = outputs[:, self.included_class_idxs, ...]
        targets = targets[:, self.included_class_idxs, ...]

        # Sum over all spatial dimensions, for each sample and class. After this,
        # outputs and targets contain the mask sums.
        sum_dim = torch.arange(2, len(outputs.shape)).tolist()
        intersection = torch.sum(outputs * targets, dim=sum_dim)
        outputs = torch.sum(outputs, dim=sum_dim)
        targets = torch.sum(targets, dim=sum_dim)
        dice = (2.0 * intersection) / (outputs + targets)

        # Handle the case where both outputs and targets are 0.
        dice[(outputs == 0.0) & (targets == 0.0)] = 1.0

        # Handle the case where only one of outputs and targets is 0.
        dice[(outputs == 0.0) ^ (targets == 0.0)] = 0.0

        return torch.mean(dice, dim=0)
