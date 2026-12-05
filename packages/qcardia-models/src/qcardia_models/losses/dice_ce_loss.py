"""Dice and combined Dice/cross-entropy losses for segmentation models.

The losses compare predicted segmentation masks with one-hot ground truth masks.

Typical usage example for 2D data::

  loss_function = DiceCELoss(
      cross_entropy_loss_weight=0.5,
      dice_loss_weight=0.5,
      dice_classes_weights=[0.0, 1.0, 1.0, 1.0],
  )
  # outputs: logits, shape (N, C, H, W)
  # labels: one-hot ground truth masks, same shape as outputs
  loss, cross_entropy, dice = loss_function(outputs, labels)
  loss.backward()
"""

from collections.abc import Sequence

import torch
from torch import nn


class DiceLoss(nn.Module):
    """Dice loss for semantic segmentation tasks.

    The Dice coefficient 2 * sum(A * B) / (sum(A) + sum(B)) measures the overlap of the
    predicted and ground truth masks A and B. The loss is 1 minus the Dice coefficient,
    weighted by class, summed over the classes, and averaged over the batch.

    Attributes:
        class_weights: A tensor of the normalized class weights, moved to the GPU of the
            predicted masks when these are on a GPU.
        logits_to_probabilities: A flag indicating whether to convert the output logits
            to probabilities.
        smooth: A small float constant added to prevent division by zero.
    """

    def __init__(
        self,
        class_weights: Sequence[float],
        *,
        logits_to_probabilities: bool = True,
        smooth: float = 1e-5,
    ) -> None:
        """Initializes the Dice loss with normalized class weights.

        Args:
            class_weights: A sequence of weights for each class in the segmentation. The
                weights are normalized to sum to 1.
            logits_to_probabilities: A flag indicating whether to convert the output
                logits to probabilities, with a sigmoid for one class and a softmax
                otherwise. Defaults to True.
            smooth: A small constant added to the numerator and denominator of the Dice
                coefficient to prevent division by zero. Defaults to 1e-5.
        """
        super().__init__()
        weights = torch.tensor(class_weights)
        # Normalize the class weights to sum to 1.
        self.class_weights = (weights / torch.sum(weights)).unsqueeze(0)
        self.logits_to_probabilities = logits_to_probabilities
        self.smooth = smooth

    def forward(self, outputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Calculates the Dice loss for the given predicted and ground truth masks.

        Args:
            outputs: The predicted masks, shape ``(N, C, *spatial)``. Logits if
                logits_to_probabilities is True, else probabilities.
            targets: The one-hot ground truth masks, same shape as outputs.

        Returns:
            A scalar tensor with the Dice loss.
        """
        if outputs.get_device() >= 0:
            # Move the class weights to the GPU of the predicted masks.
            self.class_weights = self.class_weights.to(outputs.device)
        if self.logits_to_probabilities:
            if self.class_weights.shape[1] == 1:
                outputs = torch.sigmoid(outputs)  # binary classification.
            else:
                outputs = torch.softmax(outputs, 1)  # multiclass classification.

        sum_dim = torch.arange(2, len(outputs.shape)).tolist()
        intersection = torch.sum(outputs * targets, dim=sum_dim)
        outputs = torch.sum(outputs, dim=sum_dim)
        targets = torch.sum(targets, dim=sum_dim)

        # The smoothing constant prevents division by zero.
        dice = (2.0 * intersection + self.smooth) / (outputs + targets + self.smooth)
        loss = torch.sum((1.0 - dice) * self.class_weights)  # multiply by class weights
        return loss / outputs.shape[0]


class DiceCELoss(nn.Module):
    """Combined Dice and cross-entropy loss for semantic segmentation tasks.

    The loss is cross_entropy_weight * cross-entropy loss + dice_weight * Dice loss.

    Attributes:
        cross_entropy_weight: A float weight to apply to the cross-entropy loss.
        cross_entropy_loss: The cross-entropy loss module.
        dice_weight: A float weight to apply to the Dice loss.
        dice_loss: The Dice loss module.
    """

    def __init__(
        self,
        cross_entropy_loss_weight: float,
        dice_loss_weight: float,
        dice_classes_weights: Sequence[float],
        dice_smooth: float = 1e-5,
    ) -> None:
        """Initializes the combined Dice and cross-entropy loss.

        Args:
            cross_entropy_loss_weight: The weight to apply to the cross-entropy loss.
            dice_loss_weight: The weight to apply to the Dice loss.
            dice_classes_weights: The weights to apply to each class in the Dice loss
                calculation. The weights are normalized to sum to 1.
            dice_smooth: The smoothing factor to use in the Dice loss calculation.
                Defaults to 1e-5.
        """
        super().__init__()
        self.cross_entropy_weight = cross_entropy_loss_weight
        self.cross_entropy_loss = nn.CrossEntropyLoss()

        self.dice_weight = dice_loss_weight
        self.dice_loss = DiceLoss(
            dice_classes_weights,
            logits_to_probabilities=True,
            smooth=dice_smooth,
        )

    def forward(self, outputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Calculates the combined Dice and cross-entropy loss.

        Args:
            outputs: The predicted logits, shape ``(N, C, *spatial)``.
            targets: The one-hot ground truth masks, same shape as outputs.

        Returns:
            A tensor of shape (3,) with the combined, cross-entropy and Dice loss.
        """
        cross_entropy = self.cross_entropy_loss(outputs, targets)
        dice = self.dice_loss(outputs, targets)
        total = cross_entropy * self.cross_entropy_weight + dice * self.dice_weight
        return torch.cat([total.reshape(1), cross_entropy.reshape(1), dice.reshape(1)])
