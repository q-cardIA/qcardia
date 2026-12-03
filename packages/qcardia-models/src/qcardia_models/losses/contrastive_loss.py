"""Normalized temperature-scaled cross-entropy (NT-Xent) loss for contrastive learning.

Typical usage example::

  loss_function = NTXentLoss(temperature=0.1, threshold=0.1)
  # features: shape (2 * batch_size, feature_size), features 2k and 2k + 1 come from
  # two augmentations of the same image
  # labels: shape (2 * batch_size,), or None for the unsupervised loss
  loss = loss_function(features, labels)
  loss.backward()
"""

from __future__ import annotations

import torch
from torch import nn


class NTXentLoss(nn.Module):
    """Supervised or unsupervised NT-Xent loss.

    Normalized temperature-scaled cross-entropy (NT-Xent) loss, which supports the
    unsupervised loss of SimCLR (https://arxiv.org/abs/2002.05709) and the supervised
    (live) loss of Positional Contrastive Learning (https://arxiv.org/abs/2106.09157).
    For each feature i, the loss is the mean of -log(exp(s_ij) / sum_k exp(s_ik)) over
    its positive pairs j, with s the cosine similarity divided by the temperature and k
    all other features. The loss is averaged over the features.

    Attributes:
        temperature: A float temperature that scales the cosine similarities.
        threshold: A float label deviation below which two features are a positive pair,
            or None for the unsupervised loss only.
        cyclic_relative_labels: A flag indicating whether the labels are cyclic on the
            interval [0, 1].
        cosine_similarity: The cosine similarity module.
    """

    def __init__(
        self,
        temperature: float = 0.07,
        threshold: float | None = 0.1,
        *,
        cyclic_relative_labels: bool = False,
    ) -> None:
        """Initializes the NT-Xent loss.

        Args:
            temperature: The temperature that scales the cosine similarities. Defaults
                to 0.07.
            threshold: The label deviation below which two features are a positive pair
                in the supervised loss. None allows only the unsupervised loss, and
                labels then cause an error. Defaults to 0.1.
            cyclic_relative_labels: A flag indicating whether the labels are cyclic on
                the interval [0, 1], so that 0 and 1 are equal. Defaults to False.
        """
        super().__init__()
        self.threshold = threshold
        self.temperature = temperature
        self.cyclic_relative_labels = cyclic_relative_labels
        self.cosine_similarity = nn.CosineSimilarity(dim=-1)

    def forward(
        self, features: torch.Tensor, labels: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Calculates the supervised or unsupervised NT-Xent loss.

        Without labels, the features 2k and 2k + 1 must come from two augmentations of
        the same image, and these are the only positive pairs. With labels, all pairs of
        different features with a label deviation below the threshold are positive
        pairs. Each feature must have at least one positive pair.

        Args:
            features: The features, shape (2 * batch_size, feature_size), with
                batch_size the number of original images.
            labels: The labels for the supervised loss, shape (2 * batch_size,), or None
                for the unsupervised loss. Defaults to None.

        Returns:
            A scalar tensor with the loss.
        """
        nr_features = features.shape[0]

        # The self-contrast mask prevents that features are positive pairs with
        # themselves.
        self_contrast_mask = 1.0 - torch.eye(nr_features, device=features.device)

        # The positive pair mask is a symmetric matrix of shape
        # (2 * batch_size, 2 * batch_size), with 1 for positive pairs and 0 for negative
        # pairs. It is fixed for the unsupervised loss and calculated from the labels
        # for the supervised loss.

        # Unsupervised contrastive loss (SimCLR).
        if labels is None:
            # Each feature and its augmented version are a positive pair. The mask is
            # the identity matrix with every 2x2 block flipped:
            # [[0, 1, 0, 0, 0, 0],
            #  [1, 0, 0, 0, 0, 0],
            #  [0, 0, 0, 1, 0, 0],
            #  [0, 0, 1, 0, 0, 0],
            #  [0, 0, 0, 0, 0, 1],
            #  [0, 0, 0, 0, 1, 0]]
            # The augmented versions of the same image are the only positive pairs in
            # SimCLR, and the qcardia-data pipeline always gives them in the same order.
            # The pattern is therefore always the same and can be hardcoded.
            pattern = torch.zeros(nr_features - 1, device=features.device)
            pattern[::2] = 1  # pattern [1, 0, 1, 0, ..., 1, 0, 1] next to the diagonal
            positive_pair_mask = torch.diag(pattern, 1) + torch.diag(pattern, -1)

        # Supervised contrastive loss (Positional Contrastive Learning).
        else:
            labels = labels.unsqueeze(-1)
            deviation = torch.abs(
                labels.T.repeat(nr_features, 1) - labels.repeat(1, nr_features)
            )  # label deviation matrix for all feature pairs

            if self.cyclic_relative_labels:
                # The labels are cyclic, so 0.0 and 1.0 are equal. The deviation is the
                # shorter distance around the cycle, e.g. making labels 0.02 and 0.95
                # result in a deviation of 0.07 instead of 0.93.
                deviation = torch.minimum(deviation, 1.0 - deviation)

            # Only pairs with a label deviation below the threshold are positive pairs.
            positive_pair_mask = (
                deviation < self.threshold
            ).float() * self_contrast_mask

        # Scaled cosine similarity matrix for all feature pairs.
        scaled_similarities = (
            self.cosine_similarity(features.unsqueeze(1), features.unsqueeze(0))
            / self.temperature
        )

        # Exponentials of the scaled cosine similarities, with the similarity of each
        # feature with itself set to zero.
        masked_exp_similarities = torch.exp(scaled_similarities) * self_contrast_mask

        # Simplify `log(exp(scaled_similarities) / sum(masked_exp_similarities))` to
        # `scaled_similarities - log(sum(masked_exp_similarities))` with
        # `log(a / b) = log(a) - log(b)` and `log(exp(a)) = a`.
        feature_pair_losses = scaled_similarities - torch.log(
            masked_exp_similarities.sum(1, keepdim=True)
        )  # matrix of (negative) losses for all feature pairs

        # Set the losses of negative pairs to zero.
        pos_feature_pair_losses = feature_pair_losses * positive_pair_mask

        # Mean loss of each feature: the sum of its positive pair losses divided by its
        # number of positive pairs.
        feature_losses = pos_feature_pair_losses.sum(1) / positive_pair_mask.sum(1)

        # Mean loss of the batch, with the sign changed to make it a minimization
        # problem.
        return -feature_losses.mean()
