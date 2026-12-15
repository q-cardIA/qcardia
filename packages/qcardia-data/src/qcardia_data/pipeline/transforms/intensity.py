from copy import deepcopy

import numpy as np
import torch
from monai.config import KeysCollection
from monai.transforms import MapTransform, RandomizableTransform


def _replace_near_zero(value: float | torch.Tensor, eps: float) -> float | torch.Tensor:
    """Replace values near zero with 1.0, to prevent NaN when dividing by the value.

    Args:
        value: A scalar (e.g. a saved meta dict value or a fixed setting) or a tensor
            (e.g. calculated per channel).
        eps: The threshold. Values with an absolute value below eps are replaced.

    Returns:
        The value with near-zero values replaced, of the same type as the input.
    """
    if isinstance(value, torch.Tensor):
        return torch.where(torch.abs(value) < eps, 1.0, value)
    return 1.0 if abs(value) < eps else value


class StandardizeIntensityd(MapTransform):
    """Standardization of image intensities to zero mean and unit variance.

    The mean and standard deviation are the saved values in the meta dict (e.g. of the
    original uncropped image), or are calculated from the current image, either over
    all channels or per channel. A standard deviation near zero is replaced with 1.0 to
    prevent NaN values. With the saved values, the saved min_intensity and max_intensity
    in the meta dict are standardized in the same way. Otherwise, they are set to the
    min and max of the standardized image.

    Attributes:
        use_saved_mean_std: A flag indicating whether to use the saved mean_intensity
            and std_intensity in the meta dict.
        per_channel: A flag indicating whether to calculate the mean and standard
            deviation per channel.
        eps: A float threshold. A standard deviation with an absolute value below eps
            is replaced with 1.0.
    """

    def __init__(
        self,
        keys: KeysCollection,
        allow_missing_keys: bool = False,
        use_saved_mean_std: bool = False,
        *,
        per_channel: bool = False,
    ) -> None:
        """Initialize the transform.

        Args:
            keys: The keys of the images to standardize.
            allow_missing_keys: A flag indicating whether to ignore keys that are not
                in the data dictionary. Defaults to False.
            use_saved_mean_std: A flag indicating whether to use the saved
                mean_intensity and std_intensity in the meta dict, in place of values
                calculated from the current image. Defaults to False.
            per_channel: A flag indicating whether to calculate the mean and standard
                deviation per channel. Defaults to False.

        Raises:
            NotImplementedError: If use_saved_mean_std and per_channel are both True,
                because the saved values are scalars.
        """
        super().__init__(keys, allow_missing_keys)
        self.use_saved_mean_std = use_saved_mean_std
        self.per_channel = per_channel
        self.eps = 1e-6

        if use_saved_mean_std and per_channel:
            # Saved mean/std values are expected to be scalars and are handled as such.
            msg = "Using saved values per channel is not yet implemented."
            raise NotImplementedError(msg)

    def __call__(self, data):
        d = deepcopy(data)
        for key in self.key_iterator(d):
            if self.use_saved_mean_std:
                mean = d[f"{key}_meta_dict"]["mean_intensity"]
                std = d[f"{key}_meta_dict"]["std_intensity"]
            elif self.per_channel:
                dim = tuple(range(1, d[key].ndim))  # reduce all but 0 (channel dim)
                added_dims = [None] * (d[key].ndim - 1)  # dims to add to match image
                mean = torch.mean(d[key], dim=dim)[:, *added_dims]
                std = torch.std(d[key], dim=dim)[:, *added_dims]
            else:
                mean = torch.mean(d[key])
                std = torch.std(d[key])

            std = _replace_near_zero(std, self.eps)

            d[key] = (d[key] - mean) / std

            if self.use_saved_mean_std:  # update original (higher image level) min/max
                d[f"{key}_meta_dict"]["min_intensity"] = (
                    d[f"{key}_meta_dict"]["min_intensity"] - mean
                ) / std
                d[f"{key}_meta_dict"]["max_intensity"] = (
                    d[f"{key}_meta_dict"]["max_intensity"] - mean
                ) / std
            else:  # find new current image min/max intensity values
                d[f"{key}_meta_dict"]["min_intensity"] = torch.min(d[key]).item()
                d[f"{key}_meta_dict"]["max_intensity"] = torch.max(d[key]).item()

        return d


class NormalizeIntensityd(MapTransform):
    """Linear mapping of image intensities from a source range to a target range.

    The source min and max come from one of these:

    - The saved min_intensity and max_intensity in the meta dict (e.g. of the original
      uncropped image), if use_saved_min_max is True.
    - The fixed source_min and source_max values.
    - The min and max of the current image, either over all channels or per channel,
      for a source_min or source_max that is None.

    A source range near zero is replaced with 1.0 to prevent NaN values. With the saved
    values, the saved min_intensity and max_intensity in the meta dict are mapped in the
    same way. Otherwise, they are set to the min and max of the normalized image.

    Attributes:
        target_min: The float intensity that the source min maps to.
        target_max: The float intensity that the source max maps to.
        source_min: The float intensity that maps to target_min, or None to calculate
            it from the current image.
        source_max: The float intensity that maps to target_max, or None to calculate
            it from the current image.
        use_saved_min_max: A flag indicating whether to use the saved min_intensity and
            max_intensity in the meta dict as the source range.
        per_channel: A flag indicating whether to calculate the source min and max per
            channel.
        eps: A float threshold. A source range with an absolute value below eps is
            replaced with 1.0.
    """

    def __init__(
        self,
        keys: KeysCollection,
        allow_missing_keys: bool = False,
        target_min=None,
        target_max=None,
        source_min=None,
        source_max=None,
        use_saved_min_max=False,
        *,
        per_channel: bool = False,
    ) -> None:
        """Initialize the transform.

        Args:
            keys: The keys of the images to normalize.
            allow_missing_keys: A flag indicating whether to ignore keys that are not
                in the data dictionary. Defaults to False.
            target_min: The intensity that the source min maps to. If target_min or
                target_max is None, the target range is [0.0, 1.0]. Defaults to None.
            target_max: The intensity that the source max maps to. If target_min or
                target_max is None, the target range is [0.0, 1.0]. Defaults to None.
            source_min: The intensity that maps to target_min. Defaults to None, which
                calculates the min of the current image.
            source_max: The intensity that maps to target_max. Defaults to None, which
                calculates the max of the current image.
            use_saved_min_max: A flag indicating whether to use the saved min_intensity
                and max_intensity in the meta dict as the source range, which ignores
                source_min and source_max. Defaults to False.
            per_channel: A flag indicating whether to calculate the source min and max
                per channel, if they are calculated from the current image. Defaults to
                False.

        Raises:
            NotImplementedError: If use_saved_min_max and per_channel are both True,
                because the saved values are scalars.
        """
        super().__init__(keys, allow_missing_keys)
        if target_min is None or target_max is None:
            target_min, target_max = 0.0, 1.0  # forced target range, see docstring
        self.target_min = target_min
        self.target_max = target_max
        self.source_min = source_min
        self.source_max = source_max
        self.use_saved_min_max = use_saved_min_max
        self.per_channel = per_channel
        self.eps = 1e-6

        if use_saved_min_max and per_channel:
            # Saved min/max values are expected to be scalars and are handled as such.
            msg = "Using saved values per channel is not yet implemented."
            raise NotImplementedError(msg)

    def __call__(self, data):
        d = deepcopy(data)
        for key in self.key_iterator(d):
            if self.use_saved_min_max:
                source_min = d[f"{key}_meta_dict"]["min_intensity"]
                source_max = d[f"{key}_meta_dict"]["max_intensity"]
            else:
                dim = tuple(range(1, d[key].ndim))  # reduce all but 0 (channel dim)
                added_dims = [None] * (d[key].ndim - 1)  # dims to add to match image
                if self.source_min is None:
                    if self.per_channel:
                        source_min = torch.amin(d[key], dim=dim)[:, *added_dims]
                    else:
                        source_min = torch.min(d[key])
                else:
                    source_min = self.source_min

                if self.source_max is None:
                    if self.per_channel:
                        source_max = torch.amax(d[key], dim=dim)[:, *added_dims]
                    else:
                        source_max = torch.max(d[key])
                else:
                    source_max = self.source_max

            # Map the source intensity range to [0.0, 1.0].
            source_range = source_max - source_min
            source_range = _replace_near_zero(source_range, self.eps)
            d[key] = (d[key] - source_min) / source_range

            # Map [0.0, 1.0] to the target intensity range.
            target_range = self.target_max - self.target_min
            d[key] = d[key] * target_range + self.target_min

            if self.use_saved_min_max:  # update original (higher image level) min/max
                d[f"{key}_meta_dict"]["min_intensity"] = (
                    d[f"{key}_meta_dict"]["min_intensity"] - source_min
                ) / source_range * target_range + self.target_min
                d[f"{key}_meta_dict"]["max_intensity"] = (
                    d[f"{key}_meta_dict"]["max_intensity"] - source_min
                ) / source_range * target_range + self.target_min
            else:  # find new current image min/max intensity values
                d[f"{key}_meta_dict"]["min_intensity"] = torch.min(d[key]).item()
                d[f"{key}_meta_dict"]["max_intensity"] = torch.max(d[key]).item()
        return d


class ClampIntensityd(MapTransform):
    """Clamp the intensity of input data based on a saved min and max value (from
    original uncropped 4D/3D image), or a specified min and max value.
    """

    def __init__(
        self,
        keys: KeysCollection,
        allow_missing_keys: bool = False,
        min_intensity=None,
        max_intensity=None,
    ) -> None:
        super().__init__(keys, allow_missing_keys)
        self.min_intensity = min_intensity
        self.max_intensity = max_intensity

    def __call__(self, data):
        d = deepcopy(data)
        for key in self.key_iterator(d):
            min_intensity = (
                d[f"{key}_meta_dict"]["min_intensity"]
                if self.min_intensity is None
                else self.min_intensity
            )
            max_intensity = (
                d[f"{key}_meta_dict"]["max_intensity"]
                if self.max_intensity is None
                else self.max_intensity
            )
            d[key] = torch.clamp(d[key], min_intensity, max_intensity)
        return d


class RandSolarized(RandomizableTransform, MapTransform):
    """Randomly apply Solarization to the input data."""

    def __init__(
        self,
        keys: KeysCollection,
        allow_missing_keys: bool = False,
        prob: float = 1.0,
        threshold: float = 0.0,
        use_saved_max: bool = False,
    ) -> None:
        MapTransform.__init__(self, keys, allow_missing_keys)
        RandomizableTransform.__init__(self, prob)
        self.threshold = threshold
        self.use_saved_max = use_saved_max

    def __call__(self, data):
        d = deepcopy(data)
        self.randomize(None)
        if not self._do_transform:
            return d

        for key in self.key_iterator(d):
            max_intensity = (
                d[f"{key}_meta_dict"]["max_intensity"]
                if self.use_saved_max
                else torch.max(d[key])
            )
            d[key][d[key] > self.threshold] = (
                max_intensity - d[key][d[key] > self.threshold]
            )
        return d


class RandMaskChannelsd(RandomizableTransform, MapTransform):
    """Random masking of image channels with a fixed intensity.

    Each channel is selected for masking with probability channel_prob. If more than
    max_nr_masked channels are selected, only max_nr_masked of them, chosen at random,
    are masked. The meta dict does not change.

    Attributes:
        channel_prob: The float probability to select each channel for masking,
            clipped to the range [0.0, 1.0].
        max_nr_masked: The int maximum number of masked channels per image.
        masking_intensity_value: The float intensity of a masked channel.
    """

    def __init__(
        self,
        keys: KeysCollection,
        *,
        allow_missing_keys: bool = False,
        prob: float = 1.0,
        channel_prob: float = 1.0,
        max_nr_masked: int = 1,
        masking_intensity_value: float = 0.0,
    ) -> None:
        """Initialize the transform.

        Args:
            keys: The keys of the channel-first images to mask.
            allow_missing_keys: A flag indicating whether to ignore keys that are not
                in the data dictionary. Defaults to False.
            prob: The probability to mask channels in the images of a data dictionary.
                Defaults to 1.0.
            channel_prob: The probability to select each channel for masking, clipped
                to the range [0.0, 1.0]. Below 1.0, it is possible that no channel is
                masked. Defaults to 1.0.
            max_nr_masked: The maximum number of masked channels per image. Defaults
                to 1.
            masking_intensity_value: The intensity of a masked channel. Defaults to
                0.0.
        """
        MapTransform.__init__(self, keys, allow_missing_keys)
        RandomizableTransform.__init__(self, prob)
        self.channel_prob = min(max(channel_prob, 0.0), 1.0)
        self.max_nr_masked = max_nr_masked
        self.masking_intensity_value = masking_intensity_value

    def randomize(self, data: dict) -> None:
        """Decide whether to mask, and draw a random value for each channel.

        Args:
            data: A dict with the channel-first image tensors.
        """
        super().randomize(data)  # sets _do_transform

        # Random value in the range [0, 1) for each channel, to compare with
        # channel_prob.
        self._per_channel_rand_dict = {
            key: self.R.rand(data[key].shape[0]) for key in self.key_iterator(data)
        }

    def __call__(self, data: dict) -> dict:
        """Randomly mask channels of the images of a data dictionary.

        Args:
            data: A dict with the channel-first image tensors.

        Returns:
            A copy of data, with the masked channels set to masking_intensity_value.
        """
        d = deepcopy(data)
        self.randomize(data)
        if not self._do_transform or self.max_nr_masked <= 0:
            return d

        for key in self.key_iterator(d):
            # Initial channel mask from the per-channel probabilities.
            per_channel_mask = self._per_channel_rand_dict[key] < self.channel_prob

            # Check whether more than the maximum number of channels are selected.
            if np.count_nonzero(per_channel_mask) > self.max_nr_masked:
                # Only mask the channels with the lowest random values (up to the set
                # maximum number) for (a) random location(s) of the masked channel(s).
                sorted_idxs = np.argsort(self._per_channel_rand_dict[key])
                skip_masking_idxs = sorted_idxs[self.max_nr_masked :]
                per_channel_mask[skip_masking_idxs] = False
            d[key][per_channel_mask, ...] = self.masking_intensity_value
        return d
