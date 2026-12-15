from collections.abc import Mapping
from copy import deepcopy
from typing import Literal

import numpy as np
import torch
from monai.config import KeysCollection
from monai.transforms import (
    MapTransform,
    MultiSampleTrait,
    RandomizableTransform,
    Transform,
)
from smallestenclosingcircle import make_circle

from qcardia_data.pipeline.label_class_map import LabelClassMap
from qcardia_data.utils import evenly_spaced_idxs


class MapLabelClassd(MapTransform):
    """Mapping of the integer class labels in the meta_dict with a label class map.

    The label class map of each label specifies what classes are of interest, and
    optionally how to group them, while all other classes are grouped into an "other"
    class. See LabelClassMap for how the classes are mapped, and build_label_class_maps
    to build the label class maps from the label_class_mapping config option.

    For example, for labels "label_0" and "label_1"::

      label_class_maps = {
          "label_0": LabelClassMap([0, 1, 3]),
          "label_1": LabelClassMap([1, [3, 4]]),
      }

    For "label_0", classes 0, 1 and 3 are of interest, while class 2 (and when relevant
    class 4 and up) is grouped into an "other" class. This results in the following
    mappings::

      0 -> 0
      1 -> 1
      3 -> 2
      other (2, 4+) -> 3

    For "label_1", classes 1, 3 and 4 are of interest, while classes 0 and 2 (and when
    relevant class 5 and up) are grouped into an "other" class. Additionally, classes 3
    and 4 are grouped into a single class. This results in the following mappings::

      1 -> 0
      3 -> 1
      4 -> 1
      other (0, 2, 5+) -> 2

    Attributes:
        save_unmapped: A flag indicating whether to save a copy of each class before
            mapping in the meta_dict.
        label_class_maps: A dict with the label class map of each label, with the
            label names as keys.
    """

    def __init__(
        self,
        label_class_maps: Mapping[str, LabelClassMap],
        *,
        allow_missing_keys: bool = False,
        save_unmapped: bool = True,
    ) -> None:
        """Initialize the transform.

        Args:
            label_class_maps: The label class map of each label whose classes need
                mapping, with the label names as keys.
            allow_missing_keys: A flag indicating whether to ignore labels that are
                not in the meta_dict of the data dictionary. Defaults to False.
            save_unmapped: A flag indicating whether to save a copy of each class
                before mapping in the meta_dict under unmapped_{label_name}, which can
                e.g. be used for consistent class naming/processing later. Defaults to
                True.
        """
        super().__init__(label_class_maps.keys(), allow_missing_keys)
        self.save_unmapped = save_unmapped
        self.label_class_maps = dict(label_class_maps)

    def __call__(self, data: dict) -> dict:
        """Return a copy of the data with the class labels in the meta_dict mapped."""
        d = deepcopy(data)
        for key in self.key_iterator(d["meta_dict"]):
            if self.save_unmapped:  # keep original unmapped values
                d["meta_dict"][f"unmapped_{key}"] = d["meta_dict"][key]
            label_class = round(d["meta_dict"][key])
            if label_class >= 0:  # negative (unlabeled, usually -1) stays unchanged
                d["meta_dict"][key] = self.label_class_maps[key].map(label_class)
        return d


class Ensure4Dd(MapTransform):
    """Add dimensions of size 1 to the input data to make sure it is 4D (in spatial /
    temporal dimensions).

    Assumes the input data contains a channel dimension first, which is not counted in
    the number of dimensions.
    Example shapes before and after transformation:
        [1, 256, 256]           ->  [1, 256, 256, 1, 1]
        [1, 256, 256, 12]       ->  [1, 256, 256, 12, 1]
        [1, 256, 256, 12, 25]   ->  [1, 256, 256, 12, 25]
    """

    def __init__(
        self,
        keys: KeysCollection,
        allow_missing_keys: bool = False,
    ) -> None:
        super().__init__(keys, allow_missing_keys)

    def __call__(self, data):
        d = deepcopy(data)
        for key in self.key_iterator(d):
            while len(d[key].shape) < 5:
                d[key] = d[key].unsqueeze(-1)
        return d


class ProcessIntensityd(MapTransform):
    """Process the intensity of input data to be more consistent/as expected.

    For now only setting the lowest value of the image to 0.
    """

    def __init__(
        self,
        keys: KeysCollection,
        allow_missing_keys: bool = False,
    ) -> None:
        super().__init__(keys, allow_missing_keys)

    def __call__(self, data):
        d = deepcopy(data)
        for key in self.key_iterator(d):
            d[key] -= torch.min(d[key])
        return d


class BuildImageMetaDatad(MapTransform):
    """Add meta data of the image to the image meta dict.

    The meta data includes the original pixel dimensions, and image min, max, mean, and
    standard deviation of the image intensities.
    """

    def __init__(
        self,
        keys: KeysCollection,
        allow_missing_keys: bool = False,
        reset_meta_dict: bool = False,
        pixdim: bool = False,
        intensity: bool = False,
    ) -> None:
        super().__init__(keys, allow_missing_keys)
        self.reset_meta_dict = reset_meta_dict
        self.pixdim = pixdim
        self.intensity = intensity

    def __call__(self, data):
        d = deepcopy(data)
        for key in self.key_iterator(d):
            if self.reset_meta_dict:
                d[f"{key}_meta_dict"] = {}

            if self.pixdim:
                d[f"{key}_meta_dict"]["pixdim"] = torch.tensor(
                    data[f"{key}_meta_dict"]["pixdim"][1:4]
                )

            if self.intensity:
                d[f"{key}_meta_dict"]["mean_intensity"] = torch.mean(d[key]).item()
                d[f"{key}_meta_dict"]["std_intensity"] = torch.std(d[key]).item()
                d[f"{key}_meta_dict"]["min_intensity"] = torch.min(d[key]).item()
                d[f"{key}_meta_dict"]["max_intensity"] = torch.max(d[key]).item()

        return d


class BuildLabelMetaDatad(MapTransform):
    """Add meta data of the ground truth label to the label meta dict.

    The meta data includes the original pixel dimensions, center and size of the ground
    truth (gt) / label, as well as a string of the present classes in the label.
    """

    def __init__(
        self,
        keys: KeysCollection,
        allow_missing_keys: bool = False,
        reset_meta_dict: bool = False,
        pixdim: bool = False,
        gt_center_size: bool = False,
        present_classes: bool = False,
    ) -> None:
        super().__init__(keys, allow_missing_keys)
        self.reset_meta_dict = reset_meta_dict
        self.pixdim = pixdim
        self.gt_center_size = gt_center_size
        self.present_classes = present_classes

    def __call__(self, data):
        d = deepcopy(data)
        for key in self.key_iterator(d):
            if self.reset_meta_dict:
                d[f"{key}_meta_dict"] = {}

            if self.pixdim:
                d[f"{key}_meta_dict"]["pixdim"] = torch.tensor(
                    data[f"{key}_meta_dict"]["pixdim"][1:4]
                )

            if self.gt_center_size:
                points = torch.nonzero(torch.sum(d[key], dim=(0, 3, 4)))
                center_coor_0, center_coor_1, radius = make_circle(points)
                center_coors = torch.tensor([center_coor_0, center_coor_1])
                d[f"{key}_meta_dict"]["gt_center"] = center_coors
                d[f"{key}_meta_dict"]["gt_size"] = radius * 2.0

            if self.present_classes:
                # quick fix for varying size batch collation -> turn into string
                present_classes_str = "_".join(
                    map(str, torch.unique(d[key].long()).tolist())
                )
                d[f"{key}_meta_dict"]["present_classes"] = present_classes_str

        return d


class LoadCachedDatad(MapTransform):
    """Load data cached by a DatasetCacher from the file and convert it into a data
    dictionary.
    """

    def __init__(
        self,
        keys: KeysCollection,
        allow_missing_keys: bool = False,
        ignored_keys=None,
        *,
        mmap_load: bool = False,
    ) -> None:
        """Initialize the transform.

        Args:
            keys: The keys of the cached file paths in the data dictionary.
            allow_missing_keys: A flag indicating whether to ignore keys that are not
                in the data dictionary. Defaults to False.
            ignored_keys: The keys of the cached data to leave out of the output.
                Defaults to None, which keeps all keys.
            mmap_load: A flag indicating whether to load the cached files with memory
                mapping. With memory mapping, the tensor data is read from disk only
                when a later transform uses it, e.g. only the channels that a later
                channel selection keeps. Defaults to False.
        """
        super().__init__(keys, allow_missing_keys)
        self.ignored_keys = ignored_keys
        self.mmap_load = mmap_load

    def __call__(self, data):
        data_dict = {}
        for cached_key in self.key_iterator(data):
            cached_data = torch.load(
                data[cached_key], weights_only=False, mmap=self.mmap_load
            )
            for key in cached_data.keys():
                if self.ignored_keys is None or key not in self.ignored_keys:
                    data_dict[key] = cached_data[key]
            if "meta_dict" not in data_dict:
                data_dict["meta_dict"] = {}
            data_dict["meta_dict"][cached_key] = str(data[cached_key])
        return data_dict


class CopySamplesd(MapTransform, MultiSampleTrait):
    """Add copies of the data dict."""

    def __init__(self, keys: KeysCollection, nr_sample_copies=1) -> None:
        super().__init__(keys, allow_missing_keys=False)
        self.nr_sample_copies = nr_sample_copies

    def __call__(self, data):
        data_dicts = [data]
        for i in range(self.nr_sample_copies):
            data_dicts.append(deepcopy(data))
        return data_dicts


class RandChangeSeedd(RandomizableTransform, MapTransform):
    """Adds additional random operation (that cannot do anything) in the transform
    pipeline to change random state for other transforms.
    """

    def __init__(
        self,
        keys: KeysCollection,
        allow_missing_keys: bool = False,
        prob: float = 1.0,
    ) -> None:
        MapTransform.__init__(self, keys, allow_missing_keys)
        RandomizableTransform.__init__(self, prob)

    def __call__(self, data):
        self.randomize(None)
        return data


def _get_selectable_channel_idxs(
    data: Mapping, key: str, *, meta_only: bool
) -> torch.Tensor:
    """Return the selectable channel indices of a key, in their current order.

    Mixing transforms with meta_only=True and meta_only=False is not supported, as a
    transform that changes the data would make saved channel indices invalid.

    Args:
        data: The data dictionary with the channel-first images and meta dicts.
        key: The key of the image in the data dictionary.
        meta_only: A flag indicating whether the calling transform only changes the
            meta dict.

    Returns:
        The selectable_channel_idxs tensor from the meta dict of the key if present,
        else a tensor with the indices of all channels in their original order.

    Raises:
        ValueError: If selectable_channel_idxs is present and meta_only is False.
    """
    meta_dict = data.get(f"{key}_meta_dict", {})
    if "selectable_channel_idxs" in meta_dict:
        if not meta_only:
            msg = (
                f"`selectable_channel_idxs` found in the meta dict of `{key}`, from an "
                "earlier transform with `meta_only=True`, which cannot be mixed with "
                "transforms with `meta_only=False`"
            )
            raise ValueError(msg)
        return meta_dict["selectable_channel_idxs"]
    return torch.arange(data[key].shape[0])


class RandRemoveChannelsd(RandomizableTransform, MapTransform):
    """Random removal of image channels, down to a fixed minimum number of channels.

    This can be used as data augmentation before a later channel selection step. With
    meta_only=True, only the indices of the kept channels are saved in the meta dict as
    selectable_channel_idxs. This allows later optimizations, e.g. a later channel
    selection step that loads only the selected channels. That later step must remove
    selectable_channel_idxs from the meta dict, to prevent dimensionality mismatches in
    the batch collate function.

    With meta_only=True, when selectable_channel_idxs is already in the meta dict (e.g.
    from an earlier transform with meta_only=True), channels are only removed from these
    selectable channels, and the order of the remaining channels is kept. Mixing with
    transforms with a different meta_only setting is not supported.

    Attributes:
        channel_prob: The float probability to remove each channel, clipped to the
            range [0.0, 1.0].
        min_nr_channels: The int minimum number of channels to keep.
        meta_only: A flag indicating whether to only save the indices of the kept
            channels in the meta dict, without removing channels from the data.
    """

    def __init__(
        self,
        keys: KeysCollection,
        *,
        allow_missing_keys: bool = False,
        prob: float = 1.0,
        channel_prob: float = 0.1,
        min_nr_channels: int = 1,
        meta_only: bool = False,
    ) -> None:
        """Initialize the transform.

        Args:
            keys: The keys of the data dictionary to remove channels from.
            allow_missing_keys: A flag indicating whether to ignore keys that are not
                in the data dictionary. Defaults to False.
            prob: The probability to remove channels. Defaults to 1.0.
            channel_prob: The probability to remove each channel, clipped to the range
                [0.0, 1.0]. Defaults to 0.1.
            min_nr_channels: The minimum number of channels to keep. Defaults to 1.
            meta_only: A flag indicating whether to only save the indices of the kept
                channels in the meta dict as selectable_channel_idxs, without removing
                channels from the data. Defaults to False.
        """
        MapTransform.__init__(self, keys, allow_missing_keys)
        RandomizableTransform.__init__(self, prob)
        self.channel_prob = min(max(channel_prob, 0.0), 1.0)
        self.min_nr_channels = min_nr_channels
        self.meta_only = meta_only

    def randomize(self, data: Mapping) -> None:
        """Decide whether to remove channels, and draw a random value per channel.

        Args:
            data: The data dictionary with the channel-first images and meta dicts.

        Raises:
            ValueError: If selectable_channel_idxs is in a meta dict while meta_only is
                False.
        """
        super().randomize(data)  # sets _do_transform

        # Random value in the range [0, 1) for each selectable channel, to compare with
        # channel_prob.
        self._per_channel_rand_dict = {}
        for key in self.key_iterator(data):
            idxs = _get_selectable_channel_idxs(data, key, meta_only=self.meta_only)
            self._per_channel_rand_dict[key] = self.R.rand(idxs.shape[0])

    def __call__(self, data: Mapping) -> dict:
        """Randomly remove channels of each key, or save the kept channel indices.

        Args:
            data: The data dictionary with the images and their meta dicts.

        Returns:
            A copy of the data dictionary with removed channels, or with the kept
            channel indices in the meta dicts if meta_only is True.
        """
        d = dict(data)
        self.randomize(data)
        if not self._do_transform:
            return d

        for key in self.key_iterator(d):
            d[f"{key}_meta_dict"] = dict(d[f"{key}_meta_dict"])

            # Save the original number of channels.
            if "original_nr_channels" not in d[f"{key}_meta_dict"]:
                d[f"{key}_meta_dict"]["original_nr_channels"] = d[key].shape[0]

            # Channels to remove from, in their current order.
            selectable_channel_idxs = _get_selectable_channel_idxs(
                d, key, meta_only=self.meta_only
            )
            if selectable_channel_idxs.shape[0] <= self.min_nr_channels:
                continue  # skip if no channels can be removed due to the set minimum

            # Initial channels to keep from the per-channel probabilities.
            new_channels = self._per_channel_rand_dict[key] >= self.channel_prob

            # Check whether at least the minimum number of channels is kept.
            if np.count_nonzero(new_channels) < self.min_nr_channels:
                # Force to keep channels with the highest random values (up to the set
                # minimum number of channels) for (a) random location(s) of the removed
                # channel(s).
                sorted_idxs = np.argsort(self._per_channel_rand_dict[key])
                force_keep_channel_idxs = sorted_idxs[-self.min_nr_channels :]
                new_channels[force_keep_channel_idxs] = True

            # Convert NumPy boolean array to a torch tensor with the data channel
            # indices of the kept selectable channels.
            new_channel_idxs = selectable_channel_idxs[
                torch.as_tensor(np.flatnonzero(new_channels), dtype=torch.long)
            ]

            if self.meta_only:  # save in meta dict (temporary; remove before collate)
                d[f"{key}_meta_dict"]["selectable_channel_idxs"] = new_channel_idxs
            else:  # apply to make a new tensor only containing the kept channels
                d[key] = d[key].index_select(0, new_channel_idxs)
        return d


class SelectChannels(Transform):
    """Selection of a fixed number of approximately evenly spaced channels.

    The selected channels correspond to the centers of equally sized intervals spanning
    the input channel dimension. For example, with nr_channels=5, the channels at 10%,
    30%, 50%, 70%, and 90% of the range from the start of the first channel to the end
    of the last channel are selected. See evenly_spaced_idxs. When selectable channel
    indices are given, the selection is done in the order of these indices, which can
    be a shuffled order.

    When the input data has fewer (selectable) channels than should be selected, the
    behavior depends on padding_mode:

    - "zeros": all available channels are kept in their current order at the start of
      the output, and the remaining channels at the end are filled with zeros.
    - "duplicate": channels are selected at the relative locations as usual, which
      results in duplicate channels.

    Attributes:
        nr_channels: The int number of channels to select.
        padding_mode: The string "zeros" or "duplicate", which sets how to handle
            inputs with fewer channels than nr_channels.
    """

    def __init__(
        self,
        nr_channels: int = 1,
        padding_mode: Literal["zeros", "duplicate"] = "zeros",
    ) -> None:
        """Initialize the channel selector.

        Args:
            nr_channels: The number of channels to select. Defaults to 1.
            padding_mode: How to handle inputs with fewer channels than nr_channels,
                "zeros" or "duplicate". Defaults to "zeros".

        Raises:
            ValueError: If padding_mode is not "zeros" or "duplicate".
        """
        if padding_mode not in ("zeros", "duplicate"):
            msg = f'padding_mode must be "zeros" or "duplicate", got `{padding_mode}`'
            raise ValueError(msg)
        self.nr_channels = nr_channels
        self.padding_mode = padding_mode

    def __call__(
        self,
        data: torch.Tensor,
        selectable_channel_idxs: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Select the set number of channels from an input tensor.

        Optionally limit the channels that can be selected, and set their order, by
        providing a tensor with selectable channels.

        Args:
            data: The channel-first input tensor to select channels from.
            selectable_channel_idxs: A tensor with the channel indices that are
                selectable, in the order to select them from. Defaults to None, which
                makes all channels selectable in their original order.

        Returns:
            A new tensor with only the selected channels, zero-padded at the end if
            padding_mode is "zeros" and too few channels are available.
        """
        # Number of channels that can be selected.
        nr_selectable_channels = (
            data.shape[0]  # all channels
            if selectable_channel_idxs is None
            else selectable_channel_idxs.shape[0]  # only selectable channels
        )

        if self.padding_mode == "zeros" and nr_selectable_channels < self.nr_channels:
            # Keep all selectable channels and add zero channels at the end.
            selected = (
                data
                if selectable_channel_idxs is None
                else data.index_select(0, selectable_channel_idxs)
            )
            padding = data.new_zeros(
                (self.nr_channels - nr_selectable_channels, *data.shape[1:])
            )
            return torch.cat([selected, padding], dim=0)

        # Find indices closest to relative channel locations.
        selected_channel_idxs = evenly_spaced_idxs(
            nr_selectable_channels, self.nr_channels
        )

        if selectable_channel_idxs is not None:
            # Select only from selectable channels.
            selected_channel_idxs = selectable_channel_idxs[selected_channel_idxs]

        return data.index_select(0, selected_channel_idxs)


class SelectChannelsd(MapTransform):
    """Channel selection with SelectChannels for each key of a data dictionary.

    Also saves the original number of channels to the meta dict. Looks in the meta dict
    of each image for a saved selectable_channel_idxs entry and if found, feeds it to
    the channel selector (and removes it from the meta dict to not cause an error in
    the batch collate function).

    Attributes:
        selector: The SelectChannels transform that selects the channels.
    """

    def __init__(
        self,
        keys: KeysCollection,
        *,
        allow_missing_keys: bool = False,
        nr_channels: int = 1,
        padding_mode: Literal["zeros", "duplicate"] = "zeros",
    ) -> None:
        """Initialize the dictionary based channel selector.

        Args:
            keys: The keys of the data dictionary to select channels from.
            allow_missing_keys: A flag indicating whether to ignore keys that are not
                in the data dictionary. Defaults to False.
            nr_channels: The number of channels to select. Defaults to 1.
            padding_mode: How to handle inputs with fewer channels than nr_channels,
                with zero-padding ("zeros") or duplicate channels ("duplicate"). See
                SelectChannels. Defaults to "zeros".
        """
        super().__init__(keys, allow_missing_keys)
        self.selector = SelectChannels(nr_channels, padding_mode)

    def __call__(self, data: Mapping) -> dict:
        """Select channels for each key and save the original number of channels.

        Args:
            data: The data dictionary with the images and their meta dicts.

        Returns:
            A copy of the data dictionary with the selected channels.
        """
        d = dict(data)
        for key in self.key_iterator(d):
            d[f"{key}_meta_dict"] = dict(d[f"{key}_meta_dict"])

            # Save the original number of channels.
            if "original_nr_channels" not in d[f"{key}_meta_dict"]:
                d[f"{key}_meta_dict"]["original_nr_channels"] = d[key].shape[0]

            if "selectable_channel_idxs" in d[f"{key}_meta_dict"]:
                # Pop varying selectable channel indices to not block batch collate
                d[key] = self.selector(
                    d[key], d[f"{key}_meta_dict"].pop("selectable_channel_idxs")
                )

            else:
                d[key] = self.selector(d[key])

        return d


class RandShuffleChannelsd(RandomizableTransform, MapTransform):
    """Random shuffle of image channels.

    Shuffles separately per given key, so providing both an image and a label to
    shuffle uses different random permutations and thus gives a mismatch between the
    image and the label.

    With meta_only=True, only the shuffled channel order is saved in the meta dict as
    selectable_channel_idxs, which allows later optimizations (see RandRemoveChannelsd
    and SelectChannelsd). When selectable_channel_idxs is already in the meta dict,
    only these selectable channels are shuffled. Mixing with transforms with a
    different meta_only setting is not supported.

    Attributes:
        meta_only: A flag indicating whether to only save the shuffled channel indices
            in the meta dict, without shuffling the data.
    """

    def __init__(
        self,
        keys: KeysCollection,
        *,
        allow_missing_keys: bool = False,
        prob: float = 1.0,
        meta_only: bool = False,
    ) -> None:
        """Initialize the transform.

        Args:
            keys: The keys of the data dictionary to shuffle the channels of.
            allow_missing_keys: A flag indicating whether to ignore keys that are not
                in the data dictionary. Defaults to False.
            prob: The probability to shuffle the channels. Defaults to 1.0.
            meta_only: A flag indicating whether to only save the shuffled channel
                indices in the meta dict as selectable_channel_idxs, without shuffling
                the data. Defaults to False.
        """
        MapTransform.__init__(self, keys, allow_missing_keys)
        RandomizableTransform.__init__(self, prob)
        self.meta_only = meta_only

    def randomize(self, data: Mapping) -> None:
        """Decide whether to shuffle, and draw a random permutation for each key.

        Args:
            data: The data dictionary with the channel-first images and meta dicts.

        Raises:
            ValueError: If selectable_channel_idxs is in a meta dict while meta_only is
                False.
        """
        super().randomize(data)  # sets _do_transform

        # Random permutation of the selectable channels of each key.
        self._permutation_dict = {}
        for key in self.key_iterator(data):
            idxs = _get_selectable_channel_idxs(data, key, meta_only=self.meta_only)
            self._permutation_dict[key] = self.R.permutation(idxs.shape[0])

    def __call__(self, data: Mapping) -> dict:
        """Randomly shuffle the channels of each key, or save the shuffled order.

        Args:
            data: The data dictionary with the channel-first images and meta dicts.

        Returns:
            A copy of the data dictionary with shuffled channels, or with the shuffled
            channel indices in the meta dicts if meta_only is True.
        """
        d = dict(data)
        self.randomize(data)
        if not self._do_transform:
            return d

        for key in self.key_iterator(d):
            # Selectable channel indices in shuffled order.
            shuffled_channel_idxs = _get_selectable_channel_idxs(
                d, key, meta_only=self.meta_only
            )[torch.as_tensor(self._permutation_dict[key], dtype=torch.long)]

            if self.meta_only:  # save in meta dict (temporary; remove before collate)
                d[f"{key}_meta_dict"] = dict(d[f"{key}_meta_dict"])
                d[f"{key}_meta_dict"]["selectable_channel_idxs"] = shuffled_channel_idxs
            else:  # apply to make a new tensor with the shuffled channels
                d[key] = d[key].index_select(0, shuffled_channel_idxs)
        return d
