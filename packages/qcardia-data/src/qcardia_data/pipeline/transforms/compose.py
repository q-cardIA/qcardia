from monai.transforms import (
    AsDiscreted,
    Compose,
    RandAdjustContrastd,
    RandGaussianNoised,
    RandGaussianSmoothd,
    RandScaleIntensityd,
    RandShiftIntensityd,
)

from qcardia_data.pipeline.label_class_map import build_label_class_maps
from qcardia_data.pipeline.transforms import (
    BuildImageMetaDatad,
    ClampIntensityd,
    CopySamplesd,
    LoadCachedDatad,
    MapLabelClassd,
    NormalizeIntensityd,
    PredictionResample3Dd,
    RandChangeSeedd,
    RandMaskChannelsd,
    RandRemoveChannelsd,
    RandResample2Dd,
    RandShuffleChannelsd,
    RandSolarized,
    SelectChannelsd,
    StandardizeIntensityd,
)
from qcardia_data.pipeline.utils import process_key_pairs


def build_transform(
    config: dict, augmentation: bool, prediction: bool, cached_path_key: str
):
    """Build composed transform to apply all specified transforms in the intended order.

    Has different modes for training and prediction, and can disable all data
    augmentation.

    Args:
        config (config): configuration dictionary, specifying the data processing
        augmentation (bool): whether to apply augmentation
        prediction (bool): whether to use invertible 3D resampling for predictions
        cached_path_key (str): key name of the cached path in the data dictionary

    Raises:
        NotImplementedError: not all dimensionality options are implemented, for now
            only 2D is possible for default training behaviour.
            Also raised if a preprocessing step in the config is not implemented.
        TypeError: If a label in the label_class_mapping option contains a string.
        ValueError: If the rand_remove_channels preprocessing step uses
            min_nr_channels "nr_channels" without a select_channels preprocessing step.
            Also raised if a label in the label_class_mapping option contains an
            original class more than once.

    Returns:
        monai.transforms.compose.Compose: composed transform to apply all specified
            transforms in order
    """
    image_keys, label_keys = process_key_pairs(
        config["dataset"]["key_pairs"],
        separate_key_pairs=True,
    )
    all_keys = image_keys + label_keys

    # Determine whether to load the cached files with memory mapping (mmap), which only
    # reads the selected channels from disk to reduce data loading times.
    preprocessing = config["data"].get("preprocessing")
    mmap_load = (
        str(preprocessing).lower() != "none"
        and "select_channels" in preprocessing
        and preprocessing["select_channels"]["mmap_load"]
    )

    transform_list = [
        LoadCachedDatad(keys=cached_path_key, ignored_keys=None, mmap_load=mmap_load),
    ]

    # add additional random operation (that cannot do anything) in the data pipeline to
    # change random state before the actual data augmentation, so multiple synced
    # dataloaders can output the same images with different augmentations
    if "solarization" in config["data"]["augmentation"]:
        transform_list.append(
            RandChangeSeedd(keys=image_keys, allow_missing_keys=True, prob=1.0),
        )

    reference_level = config["data"]["intensity"]["reference_level"]
    if reference_level == "image":
        transform_list.append(BuildImageMetaDatad(keys=image_keys, intensity=True))

    if config["data"]["nr_sample_copies"] > 0:
        transform_list.append(
            CopySamplesd(
                keys=all_keys,
                nr_sample_copies=config["data"]["nr_sample_copies"],
            ),
        )

    # Apply the preprocessing steps to the images, in the config order. With mmap_load,
    # the remove and shuffle steps only save channel indices in the meta dict, which the
    # select_channels step applies, so select_channels must be the last step.
    if str(preprocessing).lower() != "none":
        for preprocessing_name, preprocessing_settings in preprocessing.items():
            if preprocessing_settings["is_augmentation"] and not augmentation:
                continue  # skip augmentation preprocessing step if augmentation is disabled
            if preprocessing_name.lower() == "rand_remove_channels":
                min_nr_channels = preprocessing_settings["min_nr_channels"]
                # Special case to set min_nr_channels equal to nr_channels from the
                # select_channels preprocessing.
                if (
                    isinstance(min_nr_channels, str)
                    and min_nr_channels.lower() == "nr_channels"
                ):
                    if "select_channels" not in preprocessing:
                        msg = "`select_channels` preprocessing not found, which is required to use rand_remove_channels min_nr_channels=`nr_channels` setting"
                        raise ValueError(msg)
                    min_nr_channels = preprocessing["select_channels"]["nr_channels"]

                transform_list.append(
                    RandRemoveChannelsd(
                        keys=image_keys,
                        allow_missing_keys=True,
                        prob=preprocessing_settings["prob"],
                        channel_prob=preprocessing_settings["channel_prob"],
                        min_nr_channels=min_nr_channels,
                        meta_only=mmap_load,  # optimize mmap loading with meta only
                    )
                )
            elif preprocessing_name.lower() == "rand_shuffle_channels":
                transform_list.append(
                    RandShuffleChannelsd(
                        keys=image_keys,
                        allow_missing_keys=True,
                        prob=preprocessing_settings["prob"],
                        meta_only=mmap_load,  # optimize mmap loading with meta only
                    )
                )
            elif preprocessing_name.lower() == "select_channels":
                transform_list.append(
                    SelectChannelsd(
                        keys=image_keys,
                        allow_missing_keys=True,
                        nr_channels=preprocessing_settings["nr_channels"],
                        padding_mode=preprocessing_settings["padding_mode"],
                    )
                )
            else:
                msg = f"`{preprocessing_name}` not implemented as data preprocessing"
                raise NotImplementedError(msg)

    dimensionality = config["data"]["dimensionality"]
    grid_sample_modes = (
        [config["data"]["image_grid_sample_mode"]] * len(image_keys)
    ) + ([config["data"]["label_grid_sample_mode"]] * len(label_keys))
    if prediction:
        transform_list.append(
            PredictionResample3Dd(
                keys=image_keys,
                allow_missing_keys=True,
                target_pixdim=config["data"]["target_pixdim"],
                target_size=config["data"]["target_size"],
                grid_sample_modes=[config["data"]["image_grid_sample_mode"]]
                * len(image_keys),
            ),
        )
    else:
        if dimensionality == "2D":
            resample_transform = RandResample2Dd
        # elif dimensionality == "3D":
        #     resample_transform = RandResample3Dd
        # elif dimensionality == "2D+T":
        # elif dimensionality == "3D+T":
        else:
            raise NotImplementedError(
                f"resampling not implemented for dimensionality {dimensionality}",
            )

        grid_sample_modes = (
            [config["data"]["image_grid_sample_mode"]] * len(image_keys)
        ) + ([config["data"]["label_grid_sample_mode"]] * len(label_keys))
        if augmentation:
            augmentation_dict = config["data"]["augmentation"]
            if config["data"]["translate_to_center"]:
                label_meta_keys = label_keys * 2
            else:
                label_meta_keys = [None] * len(all_keys)
            transform_list.append(
                resample_transform(
                    keys=all_keys,
                    allow_missing_keys=True,
                    label_meta_keys=label_meta_keys,
                    target_pixdim=config["data"]["target_pixdim"],
                    target_size=config["data"]["target_size"],
                    grid_sample_modes=grid_sample_modes,
                    translation_prob=augmentation_dict["translation"]["prob"],
                    translation_range=augmentation_dict["translation"]["range"],
                    rotation_prob=augmentation_dict["rotation"]["prob"],
                    rotation_range=augmentation_dict["rotation"]["range"],
                    scale_prob=augmentation_dict["scale"]["prob"],
                    scale_range=augmentation_dict["scale"]["range"],
                    linked_scale=augmentation_dict["scale"]["linked"],
                    flip_prob=augmentation_dict["flip_prob"],
                ),
            )
        else:
            transform_list.append(
                resample_transform(
                    keys=all_keys,
                    allow_missing_keys=True,
                    label_meta_keys=[None] * len(all_keys),
                    target_pixdim=config["data"]["target_pixdim"],
                    target_size=config["data"]["target_size"],
                    grid_sample_modes=grid_sample_modes,
                    translation_prob=0.0,
                    rotation_prob=0.0,
                    scale_prob=0.0,
                    flip_prob=0.0,
                ),
            )

    use_saved_meta_values = reference_level not in ["current", "channel"]
    per_channel = reference_level == "channel"
    if config["data"]["intensity"]["normalization_mode"] == "standardize":
        transform_list.append(
            StandardizeIntensityd(
                keys=image_keys,
                use_saved_mean_std=use_saved_meta_values,
                per_channel=per_channel,
            ),
        )
    elif config["data"]["intensity"]["normalization_mode"] == "normalize":
        normalize_dict = config["data"]["intensity"]["normalize"]
        source_min = normalize_dict["source_min"]
        source_max = normalize_dict["source_max"]
        transform_list.append(
            NormalizeIntensityd(
                keys=image_keys,
                target_min=normalize_dict["target_min"],
                target_max=normalize_dict["target_max"],
                source_min=None if str(source_min).lower() == "none" else source_min,
                source_max=None if str(source_max).lower() == "none" else source_max,
                use_saved_min_max=use_saved_meta_values,
                per_channel=per_channel,
            ),
        )

    if augmentation:
        if "mask_channels" in config["data"]["augmentation"]:
            mask_dict = config["data"]["augmentation"]["mask_channels"]
            transform_list.append(
                RandMaskChannelsd(
                    keys=image_keys,
                    allow_missing_keys=True,
                    prob=mask_dict["prob"],
                    channel_prob=mask_dict["channel_prob"],
                    max_nr_masked=mask_dict["max_nr_masked"],
                    masking_intensity_value=mask_dict["masking_intensity_value"],
                )
            )
        if "shuffle_channels" in config["data"]["augmentation"]:
            transform_list.append(
                RandShuffleChannelsd(
                    keys=image_keys,
                    allow_missing_keys=True,
                    prob=config["data"]["augmentation"]["shuffle_channels"]["prob"],
                )
            )

        transform_list.extend(
            [
                RandGaussianNoised(
                    keys=image_keys,
                    allow_missing_keys=True,
                    prob=augmentation_dict["gaussian_noise"]["prob"],
                    mean=augmentation_dict["gaussian_noise"]["mean"],
                    std=augmentation_dict["gaussian_noise"]["std"],
                ),
                RandGaussianSmoothd(
                    keys=image_keys,
                    allow_missing_keys=True,
                    prob=augmentation_dict["gaussian_smooth"]["prob"],
                    sigma_x=augmentation_dict["gaussian_smooth"]["sigma_x"],
                    sigma_y=augmentation_dict["gaussian_smooth"]["sigma_y"],
                ),
                RandScaleIntensityd(
                    keys=image_keys,
                    allow_missing_keys=True,
                    prob=augmentation_dict["scale_intensity"]["prob"],
                    factors=augmentation_dict["scale_intensity"]["factors"],
                ),
                RandShiftIntensityd(
                    keys=image_keys,
                    allow_missing_keys=True,
                    prob=augmentation_dict["shift_intensity"]["prob"],
                    offsets=augmentation_dict["shift_intensity"]["offsets"],
                ),
                RandAdjustContrastd(
                    keys=image_keys,
                    allow_missing_keys=True,
                    prob=augmentation_dict["adjust_contrast"]["prob"],
                    gamma=augmentation_dict["adjust_contrast"]["gamma"],
                ),
            ],
        )
        if "solarization" in augmentation_dict:
            transform_list.append(
                RandSolarized(
                    keys=image_keys,
                    allow_missing_keys=True,
                    prob=augmentation_dict["solarization"]["prob"],
                    threshold=augmentation_dict["solarization"]["threshold"],
                    use_saved_max=use_saved_meta_values,
                ),
            )

    if config["data"]["intensity"]["clamp"]["active"]:
        min_intensity = config["data"]["intensity"]["clamp"]["min_intensity"]
        max_intensity = config["data"]["intensity"]["clamp"]["max_intensity"]
        min_intensity = None if str(min_intensity).lower() == "none" else min_intensity
        max_intensity = None if str(max_intensity).lower() == "none" else max_intensity
        transform_list.append(
            ClampIntensityd(
                keys=image_keys,
                min_intensity=min_intensity,
                max_intensity=max_intensity,
            ),
        )

    if config["data"]["to_one_hot"]["active"]:
        transform_list.append(
            AsDiscreted(
                keys=label_keys,
                allow_missing_keys=True,
                to_onehot=config["data"]["to_one_hot"]["nr_classes"],
            ),
        )

    label_class_maps = build_label_class_maps(config)
    if label_class_maps is not None:
        transform_list.append(
            MapLabelClassd(
                label_class_maps,
                allow_missing_keys=True,
                save_unmapped=True,
            ),
        )

    return Compose(transform_list)
