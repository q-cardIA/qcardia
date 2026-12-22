"""Sequence and plane classification for raw cardiac MRI series directories.

Classifies each raw-sequence subdirectory of a patient folder (e.g. "REST",
"DBscar_SA") by MRI sequence type (e.g. CINE, DBLGE) and imaging plane (e.g.
SAX, 4CH), using the CardisortClassifier model. Label indices and their
ordering come from the training label CSV's column headers
("2021-10-25OptimisedSerDescMatchingMRIUpdated.csv" in cardisort-v2), split on
the first underscore into sequence/plane, in order of first appearance. The
"NoGroup" column is not a class: cardisort-v2 labels those series -1
(unlabelled), and they are excluded from the loss during training.

Two kinds of model are supported. A CardisortClassifier predicts the original
label indices. A model whose config has a label_class_mapping is an
EncoderMLP2dClassifier from qcardia-models that predicts mapped classes, and
its input is prepared with the functions of qcardia-data that prepared its
training images (see read_training_slices and build_label_mapped_input).
"""

from __future__ import annotations

import functools
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pydicom
from pydicom.pixel_data_handlers.util import apply_modality_lut
import skimage.transform
import torch
import torch.nn as nn
import yaml
from natsort import natsorted
from torch.nn import functional as F

import qcardia.utils as utils
from qcardia_data.pipeline.label_class_map import LabelClassMap, build_label_class_maps
from qcardia_data.pipeline.transforms import (
    RandResample2Dd,
    SelectChannelsd,
    StandardizeIntensityd,
)
from qcardia_data.setup.reformat.cardisort.dicom import (
    _is_skipped_dicom,
    _read_series_pixels,
)
from qcardia_data.setup.reformat.cardisort.shared import _resize_to_dominant_shape
from qcardia_data.setup.reformat.utils import (
    _is_dicom_file_candidate,
    dicom_vendor,
    group_dicom_by_protocol_name,
    group_dicom_by_series_uid,
    read_dicom_image,
    remove_invalid_image_slices,
)
from qcardia_models.models import EncoderMLP2dClassifier
from qcardia_models.models.networks.encoder_mlp import EncoderMLP2d

SEQUENCE_NAMES = {
    0: "MOLLI+", 1: "MOLLI-", 2: "SHMOLLI-", 3: "SHMOLLI+", 4: "CINE",
    5: "HASTE", 6: "PC", 7: "T2MAPPING", 8: "T2starMAPPING", 9: "EGE",
    10: "TIscout", 11: "DBLGE", 12: "WBLGE", 13: "B0map", 14: "TestPERF",
    15: "PERF", 16: "Scouts", 17: "T1TSE", 18: "MRA", 19: "SFFPMRA",
    20: "SSFPMRA", 21: "BOLUSTRACK",
    -1: "unlabelled",
}

PLANE_NAMES = {
    0: "SAX", 1: "2CH", 2: "3CH", 3: "4CH", 4: "LVOT2", 5: "RVOT",
    6: "RVOT2", 7: "AV", 8: "AX", 9: "ARCH", 10: "AORTA", 11: "MPA",
    12: "DA", 13: "PULV", 14: "MV", 15: "MP", 16: "SAG", 17: "COR",
    -1: "unlabelled",
}

# The CardiSort run script can copy the primary series of an exam to
# <exam>/cardisort/<key>/, and these copies are no series of the exam.
CARDISORT_COPY_FOLDER = "cardisort"


# Frame positions, as fractions of the valid frames of a series, and the
# intensity above which a frame counts as an unexpected reconstruction. Both
# come from select_valid_image_slices in cardisort-v2's qcardia_data fork,
# which prepares the training images.
FRAME_LOCATIONS = (0.1, 0.3, 0.5, 0.7, 0.9)
MAX_VALID_FRAME_INTENSITY = 7000.0

# The validity check of the reformat that builds the training images of a
# label-mapped model (_save_series_nifti in qcardia-data): an image is left out
# if a stored value is below 0 or above 7000, is NaN or infinite, or if its
# values are (almost) all the same.
MIN_VALID_IMAGE_INTENSITY = 0.0
MIN_VALID_IMAGE_STD = 1e-4


class CardisortClassifier(nn.Module):
    """Shared encoder backbone with separate sequence and plane classification heads."""

    def __init__(self, config: dict) -> None:
        super().__init__()
        self.backbone = EncoderMLP2d(
            nr_input_channels=config["model"]["nr_input_channels"],
            encoder_channels_list=config["model"]["encoder_channels"],
            mlp_channels_list=config["model"]["mlp_channels"],
        )
        feature_size = config["model"]["mlp_channels"][-1]
        # The heads cover every label index the training CSV can produce, which
        # is why the config calls them maximums: the indices are non-contiguous,
        # so some outputs belong to classes absent from the training data.
        self.seq_head = nn.Linear(
            feature_size, config["model"]["max_nr_sequence_classes"]
        )
        self.plane_head = nn.Linear(
            feature_size, config["model"]["max_nr_plane_classes"]
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.backbone(x)
        return self.seq_head(features), self.plane_head(features)


def load_cardisort_model(wandb_run_path: Path) -> tuple[nn.Module, dict]:
    """Load a trained Cardisort model and its config from a WandB run directory.

    A config with a label_class_mapping gives an EncoderMLP2dClassifier with the
    weights of last_model.pt (see _load_label_mapped_model). Other configs give a
    CardisortClassifier with the weights of best_model.pt.
    """
    config_path = wandb_run_path / "files" / "config.yaml"
    with config_path.open() as f:
        raw_config = yaml.safe_load(f) or {}
    config = {
        k: v["value"] for k, v in raw_config.items() if isinstance(v, dict) and "value" in v
    }

    label_class_maps = build_label_class_maps(config)
    if label_class_maps is not None:
        return _load_label_mapped_model(wandb_run_path, config, label_class_maps), config

    n_channels = config["model"]["nr_input_channels"]
    if n_channels != len(FRAME_LOCATIONS):
        raise ValueError(
            f"Model expects {n_channels} input channels, but the frames are"
            f" picked at {len(FRAME_LOCATIONS)} positions (FRAME_LOCATIONS)"
        )

    model = CardisortClassifier(config)
    model_weights_path = wandb_run_path / "files" / "best_model.pt"
    model.load_state_dict(torch.load(model_weights_path, map_location="cpu"))
    return model, config


def _check_label_mapped_preprocessing(config: dict) -> None:
    """Raise if the config has a preprocessing step that inference does not do.

    The steps of build_label_mapped_input are checked, so the input cannot
    silently differ from the training input.
    """
    data_config = config["data"]
    unsupported = []
    if data_config.get("dimensionality") != "2D":
        unsupported.append(f"dimensionality {data_config.get('dimensionality')}")
    if data_config.get("translate_to_center"):
        unsupported.append("translate_to_center")
    intensity = data_config["intensity"]
    if intensity["normalization_mode"] != "standardize":
        unsupported.append(f"normalization_mode {intensity['normalization_mode']}")
    if intensity["reference_level"] not in ("channel", "current"):
        unsupported.append(f"reference_level {intensity['reference_level']}")
    if intensity["clamp"]["active"]:
        unsupported.append("clamp")
    for name, settings in (data_config.get("preprocessing") or {}).items():
        if name != "select_channels" and not settings["is_augmentation"]:
            unsupported.append(f"preprocessing {name}")
    if unsupported:
        msg = f"Preprocessing not supported for inference: {', '.join(unsupported)}"
        raise NotImplementedError(msg)


def _load_label_mapped_model(
    wandb_run_path: Path, config: dict, label_class_maps: dict[str, LabelClassMap]
) -> EncoderMLP2dClassifier:
    """Build the EncoderMLP2dClassifier of a run and load last_model.pt.

    The model is built as the training script builds it, with one head for the
    mapped sequence classes and one for the mapped plane classes.
    """
    _check_label_mapped_preprocessing(config)
    nr_head_classes = tuple(
        min(label_class_maps[label_name].nr_classes, config["model"][max_key])
        for label_name, max_key in (
            ("sequence", "max_nr_sequence_classes"),
            ("plane", "max_nr_plane_classes"),
        )
    )
    model = EncoderMLP2dClassifier(
        nr_input_channels=config["data"]["preprocessing"]["select_channels"]["nr_channels"],
        encoder_channels_list=config["model"]["encoder_channels"],
        mlp_channels_list=config["model"]["mlp_channels"],
        nr_head_classes=nr_head_classes,
    )
    # The weights were trained with qcardia-models af9066d, from before #111
    # added an activation between the backbone and the heads. That activation
    # has no weights, so the checkpoint loads without it, but it would change
    # the logits.
    model.feature_activation = nn.Identity()
    model_weights_path = wandb_run_path / "files" / "last_model.pt"
    model.load_state_dict(
        torch.load(model_weights_path, map_location="cpu", weights_only=True)
    )
    return model


def get_class_names(config: dict) -> tuple[dict[int, str], dict[int, str]]:
    """Return the sequence and plane name of each output of the model of a config.

    With a label_class_mapping, an output is a mapped class, named as in the
    training metrics: the original names of a group of classes are joined with
    "|", and the last class is "other".
    """
    label_class_maps = build_label_class_maps(config)
    if label_class_maps is None:
        return SEQUENCE_NAMES, PLANE_NAMES
    return (
        _mapped_class_names(label_class_maps["sequence"], SEQUENCE_NAMES),
        _mapped_class_names(label_class_maps["plane"], PLANE_NAMES),
    )


def _mapped_class_names(
    label_class_map: LabelClassMap, original_names: dict[int, str]
) -> dict[int, str]:
    names = {
        mapped_idx: "|".join(original_names.get(idx, str(idx)) for idx in group)
        for mapped_idx, group in enumerate(label_class_map.groups)
    }
    names[label_class_map.other_class_idx] = "other"
    return names


def get_sequence_dirs(patient: Path) -> list[Path]:
    """All raw-sequence subdirectories for a patient, excluding derived
    outputs (e.g. "*_segmentation"), the folder of copies of the primary series
    (CARDISORT_COPY_FOLDER, any case), hidden files (e.g. ".DS_Store") and
    directories whose images are all copied files (see find_copied_files)."""
    sequence_dirs = _list_sequence_dirs(patient)
    copy_only_dirs = _find_copies(_exam_state(sequence_dirs))[1]
    return [d for d in sequence_dirs if d not in copy_only_dirs]


def _list_sequence_dirs(patient: Path) -> list[Path]:
    """List the series directories of a patient, also the ones with only copies."""
    return natsorted(
        [
            f
            for f in patient.iterdir()
            if f.is_dir()
            and not f.name.startswith(".")
            and not f.name.endswith("_segmentation")
            and f.name.lower() != CARDISORT_COPY_FOLDER
        ]
    )


def find_copied_files(sequence_dir: Path) -> frozenset[Path]:
    """Return the files of a sequence directory that hold an image of another one.

    Some exports put copies of the images of a series in the directory of
    another series, next to or in place of the images of that series. Each
    image (SOPInstanceUID) counts in one sequence directory of the exam only:
    the one with the most images of its series (SeriesInstanceUID), on a tie the
    one with the fewest images of other series, and then the first one in
    natural order. The other copies of the image are copied files, and the
    readers of a directory leave them out. The exam is the parent of the
    directory. Its directories are read again only when one of them changes.
    """
    sequence_dirs = _list_sequence_dirs(sequence_dir.parent)
    if sequence_dir not in sequence_dirs:
        return frozenset()
    copied_files = _find_copies(_exam_state(sequence_dirs))[0]
    return copied_files.get(sequence_dir, frozenset())


def _exam_state(sequence_dirs: list[Path]) -> tuple[tuple[Path, int], ...]:
    """Return the directories of an exam with the times they last changed."""
    return tuple((d, d.stat().st_mtime_ns) for d in sequence_dirs)


# The header values that identify an image and its series.
IMAGE_ID_TAGS = ["SOPInstanceUID", "SeriesInstanceUID"]


@functools.lru_cache(maxsize=8)
def _find_copies(
    exam_state: tuple[tuple[Path, int], ...],
) -> tuple[dict[Path, frozenset[Path]], frozenset[Path]]:
    """Find the copied files of each directory of an exam (see find_copied_files).

    Returns:
        The copied files of each directory, and the directories whose images
        are all copied files.
    """
    if len(exam_state) < 2:  # noqa: PLR2004  # a copy needs a second directory
        return {}, frozenset()
    ids_by_dir = {d: _read_image_ids(d) for d, _ in exam_state}
    n_images = Counter(
        (d, series) for d, ids in ids_by_dir.items() for _, series in ids.values()
    )
    dirs_by_image = defaultdict(dict)  # keys only, in the order of the directories
    for d, ids in ids_by_dir.items():
        for image, _ in ids.values():
            dirs_by_image[image][d] = None

    def counts_in(d: Path, image: str, series: str) -> bool:
        return d == max(
            dirs_by_image[image],
            key=lambda o: (
                n_images[o, series],
                n_images[o, series] - len(ids_by_dir[o]),
            ),
        )

    copied_files = {
        d: frozenset(
            f for f, (image, series) in ids.items() if not counts_in(d, image, series)
        )
        for d, ids in ids_by_dir.items()
    }
    copy_only_dirs = frozenset(
        d for d, ids in ids_by_dir.items() if ids and len(copied_files[d]) == len(ids)
    )
    return copied_files, copy_only_dirs


def _read_image_ids(sequence_dir: Path) -> dict[Path, tuple[str, str]]:
    """Read the SOPInstanceUID and SeriesInstanceUID of each image in a directory."""
    ids = {}
    for f in sequence_dir.rglob("*"):
        if not f.is_file() or f.name.startswith("."):
            continue
        try:
            ds = pydicom.dcmread(
                f, stop_before_pixels=True, specific_tags=IMAGE_ID_TAGS
            )
        except Exception:  # noqa: BLE001  # not a DICOM file
            continue
        if "SOPInstanceUID" in ds:
            ids[f] = (str(ds.SOPInstanceUID), str(ds.get("SeriesInstanceUID", "")))
    return ids


# Siemens series derived from an acquisition share its ProtocolName but are
# grouped apart from it (case-insensitive): maps (e.g. "_MAP_PERF"; T1 maps have
# "Map" after a space and stay with their protocol), and descriptions ending in
# "seg" (e.g. "_AIF_SEG") or "rr" ("_RR" repeats).
SIEMENS_SEPARATE_DESCRIPTION_PART = "_map"
SIEMENS_SEPARATE_DESCRIPTION_ENDINGS = ("seg", "rr")


def _siemens_group_key(header: pydicom.Dataset, sequence_dir: Path) -> tuple[str, str]:
    """Return the key that puts the Siemens series of one acquisition in one group.

    The ProtocolName, and the marker of a derived series (see
    SIEMENS_SEPARATE_DESCRIPTION_PART), so derived series form their own group.
    A repeat of the protocol later in the exam is split off by acquisition time,
    see _cluster_by_acquisition_time.
    """
    protocol = str(getattr(header, "ProtocolName", "")) or sequence_dir.name
    description = str(getattr(header, "SeriesDescription", "")).strip().lower()
    if SIEMENS_SEPARATE_DESCRIPTION_PART in description:
        return protocol, SIEMENS_SEPARATE_DESCRIPTION_PART
    for ending in SIEMENS_SEPARATE_DESCRIPTION_ENDINGS:
        if description.endswith(ending):
            return protocol, ending
    return protocol, ""


def read_series_header(sequence_dir: Path) -> pydicom.Dataset | None:
    """The header of the first DICOM image in a directory, not a copied file."""
    copied_files = find_copied_files(sequence_dir)
    for f in natsorted(sequence_dir.rglob("*")):
        if not f.is_file() or f.name.startswith(".") or f in copied_files:
            continue
        try:
            ds = pydicom.dcmread(f, stop_before_pixels=True)
        except Exception:
            continue
        if not str(getattr(ds, "SOPClassUID", "")).startswith(
            SECONDARY_CAPTURE_SOP_CLASS_PREFIX
        ):
            return ds
    return None


# Largest step in acquisition time, within one group key, for two directories to
# be parts of one acquisition rather than a repeat of it later in the exam.
# Measured over 1011 series directories of 11 Siemens exams: of the 563 steps
# inside a protocol group, 492 were at most 5.02 seconds and 71 were at least
# 13.49 seconds, with nothing in between. 10 sits in that empty band, at twice
# the largest step inside an acquisition.
# Acquisition time is used rather than the step in SeriesNumber, because the
# vendors number their series too differently for one threshold to suit them all.
GROUP_TIME_WINDOW_SECONDS = 10


def get_acquisition_time_seconds(header: pydicom.Dataset) -> float | None:
    """Return the time of day a series was acquired, in seconds since midnight.

    AcquisitionDateTime is tried first, because some enhanced (multi-frame)
    instances carry it at the top level while the plain time fields below are
    per-frame or absent. Then AcquisitionTime, SeriesTime and ContentTime.

    Returns:
        The time of day in seconds, or None when no field is readable at the top
        level (e.g. an enhanced instance whose only timing is per-frame).
    """
    # (keyword, index where the time of day starts): AcquisitionDateTime is DT
    # (YYYYMMDDHHMMSS...), the three others are TM (HHMMSS...).
    for keyword, time_start in (
        ("AcquisitionDateTime", 8),
        ("AcquisitionTime", 0),
        ("SeriesTime", 0),
        ("ContentTime", 0),
    ):
        value = getattr(header, keyword, None)
        if not value:
            continue
        value = str(value).strip()
        for sign in ("+", "-"):  # drop a DT field's optional UTC offset
            offset_index = value.find(sign, time_start)
            if offset_index != -1:
                value = value[:offset_index]
        time_part = value[time_start:]
        try:
            # A TM value can legally stop after the hours or the minutes.
            hours = int(time_part[0:2])
            minutes = int(time_part[2:4]) if time_part[2:4] else 0
            seconds = float(time_part[4:]) if time_part[4:] else 0.0
        except ValueError:
            continue
        return hours * 3600 + minutes * 60 + seconds
    return None


def _cluster_by_acquisition_time(
    group: list[Path], acquisition_times: dict[Path, float | None]
) -> list[list[Path]]:
    """Split a group of directories where their acquisition times step.

    A step of more than GROUP_TIME_WINDOW_SECONDS starts a new group, so a
    repeat of the same protocol later in the exam forms a group of its own.

    The directories are walked in time order, not in series-number order, because
    the two disagree: a Siemens perfusion run numbers its AIF series before its
    motion-corrected series but stamps it about 3 seconds later, which in
    series-number order turns the step between two runs into the sum of the real
    gap and that offset. Each step is measured against the directory before it in
    time, so a run of many close parts stays together however long the run lasts.

    A directory with no readable time joins the first cluster. A split needs a
    measured step, and putting such a directory on its own would break up an
    export whose only timing is per-frame.

    Returns:
        The clusters, each ordered by series number as the input group was, and
        ordered among themselves by their lowest series number.
    """
    timed = sorted(
        (d for d in group if acquisition_times.get(d) is not None),
        key=lambda d: acquisition_times[d],
    )
    clusters: list[list[Path]] = []
    for sequence_dir in timed:
        if (
            not clusters
            or acquisition_times[sequence_dir] - acquisition_times[clusters[-1][-1]]
            > GROUP_TIME_WINDOW_SECONDS
        ):
            clusters.append([])
        clusters[-1].append(sequence_dir)

    untimed = [d for d in group if acquisition_times.get(d) is None]
    if untimed:
        if not clusters:
            return [list(group)]
        clusters[0].extend(untimed)

    order = {d: i for i, d in enumerate(group)}
    for cluster in clusters:
        cluster.sort(key=lambda d: order[d])
    clusters.sort(key=lambda cluster: order[cluster[0]])
    return clusters


def group_sequence_dirs(sequence_dirs: list[Path]) -> list[list[Path]]:
    """The sequence directories that cardisort classifies together.

    A Philips or GE directory is one series and is classified alone. Siemens
    stores the parts of one acquisition (e.g. the AIF, LR and MoCo series of a
    perfusion run) as separate series with the same ProtocolName, so Siemens
    directories are grouped by ProtocolName and ordered
    by series number. Derived series (see SIEMENS_SEPARATE_DESCRIPTION_PART) form
    a group of their own within their protocol. Each group is then split where
    the acquisition times step (see _cluster_by_acquisition_time), so a repeat of
    the same protocol later in the exam is classified on its own.

    Returns:
        The groups, each a list of directories.
    """
    groups = {}
    series_numbers = {}
    acquisition_times = {}
    for d in sequence_dirs:
        header = read_series_header(d)
        if header is None or "siemens" not in str(
            getattr(header, "Manufacturer", "")
        ).lower():
            groups[d] = [d]
            continue
        groups.setdefault(_siemens_group_key(header, d), []).append(d)
        series_numbers[d] = int(getattr(header, "SeriesNumber", 0) or 0)
        acquisition_times[d] = get_acquisition_time_seconds(header)

    return [
        cluster
        for group in groups.values()
        for cluster in _cluster_by_acquisition_time(
            sorted(group, key=lambda d: series_numbers.get(d, 0)), acquisition_times
        )
    ]


# SOP Class UIDs for Secondary Capture Image Storage and its multi-frame
# variants: scanner-generated workspace screenshots, not acquired images.
# They carry no PixelSpacing and aren't a real sequence to classify.
SECONDARY_CAPTURE_SOP_CLASS_PREFIX = "1.2.840.10008.5.1.4.1.1.7"


# ImageType values that mark an image the classifier must not see. An R1 image
# holds pixels converted from signal intensity to R1. A SEG image is a
# segmentation of an acquisition rather than an acquired image. The reformat
# that builds the training data drops both by the same tag, so the classifier
# never saw one while it was trained. Each value is matched exactly, so a value
# that merely contains one of them is kept.
SKIPPED_IMAGE_TYPE_VALUES = {"R1", "SEG"}


def _is_skipped_image(ds: pydicom.Dataset) -> bool:
    """Whether an instance is one to leave out of a series.

    A Secondary Capture instance is a scanner screenshot rather than an acquired
    image. The rest are marked by their ImageType, see
    SKIPPED_IMAGE_TYPE_VALUES.
    """
    if str(getattr(ds, "SOPClassUID", "")).startswith(SECONDARY_CAPTURE_SOP_CLASS_PREFIX):
        return True
    image_type = getattr(ds, "ImageType", []) or []
    if isinstance(image_type, str):
        image_type = [image_type]
    return bool(
        SKIPPED_IMAGE_TYPE_VALUES & {str(value).strip().upper() for value in image_type}
    )


def load_series_datasets(sequence_dir: Path) -> list[pydicom.Dataset]:
    """Load the DICOM datasets of a sequence directory, ordered by InstanceNumber.

    Instances that the classifier must not see are left out, see
    _is_skipped_image. A directory holding only those gives an empty list, and
    classify_sequence_dir then returns None for it. Copied files are left out
    too, see find_copied_files.
    """
    copied_files = find_copied_files(sequence_dir)
    files = [
        f
        for f in sequence_dir.rglob("*")
        if f.is_file() and not f.name.startswith(".") and f not in copied_files
    ]
    datasets = []
    for f in files:
        try:
            ds = pydicom.dcmread(f)
        except Exception:
            continue
        if _is_skipped_image(ds):
            continue
        datasets.append(ds)

    def instance_number(ds: pydicom.Dataset) -> int:
        try:
            return int(getattr(ds, "InstanceNumber", 0))
        except (TypeError, ValueError):
            return 0

    datasets.sort(key=instance_number)
    return datasets


def get_harmonized_pixel_arrays(datasets: list[pydicom.Dataset]) -> list[np.ndarray]:
    """Pixel arrays for all datasets, dropping non-2D frames (e.g. RGB
    thumbnails) and resizing any that don't match the series' dominant (most
    common) shape. Mirrors the reformat step in cardisort-v2's qcardia_data
    fork, which reconciles minor matrix-size differences between reconstruction
    types (e.g. magnitude vs. PSIR, or an interleaved scout) within a single
    series before frame selection."""
    pixel_arrays = []
    for ds in datasets:
        try:
            pixel_array = ds.pixel_array
        except Exception:
            # Corrupt file or unsupported transfer syntax — skip, don't fail the series.
            continue
        if pixel_array.ndim == 2:
            pixel_arrays.append(pixel_array)
    if not pixel_arrays:
        raise ValueError("No readable pixel data in series")

    dominant_shape = Counter(a.shape for a in pixel_arrays).most_common(1)[0][0]
    return [
        a
        if a.shape == dominant_shape
        else skimage.transform.resize(
            a, dominant_shape, order=1, preserve_range=True, anti_aliasing=True
        ).astype(a.dtype)
        for a in pixel_arrays
    ]


def select_valid_frames(pixel_arrays: list[np.ndarray]) -> list[np.ndarray]:
    """The frames the classifier reads, one per fraction in FRAME_LOCATIONS,
    taken from the frames that pass the validity check. Mirrors
    select_valid_image_slices in cardisort-v2's qcardia_data fork: a frame with
    negative or very large values comes from an unexpected reconstruction (e.g.
    a PSIR series exported alongside its magnitude images), and is left out. The
    same frame can be picked more than once for a short series."""
    valid_frames = [
        frame
        for frame in pixel_arrays
        if frame.min() >= 0.0 and frame.max() <= MAX_VALID_FRAME_INTENSITY
    ]
    if not valid_frames:
        raise ValueError("No valid frames in series")

    valid_idxs = np.arange(len(valid_frames))
    frame_idxs = [
        int(np.argmin(np.abs(valid_idxs - location * (len(valid_frames) - 1))))
        for location in FRAME_LOCATIONS
    ]
    return [valid_frames[idx] for idx in frame_idxs]


def build_cardisort_input(
    datasets: list[pydicom.Dataset],
    n_channels: int,
    target_pixdim: tuple[float, float],
    target_size: tuple[int, int],
    grid_sample_mode: str,
) -> torch.Tensor:
    """Picks n_channels representative frames across the series, resamples them
    (like RandResample2Dd) to target_size at target_pixdim, and standardizes
    each frame to zero mean and unit variance (like StandardizeIntensityd with
    reference_level "channel"), matching the CardisortClassifier's training-time
    preprocessing.

    The training images are NIfTI files written with an identity affine, so the
    pixel spacing of the source series plays no part in the resampling: only the
    matrix size does. The DICOM PixelSpacing is therefore ignored here as well.
    """
    pixel_arrays = get_harmonized_pixel_arrays(datasets)
    channels = np.stack(
        [frame.astype(np.float32) for frame in select_valid_frames(pixel_arrays)],
        axis=0,
    )
    # (n_channels, 1, H, W): grid_sample batches over channels via the batch dim
    channels_tensor = torch.tensor(channels).unsqueeze(1)

    source_size = torch.tensor(channels_tensor.shape[-2:], dtype=torch.float32)
    real_target_size = torch.tensor(target_pixdim, dtype=torch.float32) * torch.tensor(
        target_size, dtype=torch.float32
    )
    dimension_scale_factor = real_target_size / source_size

    scale_t = utils.t_2d_scale(dimension_scale_factor)
    grid = F.affine_grid(
        theta=torch.repeat_interleave(scale_t[:-1, :].unsqueeze(0), n_channels, dim=0),
        size=(n_channels, 1, target_size[0], target_size[1]),
        align_corners=False,
    )
    resampled = F.grid_sample(
        channels_tensor,
        grid,
        align_corners=False,
        mode=grid_sample_mode,
        padding_mode="zeros",
    ).squeeze(1)  # (n_channels, target_h, target_w)

    mean = resampled.mean(dim=(1, 2), keepdim=True)
    std = resampled.std(dim=(1, 2), keepdim=True).clamp_min(1e-6)
    standardized = (resampled - mean) / std
    return standardized.unsqueeze(0)  # (1, n_channels, target_h, target_w)


def read_training_slices(sequence_dirs: list[Path]) -> list[np.ndarray]:
    """Read the images of a group of directories as the training reformat does.

    The reformat is _process_dicom_subject and _save_series_nifti in qcardia-data.
    The files are read in natural order. The images are ordered as in training:
    Siemens by (SeriesTime, SeriesInstanceUID, InstanceNumber), other vendors per
    SeriesInstanceUID by InstanceNumber. Images skipped by their ImageType (see
    _is_skipped_dicom), colour images and invalid images (see
    MIN_VALID_IMAGE_INTENSITY) are left out, and the others are resized to their
    most common shape. Only two steps differ from training: the group comes from
    group_sequence_dirs, and copied files (see find_copied_files) are left out.
    """
    copied_files = frozenset().union(*map(find_copied_files, sequence_dirs))
    files = natsorted(
        f
        for d in sequence_dirs
        for f in d.rglob("*")
        if _is_dicom_file_candidate(f) and f not in copied_files
    )
    datasets = [ds for f in files if (ds := read_dicom_image(f)) is not None]
    manufacturer = next(
        (str(ds.Manufacturer) for ds in datasets if getattr(ds, "Manufacturer", "")), ""
    )
    group_by = (
        group_dicom_by_protocol_name
        if dicom_vendor(manufacturer) == "Siemens"
        else group_dicom_by_series_uid
    )
    kept_datasets = [
        ds
        for series_datasets in group_by(datasets).values()
        for ds in series_datasets
        if not _is_skipped_dicom(ds)
    ]
    slices, _ = _read_series_pixels(kept_datasets)
    valid_slices = remove_invalid_image_slices(
        slices,
        min_intensity=MIN_VALID_IMAGE_INTENSITY,
        max_intensity=MAX_VALID_FRAME_INTENSITY,
        min_std=MIN_VALID_IMAGE_STD,
    )
    return _resize_to_dominant_shape(valid_slices) if valid_slices else []


def build_label_mapped_input(slices: list[np.ndarray], config: dict) -> torch.Tensor:
    """Make the label-mapped model input of the images of one series.

    The steps are those of the data pipeline of qcardia-data for a training
    image without augmentation. The lowest value of the series is subtracted
    (ProcessIntensityd, when the training images are cached). Then the
    select_channels step picks evenly spaced images, with zero images added at
    the end of a series with too few (SelectChannelsd). The images are resampled
    to the target size and pixel spacing (RandResample2Dd, with a pixel spacing
    of 1 as in the training NIfTI files) and standardized (StandardizeIntensityd).

    Returns:
        A (1, nr_channels, target_h, target_w) tensor.
    """
    if not slices:
        msg = "No valid images in series"
        raise ValueError(msg)
    data_config = config["data"]
    select_channels = data_config["preprocessing"]["select_channels"]

    image = torch.from_numpy(np.stack(slices).astype(np.float32))
    data = {
        "image": image - image.min(),
        "image_meta_dict": {"pixdim": torch.ones(3)},
    }
    data = SelectChannelsd(
        keys="image",
        nr_channels=select_channels["nr_channels"],
        padding_mode=select_channels["padding_mode"],
    )(data)
    data = RandResample2Dd(
        keys="image",
        label_meta_keys=[None],
        target_pixdim=data_config["target_pixdim"],
        target_size=data_config["target_size"],
        grid_sample_modes=[data_config["image_grid_sample_mode"]],
    )(data)
    data = StandardizeIntensityd(
        keys="image",
        per_channel=data_config["intensity"]["reference_level"] == "channel",
    )(data)
    return data["image"].unsqueeze(0)


def print_class_probs(head_name: str, probs: torch.Tensor, class_names: dict) -> None:
    """Prints every class's predicted probability for a classification head,
    sorted highest first."""
    ranked_idxs = torch.argsort(probs, descending=True).tolist()
    print(f"  {head_name} probabilities:")
    for idx in ranked_idxs:
        name = class_names.get(idx, f"class_{idx}")
        print(f"    {name:>16}: {probs[idx]:.4f}")


def _is_psir(datasets: list[pydicom.Dataset]) -> bool:
    """True if a series has negative values after its rescale, the test that
    put PSIR after magnitude series in the Siemens training samples."""
    for ds in datasets:
        try:
            if np.min(apply_modality_lut(ds.pixel_array, ds)) < 0:
                return True
        except Exception:
            continue
    return False


def load_series_group_datasets(sequence_dirs: list[Path]) -> list[pydicom.Dataset]:
    """The datasets of a group from `group_sequence_dirs`, one directory after
    the other, with magnitude series before PSIR as in training."""
    series = [load_series_datasets(d) for d in sequence_dirs]
    series.sort(key=_is_psir)  # stable, so the series-number order is kept
    return [ds for datasets in series for ds in datasets]


def build_model_input(sequence_dirs: list[Path], config: dict) -> torch.Tensor | None:
    """Make the model input of a group of directories, or None without images.

    The input is prepared for the kind of model of the config (see the module
    docstring).
    """
    if build_label_class_maps(config) is not None:
        slices = read_training_slices(sequence_dirs)
        return build_label_mapped_input(slices, config) if slices else None
    datasets = load_series_group_datasets(sequence_dirs)
    if not datasets:
        return None
    return build_cardisort_input(
        datasets,
        config["model"]["nr_input_channels"],
        tuple(config["data"]["target_pixdim"]),
        tuple(config["data"]["target_size"]),
        config["data"]["image_grid_sample_mode"],
    )


def classify_sequence_dir(
    sequence_dirs: Path | list[Path],
    model: nn.Module,
    config: dict,
    verbose: bool = False,
) -> tuple[str, str] | None:
    """Predicts the (sequence, plane) label pair for a sequence directory, or
    for a group of directories from `group_sequence_dirs` classified as one.
    Returns None (instead of raising) if the series can't be classified, so
    one malformed series doesn't abort a batch run over many patients."""
    if isinstance(sequence_dirs, Path):
        sequence_dirs = [sequence_dirs]
    try:
        input_tensor = build_model_input(sequence_dirs, config)
        if input_tensor is None:
            return None
        model.eval()
        with torch.no_grad():
            seq_logits, plane_logits = model(input_tensor)
    except Exception as e:
        if verbose:
            print(f"  Skipping {[d.name for d in sequence_dirs]}: {e}")
        return None

    seq_probs = torch.softmax(seq_logits, dim=1).squeeze(0)
    plane_probs = torch.softmax(plane_logits, dim=1).squeeze(0)
    sequence_names, plane_names = get_class_names(config)

    if verbose:
        print_class_probs("sequence", seq_probs, sequence_names)
        print_class_probs("plane", plane_probs, plane_names)

    seq_idx = int(torch.argmax(seq_probs))
    plane_idx = int(torch.argmax(plane_probs))
    return (
        sequence_names.get(seq_idx, f"seq_class_{seq_idx}"),
        plane_names.get(plane_idx, f"plane_class_{plane_idx}"),
    )
