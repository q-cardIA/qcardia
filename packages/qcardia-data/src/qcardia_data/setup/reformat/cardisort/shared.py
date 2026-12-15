"""Shared functions for DICOM and NPZ Cardisort subjects.

The functions give the series labels from the mapping file, save the NIfTI file of a
series, and build the rows of the dataset .csv file.

Typical usage example::

  label_maps = _build_series_label_maps(mapping_csv_path)
  series_label, sequence_idx, plane_idx = label_maps.classify("Cine SAX")
  saved_series = _save_series_nifti(
      slices, series_id, subject_id, subject_out_path, used_filenames
  )  # None if the series has no valid slices
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, TypeVar

import nibabel as nib
import numpy as np
import pandas as pd
import skimage.transform

from qcardia_data.setup.reformat.utils import remove_invalid_image_slices
from qcardia_data.utils import evenly_spaced_idxs

if TYPE_CHECKING:
    from collections.abc import Callable

# Columns of the dataset .csv file, one row per saved series. An empty value (NaN)
# means unknown; Sequence and Plane use -1 for a series without a label, which allows
# keeping the integer data type for the class indices.
CSV_COLUMNS: list[str] = [
    "SubjectID",  # name of the subject folder
    "SeriesID",  # ProtocolName (Siemens), SeriesInstanceUID (Philips/GE), ScanID (NPZ)
    "SeriesDescription",  # of the first DICOM file, or of the SeriesID (NPZ)
    "SeriesLabel",  # mapping file column of the SeriesDescription, else "NoGroup"
    "Sequence",  # index of the SeriesLabel part before "_", -1 if unknown
    "Plane",  # index of the SeriesLabel part after "_", -1 if unknown
    "VendorName",  # "Siemens", "Philips" or "GE" (from the DICOM Manufacturer)
    "Field",  # magnetic field strength in tesla, NaN for NPZ
    "Rows",  # of the saved image, after the resize to the most common shape
    "Columns",  # of the saved image, after the resize to the most common shape
    "NrSlices",  # number of slices in the saved NIfTI file
    "OriginalNrValidSlices",  # number of valid slices before max_nr_slices is applied
    "PixelSpacingRow",  # DICOM PixelSpacing[0]: mm between rows, NaN for NPZ
    "PixelSpacingCol",  # DICOM PixelSpacing[1]: mm between columns, NaN for NPZ
    "NiftiPath",  # relative to the .csv folder, e.g. "cardisort/<SubjectID>/<file>"
]


def _safe_series_name(series_id: str) -> str:
    """Create a filesystem-safe series name for output filenames.

    Different series IDs can give the same name (e.g. "Cine SAX" and "Cine_SAX"), see
    _unique_nifti_filename.
    """
    safe_name = re.sub(r"[^0-9A-Za-z._-]+", "_", str(series_id)).strip("_.")
    return safe_name or "series"


def _unique_nifti_filename(series_id: str, used_filenames: set[str]) -> str:
    """Return a NIfTI filename for a series that is not used for the subject yet.

    The names are compared casefolded, as Windows file names are case-insensitive. If
    the name is already used, a number is added, e.g. "Cine_SAX_2_image.nii.gz".

    Args:
        series_id: The series ID (see _safe_series_name).
        used_filenames: The casefolded filenames that are already used for the
            subject. The new filename is added to this set.

    Returns:
        The NIfTI filename.
    """
    base_name = _safe_series_name(series_id)
    nifti_filename = f"{base_name}_image.nii.gz"
    number = 2
    while nifti_filename.casefold() in used_filenames:
        nifti_filename = f"{base_name}_{number}_image.nii.gz"
        number += 1
    used_filenames.add(nifti_filename.casefold())
    return nifti_filename


# Tokens that name a part of a series (e.g. the AIF and HR parts of a perfusion, or
# the MAG and P parts of a flow), see _remove_part_tokens.
_PART_TOKENS = frozenset({"aif", "hr", "lr", "moco", "p", "mag", "psir"})


def _normalise_description_light(value: str) -> str:
    """Normalise a series description for case-insensitive matching.

    The description is normalised by: 1) replacing whitespace with a single space,
    2) replacing repeated underscores with a single underscore, 3) removing spaces and
    underscores at the start and end of the description, and 4) forcing lowercase to
    make the string suitable for caseless comparison. Spaces and underscores stay
    different, see _normalise_description_full.
    """
    # Replace whitespace (space, tab, etc.) with 1 space.
    normalised = re.sub(r"\s+", " ", str(value))

    # Replace one or more underscores with 1 underscore.
    normalised = re.sub(r"_+", "_", normalised)

    # Remove leading/trailing spaces and underscores, and force lowercase.
    return normalised.strip(" _").casefold()


def _normalise_description_full(value: str) -> str:
    """Normalise a series description for case-insensitive matching of its tokens.

    As _normalise_description_light, but spaces are also replaced with underscores.
    Thus "Cine SAX" and "Cine_SAX" give the same result ("cine_sax"), and the tokens
    are the parts between the underscores.
    """
    # Replace whitespace with 1 underscore, then use the light normalisation to
    # replace repeated underscores, remove them at the ends, and force lowercase.
    return _normalise_description_light(re.sub(r"\s+", "_", str(value)))


def _remove_part_tokens(full_desc: str) -> str:
    """Remove the part tokens at the end of a normalised description.

    The part tokens are in _PART_TOKENS. Only the part tokens at the end are removed,
    and the first token is always kept, e.g. "perfusion_hr_moco" gives "perfusion",
    "aortic_flow_mag" gives "aortic_flow", and "flow_p_sax" stays "flow_p_sax".

    The result is the base of the description. SeriesLabelMaps.find_label uses it in
    step 3 (the base in the mapping file) and step 4 (the base in the bases of the
    mapping descriptions, see SeriesLabelMaps.base_description_to_label).

    Args:
        full_desc: A description from _normalise_description_full.

    Returns:
        The description without the part tokens at the end.
    """
    tokens = full_desc.split("_")
    while len(tokens) > 1 and tokens[-1] in _PART_TOKENS:
        tokens.pop()
    return "_".join(tokens)


def _split_series_label(series_label: str) -> tuple[str, str]:
    """Split a series label (e.g. "Cine_SAX") into its sequence and plane parts."""
    label = str(series_label).strip()
    if not label:
        return "", ""
    if "_" not in label:
        return label, ""
    sequence, plane = label.split("_", 1)
    return sequence.strip(), plane.strip()


@dataclass
class SeriesLabelMaps:
    """Lookups from series description to label, and from label parts to indices.

    Attributes:
        light_description_to_label: A dict with the label of each series description,
            normalised with _normalise_description_light.
        full_description_to_label: A dict with the label of each series description,
            normalised with _normalise_description_full.
        base_description_to_label: A dict with the label of each base of a series
            description: the description normalised with _normalise_description_full,
            without its part tokens at the end (see _remove_part_tokens). It has only
            the bases that are not a description in the mapping file themselves, and
            of which all descriptions have the same label.
        sequence_to_index: A dict with the index of each sequence (the label part
            before "_"), in the order of first appearance in the mapping file columns.
        plane_to_index: A dict with the index of each plane (the label part after
            "_"), in the order of first appearance in the mapping file columns.
    """

    light_description_to_label: dict[str, str] = field(default_factory=dict)
    full_description_to_label: dict[str, str] = field(default_factory=dict)
    base_description_to_label: dict[str, str] = field(default_factory=dict)
    sequence_to_index: dict[str, int] = field(default_factory=dict)
    plane_to_index: dict[str, int] = field(default_factory=dict)

    def find_label(self, series_description: str) -> str:
        """Return the label of a description, or "" if it is not in the mapping.

        The description is looked up in 4 steps, from light to full normalisation. The
        first step that finds the description gives the label:

        1. Normalised with _normalise_description_light.
        2. Normalised with _normalise_description_full (spaces become underscores).
        3. As step 2, with the part tokens at the end removed (see
           _remove_part_tokens).
        4. The result of step 3 in the bases of the mapping descriptions (see
           base_description_to_label), e.g. "rest_hr" and "rest" get the label of
           "rest_aif_moco" if "rest" is not in the mapping file.

        Args:
            series_description: The series description to look up.
        """
        light_desc = _normalise_description_light(series_description)
        if light_desc in self.light_description_to_label:
            return self.light_description_to_label[light_desc]
        full_desc = _normalise_description_full(series_description)
        if full_desc in self.full_description_to_label:
            return self.full_description_to_label[full_desc]
        base_desc = _remove_part_tokens(full_desc)
        if base_desc in self.full_description_to_label:
            return self.full_description_to_label[base_desc]
        return self.base_description_to_label.get(base_desc, "")

    def classify(self, series_description: str) -> tuple[str, int, int]:
        """Return the series label, sequence index and plane index of a description.

        A description that is not in the mapping, or that has the label "NoGroup",
        gives ("NoGroup", -1, -1). A label without a plane part gives the plane
        index -1.

        Args:
            series_description: The series description to classify.
        """
        series_label = self.find_label(series_description)
        if not series_label or series_label == "NoGroup":
            return "NoGroup", -1, -1
        sequence, plane = _split_series_label(series_label)
        sequence_idx = self.sequence_to_index.get(sequence, -1) if sequence else -1
        plane_idx = self.plane_to_index.get(plane, -1) if plane else -1
        return series_label, sequence_idx, plane_idx


def _build_series_label_maps(mapping_csv_path: Path) -> SeriesLabelMaps:
    """Build the series label lookups from the mapping .csv file.

    Each column name in the mapping file is a series label, and the values in that
    column are the series descriptions that belong to that label. The sequence and
    plane indices follow the first appearance of each label part in the column order.

    Args:
        mapping_csv_path: The path of the mapping .csv file.

    Returns:
        The lookups. If a description is in more than one column, the first column
        gives its label.

    Raises:
        FileNotFoundError: If the mapping file does not exist.
    """
    if not mapping_csv_path.exists():
        msg = f"Cardisort series-label mapping file not found at '{mapping_csv_path}'"
        raise FileNotFoundError(msg)

    mapping_df = pd.read_csv(mapping_csv_path, dtype="string").fillna("")
    light_description_to_label: dict[str, str] = {}
    full_description_to_label: dict[str, str] = {}
    sequences: list[str] = []
    planes: list[str] = []

    for column in mapping_df.columns:
        label_name = str(column).strip()
        if not label_name:
            continue
        sequence, plane = _split_series_label(label_name)
        if sequence:
            sequences.append(sequence)
        if plane:
            planes.append(plane)

        for series_description in mapping_df[column].tolist():
            # The first label wins if a description is in more than one column.
            light_desc = _normalise_description_light(series_description)
            if light_desc:
                light_description_to_label.setdefault(light_desc, label_name)
            full_desc = _normalise_description_full(series_description)
            if full_desc:
                full_description_to_label.setdefault(full_desc, label_name)

    # The bases of the descriptions (see SeriesLabelMaps.find_label, step 4). A base
    # with more than 1 label is left out, e.g. "flow" when the mapping file has
    # "flow_mag" (Flow) and "flow_p" (NoGroup).
    base_to_labels: dict[str, set[str]] = {}
    for full_desc, label_name in full_description_to_label.items():
        base_desc = _remove_part_tokens(full_desc)
        if base_desc not in full_description_to_label:
            base_to_labels.setdefault(base_desc, set()).add(label_name)
    base_description_to_label = {
        base_desc: labels.pop()
        for base_desc, labels in base_to_labels.items()
        if len(labels) == 1
    }

    # dict.fromkeys removes duplicates and keeps the first-seen order, so the
    # indices are stable for the same mapping file.
    return SeriesLabelMaps(
        light_description_to_label=light_description_to_label,
        full_description_to_label=full_description_to_label,
        base_description_to_label=base_description_to_label,
        sequence_to_index={
            sequence: idx for idx, sequence in enumerate(dict.fromkeys(sequences))
        },
        plane_to_index={plane: idx for idx, plane in enumerate(dict.fromkeys(planes))},
    )


def _scan_nr_to_int(value: object) -> int | None:
    """Convert a scan number (ScanID number or SeriesNumber) to int, else None."""
    try:
        return int(str(value).strip())
    except ValueError:
        return None


T = TypeVar("T")


def _split_at_scan_nr_gaps(
    series_parts: list[T],
    scan_nr: Callable[[T], object],
    max_scan_nr_gap: int | None,
) -> list[list[T]]:
    """Split the parts of one series where the scan numbers have a large step.

    A series can merge more than one scanner series of the same kind. Its parts (e.g.
    AIF, HR and MOCO of a perfusion, or the slices of a cine stack) have scan numbers
    close together. A repeat of the same scan later in the exam has a large step in
    the scan numbers. The unique scan numbers are sorted, and a new group starts at
    each step larger than max_scan_nr_gap.

    Args:
        series_parts: The parts of one series, e.g. ScanIDs or DICOM datasets.
        scan_nr: A function that gets the scan number of a series part as it is
            stored, e.g. "16" or a DICOM SeriesNumber. It is converted with
            _scan_nr_to_int, so a value that is not a whole number is unknown.
        max_scan_nr_gap: The largest step between the scan numbers of one group. None
            does not split.

    Returns:
        The groups of series parts, one per output series after the split, in the
        order of their scan numbers. The series parts in each group keep their input
        order. Series parts without a scan number go into the first group.
    """
    if max_scan_nr_gap is None:
        return [series_parts]
    part_nrs = [_scan_nr_to_int(scan_nr(part)) for part in series_parts]
    unique_nrs = sorted({nr for nr in part_nrs if nr is not None})
    group_idx_of_nr: dict[int | None, int] = {}
    group_idx = 0
    for idx, nr in enumerate(unique_nrs):
        if idx > 0 and nr - unique_nrs[idx - 1] > max_scan_nr_gap:
            group_idx += 1
        group_idx_of_nr[nr] = group_idx

    groups: list[list[T]] = [[] for _ in range(group_idx + 1)]
    for part, nr in zip(series_parts, part_nrs, strict=True):
        groups[group_idx_of_nr.get(nr, 0)].append(part)
    return groups


def _resize_to_dominant_shape(slices: list[np.ndarray]) -> list[np.ndarray]:
    """Resize slices that do not have the most common spatial shape to that shape."""
    shape_counts = Counter(image_slice.shape for image_slice in slices)
    dominant_shape = shape_counts.most_common(1)[0][0]
    return [
        (
            image_slice
            if image_slice.shape == dominant_shape
            else skimage.transform.resize(
                image_slice,
                dominant_shape,
                order=1,
                preserve_range=True,
                anti_aliasing=True,
            ).astype(image_slice.dtype)
        )
        for image_slice in slices
    ]


def _limit_nr_slices(
    slices: list[np.ndarray], max_nr_slices: int | None
) -> list[np.ndarray]:
    """Keep at most max_nr_slices approximately evenly spaced slices.

    Uses the same selection method as the SelectChannels transform of the data
    pipeline (see evenly_spaced_idxs). Series with max_nr_slices slices or fewer are
    kept as they are: no slices are added or duplicated.

    Args:
        slices: The image slices of the series.
        max_nr_slices: The maximum number of slices to keep. None keeps all slices.

    Returns:
        The kept slices, in their original order.
    """
    if max_nr_slices is None or len(slices) <= max_nr_slices:
        return slices

    kept_idxs = evenly_spaced_idxs(len(slices), max_nr_slices).tolist()
    return [slices[idx] for idx in kept_idxs]


def _save_series_nifti(
    slices: list[np.ndarray],
    series_id: str,
    subject_id: str,
    subject_out_path: Path,
    used_filenames: set[str],
    *,
    dtype: type[np.generic] | None = None,
    max_nr_slices: int | None = None,
) -> tuple[np.ndarray, str, int] | None:
    """Filter, resize, limit, stack and save the slices of a series as NIfTI.

    The invalid slices are removed (see remove_invalid_image_slices). The valid slices
    are resized to their most common shape (see _resize_to_dominant_shape), limited to
    max_nr_slices (see _limit_nr_slices) and stacked on the last axis.

    Args:
        slices: The 2D image slices of the series.
        series_id: The series ID, used for the output filename.
        subject_id: The subject ID, only used in log messages.
        subject_out_path: The folder to save the NIfTI file in, created if needed.
        used_filenames: The casefolded NIfTI filenames that are already used for the
            subject. The filename of this series is added (see
            _unique_nifti_filename).
        dtype: The data type to cast the stacked image to before saving. Defaults to
            None, which keeps the input data type.
        max_nr_slices: The maximum number of (valid) slices to save, selected
            approximately evenly spaced. Defaults to None, which keeps all slices.

    Returns:
        A tuple of the stacked image, the NIfTI filename and the number of valid
        slices before max_nr_slices is applied, or None if the series is skipped.
    """
    if not slices:
        return None

    # Remove invalid slices, for DICOM and NPZ. The raw stored pixel values are used
    # (the DICOM rescale slope and intercept are not applied). A slice is invalid when:
    # 1) a value is below 0. Stored values are expected to be 0 or more. A negative
    #    value usually shows a processing artifact, and the slice must be omitted. DICOM
    #    images that store negative values with an offset (a negative RescaleIntercept)
    #    are kept.
    # 2) a value is above 7000. MRI images are expected to have 12 bits per pixel
    #    (maximum 4095). The limit of 7000 keeps some outliers, as a value between the
    #    expected maximum value and the clearly wrong value of 10000.
    # 3) all values are (almost) the same, e.g. an all-black slice without information.
    #    This is a standard deviation below 1e-4 (0.0 plus a tolerance).
    # 4) a value is NaN or infinite. This can occur only for float values, e.g. in an
    #    NPZ file. The int16 cast of an NPZ series would change these values to
    #    incorrect integers.
    valid_slices = remove_invalid_image_slices(
        slices, min_intensity=0.0, max_intensity=7000.0, min_std=1e-4
    )
    if not valid_slices:
        print(
            f"  Warning: no valid slices in series '{series_id}' for subject '{subject_id}', skipping series"
        )
        return None
    valid_slices = _resize_to_dominant_shape(valid_slices)
    original_nr_valid_slices = len(valid_slices)
    valid_slices = _limit_nr_slices(valid_slices, max_nr_slices)
    try:
        stacked_image = np.stack(valid_slices, axis=-1)
    except ValueError as e:  # intercept and show error without stopping reformatting
        print(
            f"  Error: could not stack series '{series_id}' for subject '{subject_id}': {e}, skipping series"
        )
        return None
    if dtype is not None:
        stacked_image = stacked_image.astype(dtype)

    # NIfTI pixdims are 1.0 on purpose: the real pixdims are often unknown, and a model
    # could learn shortcuts from them (e.g. a pixdim that happens to be common for one
    # class in the training data). Only the in-plane DICOM PixelSpacing is kept, in the
    # dataset .csv file (NPZ files have none).
    nifti_affine = np.eye(4, dtype=np.float32)

    # Use the generic image key "image" in the filename: the data pipeline needs an
    # image key, and a key per sequence (e.g. "cine") adds nothing for the mixed
    # Cardisort series.
    nifti_filename = _unique_nifti_filename(series_id, used_filenames)

    # Only create the subject folder when there is a series to save, so subjects without
    # valid series do not leave an empty folder.
    subject_out_path.mkdir(parents=True, exist_ok=True)
    nib.save(
        nib.Nifti1Image(stacked_image, affine=nifti_affine),
        subject_out_path / nifti_filename,
    )
    return stacked_image, nifti_filename, original_nr_valid_slices


def _build_csv_row(
    subject_id: str,
    series_id: str,
    series_description: str,
    *,
    label_maps: SeriesLabelMaps,
    stacked_image: np.ndarray,
    nifti_filename: str,
    original_nr_valid_slices: int,
    vendor_name: str,
    field_strength: float = np.nan,
    pixel_spacing_row: float = np.nan,
    pixel_spacing_col: float = np.nan,
) -> dict[str, str | int | float]:
    """Build the dataset .csv row (with the keys in CSV_COLUMNS) of a saved series."""
    series_label, sequence_idx, plane_idx = label_maps.classify(series_description)
    return {
        "SubjectID": subject_id,
        "SeriesID": series_id,
        "SeriesDescription": series_description,
        "SeriesLabel": series_label,
        "Sequence": sequence_idx,
        "Plane": plane_idx,
        "VendorName": vendor_name,
        "Field": field_strength,
        "Rows": stacked_image.shape[0],
        "Columns": stacked_image.shape[1],
        "NrSlices": stacked_image.shape[-1],  # slices are stacked on the last axis
        "OriginalNrValidSlices": original_nr_valid_slices,
        "PixelSpacingRow": pixel_spacing_row,
        "PixelSpacingCol": pixel_spacing_col,
        "NiftiPath": (
            Path("cardisort") / subject_id / nifti_filename
        ).as_posix(),  # ensure consistent forward slashes on every OS
    }
