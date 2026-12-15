"""Reformat of DICOM Cardisort subjects, with one NIfTI file per series.

A series is a group of DICOM files from load_dicom_series: one SeriesInstanceUID
(Philips and GE), or one ProtocolName (Siemens), which can merge more than one scanner
series. Repeats of a scan later in the exam can be split off (see _split_dicom_series).
Unwanted images (segmentations, processed R1 images and screen saves) are skipped per
file by their ImageType (see _is_skipped_dicom), for all vendors. A file filter is
used because on Siemens, these images can be part of the series of their
ProtocolName. NPZ subjects have no ImageType and use the SeriesDescription instead (see
npz._DERIVED_DESCRIPTION_PATTERN).

Typical usage example::

  label_maps = _build_series_label_maps(mapping_csv_path)
  csv_rows = _process_dicom_subject(
      subject_folder, subject_folder.name, subject_out_path, label_maps
  )  # one dataset .csv row per saved series
"""

from __future__ import annotations

from typing import TYPE_CHECKING, SupportsFloat

import numpy as np

from qcardia_data.setup.reformat.cardisort.shared import (
    SeriesLabelMaps,
    _build_csv_row,
    _save_series_nifti,
    _split_at_scan_nr_gaps,
)
from qcardia_data.setup.reformat.utils import dicom_vendor, load_dicom_series

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    import pydicom

# ImageType values of images to skip: segmentations (SEG) and processed R1 images
# (R1). Exact values, so a value that only contains one of these is kept.
_SKIPPED_IMAGE_TYPE_VALUES = {"SEG", "R1"}


def _is_skipped_dicom(dicom_ds: pydicom.Dataset) -> bool:
    r"""Return True for an image that the reformat skips, by its ImageType.

    An image is skipped if the second value of ImageType is SECONDARY (e.g. a screen
    save or a reformat), or if a value of ImageType is in _SKIPPED_IMAGE_TYPE_VALUES
    (e.g. ``DERIVED\PRIMARY\...\SEG``). Other derived images (DERIVED as the first
    value), such as MOCO and PSIR images and parametric maps (e.g.
    ``DERIVED\PRIMARY\T1 MAP``), are kept, as these might be of interest.
    """
    image_type = getattr(dicom_ds, "ImageType", None) or []
    if isinstance(image_type, str):  # one value
        image_type = [image_type]
    values = [str(value).strip().upper() for value in image_type]
    return (len(values) > 1 and values[1] == "SECONDARY") or any(
        value in _SKIPPED_IMAGE_TYPE_VALUES for value in values
    )


def _as_float(value: str | SupportsFloat, default: float = np.nan) -> float:
    """Convert a value (e.g. a DICOM attribute) to float, or return the default."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return float(default)


def _read_series_pixels(
    dicom_datasets: Sequence[pydicom.Dataset],
) -> tuple[list[np.ndarray], int]:
    """Read the 2D pixel arrays of the DICOM files of one series.

    Colour images (e.g. RGB screenshots or thumbnails) are skipped. A multi-frame file
    gives one slice per frame.

    Args:
        dicom_datasets: The DICOM datasets of the series.

    Returns:
        A tuple of the 2D slices and the number of files with pixel data that could
        not be decoded.
    """
    slices: list[np.ndarray] = []
    nr_decode_errors = 0
    for dicom_ds in dicom_datasets:
        if int(getattr(dicom_ds, "SamplesPerPixel", 1) or 1) > 1:
            continue  # colour image
        try:
            img = dicom_ds.pixel_array
        except Exception:  # noqa: BLE001  # decoders raise many error types
            # For example, a compressed transfer syntax without an installed decoder.
            nr_decode_errors += 1
            continue
        if img.ndim == 3:  # noqa: PLR2004  # multi-frame: (frames, rows, columns)
            slices.extend(img)
        elif img.ndim == 2:  # noqa: PLR2004
            slices.append(img)
    return slices, nr_decode_errors


def _split_dicom_series(
    series_to_dicom_datasets: dict[str, list[pydicom.FileDataset]],
    max_scan_nr_gap: int | None,
) -> dict[str, list[pydicom.FileDataset]]:
    """Split each series where the SeriesNumbers have a large step.

    On Siemens, all scanner series with the same ProtocolName are one series (see
    load_dicom_series), also a repeat of the same scan later in the exam. This split
    makes the repeat a separate series (see shared._split_at_scan_nr_gaps). A
    Philips or GE series has one SeriesNumber, thus it is not split.

    Args:
        series_to_dicom_datasets: The DICOM datasets of each series ID, from
            load_dicom_series.
        max_scan_nr_gap: The largest step between the SeriesNumbers in one series.
            None does not split.

    Returns:
        The DICOM datasets of each series ID. The first part of a split series keeps
        the series ID, and the next parts get "_2", "_3", etc.

    Raises:
        ValueError: If the ID of a next part is also an original series ID (e.g.
            "Cine_2" for the second part of "Cine" and a ProtocolName "Cine_2"), which
            would overwrite that series.
    """
    split_series: dict[str, list[pydicom.FileDataset]] = {}
    for series_id, dicom_datasets in series_to_dicom_datasets.items():
        parts = _split_at_scan_nr_gaps(
            dicom_datasets,
            lambda dicom_ds: getattr(dicom_ds, "SeriesNumber", ""),
            max_scan_nr_gap,
        )
        for part_idx, part in enumerate(parts):
            split_id = series_id if part_idx == 0 else f"{series_id}_{part_idx + 1}"
            # A part of another split series cannot get this ID, thus only the
            # original series IDs are checked.
            if part_idx > 0 and split_id in series_to_dicom_datasets:
                msg = (
                    f"Split series ID '{split_id}' is also the ID of another series, "
                    "which would overwrite that series"
                )
                raise ValueError(msg)
            split_series[split_id] = part
    return split_series


def _process_dicom_subject(
    subject_folder: Path,
    subject_id: str,
    subject_out_path: Path,
    label_maps: SeriesLabelMaps,
    *,
    max_nr_slices: int | None = None,
    max_scan_nr_gap: int | None = None,
) -> list[dict[str, str | int | float]]:
    """Reformat one DICOM Cardisort subject into NIfTI files.

    The DICOM files are grouped into series (see load_dicom_series and
    _split_dicom_series), and one NIfTI file is saved per series.

    Args:
        subject_folder: The folder of the subject.
        subject_id: The subject ID.
        subject_out_path: The folder to save the NIfTI files of the subject in.
        label_maps: The lookups to find the label of each series.
        max_nr_slices: The maximum number of slices to save per series. Defaults to
            None, which keeps all slices.
        max_scan_nr_gap: The largest step between the SeriesNumbers in one series (see
            _split_dicom_series). Defaults to None, which does not split series.

    Returns:
        The dataset .csv rows, one per saved series.

    Raises:
        ValueError: If the DICOM manufacturer of the subject is not Siemens, Philips
            or GE (see load_dicom_series), or if a split series ID is also an original
            series ID (see _split_dicom_series).
    """
    series_to_dicom_datasets = load_dicom_series(subject_folder)
    if series_to_dicom_datasets is None:
        print(
            f"Warning: no readable DICOM files with pixel data for subject '{subject_id}', skipping subject"
        )
        return []

    # Split series with a large gap in SeriesNumbers to prevent grouping multiple
    # instances of the same sequence made at different times during the exam.
    series_to_dicom_datasets = _split_dicom_series(
        series_to_dicom_datasets, max_scan_nr_gap
    )

    used_filenames: set[str] = set()
    csv_rows: list[dict[str, str | int | float]] = []
    for series_id, all_series_dicom_datasets in series_to_dicom_datasets.items():
        # Skip unwanted images before the first file gives the header values of the
        # series (below).
        series_dicom_datasets = [
            dicom_ds
            for dicom_ds in all_series_dicom_datasets
            if not _is_skipped_dicom(dicom_ds)
        ]
        if not series_dicom_datasets:
            continue  # no images kept
        slices, nr_decode_errors = _read_series_pixels(series_dicom_datasets)
        if nr_decode_errors:
            print(
                f"  Warning: could not decode pixel data of {nr_decode_errors} file(s) of series '{series_id}' for subject '{subject_id}'"
            )

        saved_series = _save_series_nifti(
            slices,
            series_id,
            subject_id,
            subject_out_path,
            used_filenames,
            max_nr_slices=max_nr_slices,
        )
        if saved_series is None:
            continue
        stacked_image, nifti_filename, original_nr_valid_slices = saved_series

        # Use the header of the first DICOM file for the whole series (for Siemens, a
        # series can merge more scanner series). The in-plane PixelSpacing goes to the
        # dataset .csv file, as the NIfTI pixdims are 1.0.
        first_dicom_ds = series_dicom_datasets[0]
        pixel_spacing = getattr(first_dicom_ds, "PixelSpacing", None) or [
            np.nan,
            np.nan,
        ]
        manufacturer = str(getattr(first_dicom_ds, "Manufacturer", "") or "").strip()
        csv_rows.append(
            _build_csv_row(
                subject_id,
                series_id,
                str(getattr(first_dicom_ds, "SeriesDescription", "")).strip(),
                label_maps=label_maps,
                stacked_image=stacked_image,
                nifti_filename=nifti_filename,
                original_nr_valid_slices=original_nr_valid_slices,
                # The vendor "Siemens", "Philips" or "GE" (see dicom_vendor), else the
                # Manufacturer value.
                vendor_name=dicom_vendor(manufacturer) or manufacturer,
                field_strength=_as_float(
                    getattr(first_dicom_ds, "MagneticFieldStrength", np.nan)
                ),
                pixel_spacing_row=_as_float(pixel_spacing[0]),
                pixel_spacing_col=_as_float(pixel_spacing[1]),
            )
        )

    return csv_rows
