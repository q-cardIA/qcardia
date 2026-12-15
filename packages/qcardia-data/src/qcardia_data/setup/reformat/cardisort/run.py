"""Reformat run of all Cardisort subjects (DICOM and NPZ), with the dataset .csv file.

Typical usage example::

  original_data_path = data_path / "original_data" / "cardisort"
  _reformat_cardisort(
      [original_data_path / "v1_data", original_data_path / "vida_numpy_output"],
      data_path / "reformatted_data",
      original_data_path / "2026-12-07OptimisedSerDescMatchingMRI.csv",
      max_scan_nr_gap=4,
  )
"""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import pandas as pd
from natsort import natsort_keygen, natsorted

from qcardia_data.setup.reformat.cardisort.dicom import _process_dicom_subject
from qcardia_data.setup.reformat.cardisort.npz import (
    DuplicateScanIDError,
    _is_npz_subject,
    _process_npz_subject,
)
from qcardia_data.setup.reformat.cardisort.shared import (
    CSV_COLUMNS,
    _build_series_label_maps,
)

if TYPE_CHECKING:
    from pathlib import Path


def _save_dataset_csv(
    csv_rows: list[dict[str, str | int | float]], csv_path: Path
) -> None:
    """Save the rows of all series as the dataset .csv file.

    The rows are sorted in natural order by SubjectID, SeriesDescription, SeriesID and
    NiftiPath. Columns that are not in CSV_COLUMNS are dropped. The file has an index
    column, like the .csv files of the other reformatted datasets, because
    read_dataset_csv reads the first column as the index.

    Args:
        csv_rows: The rows of all series, one dict per series with the keys in
            CSV_COLUMNS.
        csv_path: The path of the dataset .csv file.
    """
    csv_df = pd.DataFrame(csv_rows, columns=CSV_COLUMNS)  # ty: ignore[invalid-argument-type]
    if not csv_df.empty:
        # Cast to nullable Int64: old rows can miss NrSlices/OriginalNrValidSlices
        # (written as empty), and Int64 writes 3, not 3.0.
        for int_column in ["Sequence", "Plane", "NrSlices", "OriginalNrValidSlices"]:
            numeric_values = pd.to_numeric(csv_df[int_column], errors="coerce")
            csv_df[int_column] = numeric_values.astype("Int64")

        # Natural sort, so e.g. SeriesID "9" comes before "10". The key also works
        # for a mix of numbers, text and empty values.
        natural_key = natsort_keygen()
        csv_df = csv_df.sort_values(
            by=["SubjectID", "SeriesDescription", "SeriesID", "NiftiPath"],
            key=lambda column: column.map(natural_key),
            ignore_index=True,
        )
    csv_df.to_csv(csv_path)


def _reformat_cardisort(
    original_data_paths: list[Path],
    reformatted_data_path: Path,
    mapping_csv_path: Path,
    skip_subjects: set[str] | None = None,
    *,
    max_nr_slices: int | None = None,
    max_scan_nr_gap: int | None = None,
) -> None:
    """Reformat the Cardisort dataset into NIfTI files and one dataset .csv file.

    Subjects can be in DICOM format or in NPZ format. The output is saved in
    "<reformatted_data_path>/cardisort/<SubjectID>/", and the metadata of all series
    in "<reformatted_data_path>/cardisort.csv".

    Args:
        original_data_paths: The source folders, each with one subfolder per subject.
            The subject folder names must be unique over all source folders, which
            reformat.reformat_cardisort checks.
        reformatted_data_path: The folder to save the reformatted data in.
        mapping_csv_path: The path of the series-label mapping file (see
            shared._build_series_label_maps).
        skip_subjects: The subject IDs to skip, e.g. because they are already
            reformatted. If it contains one or more subject IDs, the rows of the
            existing dataset .csv file are kept. If it is None or empty, the existing
            dataset .csv file is replaced. Defaults to None.
        max_nr_slices: The maximum number of slices to save per series. A series with
            more (valid) slices keeps only approximately evenly spaced slices, selected
            with the same method as the SelectChannels transform. Defaults to None,
            which keeps all slices.
        max_scan_nr_gap: The largest step between the scan numbers (NPZ: ScanID
            number, DICOM: SeriesNumber) of the scanner series in one series. A larger
            step starts a new series, so a repeat of the same scan later in the exam is
            not merged with the first scan. Defaults to None, which does not split
            series.

    Raises:
        ValueError: If max_nr_slices is smaller than 1.
        FileNotFoundError: If one of the original data folders or the mapping file
            does not exist.
        DuplicateScanIDError: If the pixels of an NPZ subject do not agree with the
            duplicate ScanID rule (see npz._check_duplicates_with_pixels). All other
            errors of one subject skip only that subject.
    """
    if max_nr_slices is not None and max_nr_slices < 1:
        msg = f"max_nr_slices must be at least 1 or None, got `{max_nr_slices}`"
        raise ValueError(msg)

    for original_data_path in original_data_paths:
        if not original_data_path.exists():
            msg = f"Cardisort original data folder not found at '{original_data_path}'"
            raise FileNotFoundError(msg)

    # The reformatted data is saved in a "cardisort" folder in reformatted_data_path.
    reformatted_dataset_folder_path = reformatted_data_path / "cardisort"
    reformatted_dataset_folder_path.mkdir(exist_ok=True, parents=True)
    reformatted_dataset_csv_path = reformatted_data_path / "cardisort.csv"

    label_maps = _build_series_label_maps(mapping_csv_path)

    # Seed with existing rows when doing an incremental update. Read all values as
    # text, so e.g. the SubjectID "007" stays "007".
    csv_rows: list[dict[str, str | int | float]] = []
    if skip_subjects and reformatted_dataset_csv_path.exists():
        existing_df = pd.read_csv(
            reformatted_dataset_csv_path, dtype=str, keep_default_na=False
        )
        csv_rows = cast(
            "list[dict[str, str | int | float]]", existing_df.to_dict("records")
        )

    # Loop through each source path and reformat all subjects found, in natural order
    # ("subject9" before "subject10").
    for original_data_path in original_data_paths:
        for subject_folder in natsorted(original_data_path.iterdir()):
            if not subject_folder.is_dir():
                continue
            subject_id = subject_folder.name
            if skip_subjects and subject_id in skip_subjects:
                continue

            subject_out_path = reformatted_dataset_folder_path / subject_id

            if _is_npz_subject(subject_folder):
                # NPZ format: images/*.npz and series_descriptions.csv.
                print(f"Reformatting NPZ subject '{subject_id}'")
                process_subject = _process_npz_subject
            else:
                print(f"Reformatting Cardisort subject '{subject_id}'")
                process_subject = _process_dicom_subject

            # Catch unexpected errors per subject to maintain control whether to
            # continue with the next subject, or stop the full reformatting run.
            try:
                subject_csv_rows = process_subject(
                    subject_folder,
                    subject_id,
                    subject_out_path,
                    label_maps,
                    max_nr_slices=max_nr_slices,
                    max_scan_nr_gap=max_scan_nr_gap,
                )
            except DuplicateScanIDError:
                # The duplicate rule is wrong for this subject: raise the error, so the
                # rule can be fixed to be correct for all data.
                raise
            except Exception as e:  # noqa: BLE001
                # Deliberately catch any other error to only warn, without stopping the
                # full reformatting run.
                print(
                    f"Error: could not reformat subject '{subject_id}': {e}, skipping subject"
                )
                continue
            csv_rows.extend(subject_csv_rows)

    _save_dataset_csv(csv_rows, reformatted_dataset_csv_path)
    print(
        "Finished reformatting Cardisort dataset,",
        f"meta data saved at `{reformatted_dataset_csv_path.resolve()}`\n",
    )
