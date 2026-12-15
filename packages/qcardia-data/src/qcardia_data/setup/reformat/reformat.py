from collections import Counter
from pathlib import Path

import pandas as pd

from qcardia_data.setup.reformat.cardisort import _reformat_cardisort
from qcardia_data.setup.reformat.mm1 import _reformat_mm1
from qcardia_data.setup.reformat.mm2 import _reformat_mm2


def remove_folder(path: Path) -> None:
    """Remove a file or folder recursively

    Args:
        path (Path): path of file or folder to remove
    """
    if path.is_file():
        path.unlink()
    else:
        for child in path.iterdir():
            remove_folder(child)
        path.rmdir()


def reformat_check(
    original_data_path: Path,
    reformatted_data_path: Path,
    dataset_name: str,
    overwrite: bool,
) -> int:
    """Check if the dataset can and should be reformatted.

    Assumes no manual changes have been made to already reformatted data. If manual
    changes have been made that result in errors, removing the .csv will trigger a
    re-reformatted.

    Side effect: removes the reformatted data folder and .csv file if overwrite is
    True, and the reformatted data folder if the .csv file is missing.

    Args:
        original_data_path (Path): path to the original data folder
        reformatted_data_path (Path): path to the reformatted data folder
        dataset_name (str): name of the dataset
        overwrite (bool): whether to force overwrite the reformatted data

    Returns:
        int: state of the dataset, either -1, 0, or 1:
            -1: unuseable (original dataset unavailable, and isn't yet reformatted)
             0: directly useable (reformatted dataset is already present)
             1: requires reformatting (reformatted dataset unavailable, invalid, or
                should be overwritten)

    """
    print(f"Checking dataset '{dataset_name}'", end=" | ")

    reformatted_dataset_folder_path = reformatted_data_path / dataset_name
    reformatted_dataset_csv_path = reformatted_data_path / f"{dataset_name}.csv"

    if reformatted_dataset_csv_path.exists():
        print(f"csv file found, overwrite = {overwrite}", end=" | ")
        if overwrite:
            print(
                f"Removing '{reformatted_dataset_folder_path}'"
                + f" and '{reformatted_dataset_csv_path}'"
            )
            remove_folder(reformatted_dataset_folder_path)
            reformatted_dataset_csv_path.unlink()
        else:
            print(f"Skipping {dataset_name}")
            return 0  # directly useable

    if reformatted_dataset_folder_path.exists():
        print(
            "Found data folder, but no .csv file"
            + f" | Removing '{reformatted_dataset_folder_path}'"
        )
        remove_folder(reformatted_dataset_folder_path)

    if not original_data_path.exists():
        print(f"original data folder not found: '{original_data_path}'")
        return -1  # unuseable

    print(f"Reformatting dataset `{dataset_name}` into `{reformatted_data_path}`:")
    return 1  # useable after reformatting


def reformat_mm1(data_path: Path, overwrite: bool = False) -> bool:
    """Reformat the M&Ms dataset from the original format to the reformatted format

    Args:
        data_path (Path): path to the data folder
        overwrite (bool, optional): whether to force overwrite the reformatted version.
            Defaults to False.

    Returns:
        bool: whether the M&Ms dataset was reformatted succesfully
    """
    original_data_path = data_path / "original_data" / "MnM"
    reformatted_data_path = data_path / "reformatted_data"

    reformat_state = reformat_check(
        original_data_path, reformatted_data_path, "mm1", overwrite
    )

    if reformat_state < 0:
        return False

    if reformat_state > 0:
        _reformat_mm1(
            original_data_path / "dataset",
            original_data_path
            / "211230_M&Ms_Dataset_information_diagnosis_opendataset.csv",
            reformatted_data_path,
        )
    return True


def reformat_mm2(data_path: Path, overwrite: bool = False) -> bool:
    """Reformat the M&Ms-2 dataset from the original format to the reformatted format

    Args:
        data_path (Path): path to the data folder
        overwrite (bool, optional): whether to force overwrite the reformatted version.
            Defaults to False.

    Returns:
        bool: whether the M&Ms-2 dataset was reformatted succesfully
    """
    original_data_path = data_path / "original_data" / "MnM2"
    reformatted_data_path = data_path / "reformatted_data"

    reformat_state = reformat_check(
        original_data_path, reformatted_data_path, "mm2", overwrite
    )

    if reformat_state < 0:
        return False

    if reformat_state > 0:
        _reformat_mm2(
            original_data_path / "dataset",
            original_data_path / "dataset_information.csv",
            reformatted_data_path,
        )
    return True


def reformat_cardisort(
    data_path: Path,
    *,
    overwrite: bool = False,
    max_nr_slices: int | None = None,
    max_scan_nr_gap: int | None = None,
) -> None:
    """Reformat the Cardisort dataset into NIfTI files and a dataset .csv file.

    Assumed folder structure (a missing source folder is skipped)::

      data/
      └─ original_data/
         └─ cardisort/
            ├─ champ_data/
            ├─ new_data/
            ├─ sola_numpy_output/
            ├─ v1_data/
            ├─ vida_numpy_output/
            └─ 2026-12-07OptimisedSerDescMatchingMRI.csv  (series-label mapping)

    Each source folder has one subfolder per subject. Subject folder names must be
    unique over all source folders.

    Args:
        data_path: The path of the data folder.
        overwrite: A flag indicating whether to remove the reformatted Cardisort data
            and reformat all subjects. If False and the dataset .csv file exists, an
            incremental reformat runs: only subjects that are not in the dataset .csv
            file are reformatted (also subjects without saved series in an earlier
            run), and existing rows and files do not change. Use overwrite=True after
            a change of the reformat code or the mapping file. Defaults to False.
        max_nr_slices: The maximum number of slices to save per series, selected
            approximately evenly spaced. An incremental reformat only applies it to
            the new subjects. Defaults to None, which keeps all slices.
        max_scan_nr_gap: The largest step between the scan numbers of the scanner
            series in one series, so a repeat of the same scan later in the exam is a
            separate series (see _reformat_cardisort). Defaults to None, which does
            not split series.

    Raises:
        ValueError: If max_nr_slices is smaller than 1, or if a subject folder name
            (case-insensitive) is in more than one source folder.
        FileNotFoundError: If the series-label mapping file does not exist.
        DuplicateScanIDError: If the pixels of an NPZ subject do not agree with the
            duplicate ScanID rule. This stops the run.
    """
    # Check before reformat_check, which can remove the existing reformatted data.
    if max_nr_slices is not None and max_nr_slices < 1:
        msg = f"max_nr_slices must be at least 1 or None, got `{max_nr_slices}`"
        raise ValueError(msg)

    original_data_path = data_path / "original_data" / "cardisort"

    sub_folders = [
        "v1_data",
        "new_data",
        "champ_data",
        "vida_numpy_output",
        "sola_numpy_output",
    ]

    source_paths = [
        original_data_path / sub_folder
        for sub_folder in sub_folders
        if (original_data_path / sub_folder).exists()
    ]
    reformatted_data_path = data_path / "reformatted_data"
    reformatted_csv = reformatted_data_path / "cardisort.csv"

    if not source_paths:
        print(
            "No cardisort source data found",
            f"(checked folders {sub_folders} in {original_data_path.resolve()})",
        )
        return

    # Check csv before reformat_check, to prevent premature removal of the existing
    # reformatted data.
    mapping_csv_path = original_data_path / "2026-12-07OptimisedSerDescMatchingMRI.csv"
    if not mapping_csv_path.exists():
        msg = f"Cardisort series-label mapping file not found at '{mapping_csv_path}'"
        raise FileNotFoundError(msg)

    # Check duplicate subject folders: each subject is saved in a folder with its name,
    # thus the files of two subjects with the same name would replace each other.
    subject_folders = [
        subject_folder
        for source_path in source_paths
        for subject_folder in source_path.iterdir()
        if subject_folder.is_dir()
    ]
    name_counts = Counter(
        subject_folder.name.casefold() for subject_folder in subject_folders
    )
    duplicate_folders = [
        f"{subject_folder.parent.name}/{subject_folder.name}"
        for subject_folder in subject_folders
        if name_counts[subject_folder.name.casefold()] > 1
    ]
    if duplicate_folders:
        msg = (
            "Cardisort subject folder names must be unique over all source folders, "
            f"found the same name in: {duplicate_folders}"
        )
        raise ValueError(msg)

    if overwrite or not reformatted_csv.exists():
        # Full reformat: remove the existing output, then reformat all subjects.
        reformat_check(
            original_data_path, reformatted_data_path, "cardisort", overwrite=True
        )
        _reformat_cardisort(
            source_paths,
            reformatted_data_path,
            mapping_csv_path,
            max_nr_slices=max_nr_slices,
            max_scan_nr_gap=max_scan_nr_gap,
        )
        return

    # Incremental reformat: only reformat the subjects that are not in the .csv file.
    # Read all values as text, so e.g. the SubjectID "NA" stays "NA".
    done_ids = set(
        pd.read_csv(  # ty: ignore[no-matching-overload]
            reformatted_csv, usecols=["SubjectID"], dtype=str, keep_default_na=False
        )["SubjectID"]
    )
    all_ids = {subject_folder.name for subject_folder in subject_folders}
    new_ids = all_ids - done_ids

    if not new_ids:
        print("cardisort | All subjects already reformatted, nothing to do.")
        return

    print(
        f"cardisort | {len(new_ids)} new subject(s) found, running incremental reformat."
    )
    _reformat_cardisort(
        source_paths,
        reformatted_data_path,
        mapping_csv_path,
        skip_subjects=done_ids,
        max_nr_slices=max_nr_slices,
        max_scan_nr_gap=max_scan_nr_gap,
    )
