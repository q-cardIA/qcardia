from pathlib import Path

from qcardia_data.setup.reformat import reformat_cardisort, reformat_mm1, reformat_mm2
from qcardia_data.setup.test_splits import test_subjects_mm1, test_subjects_mm2
from qcardia_data.utils import data_to_file


def setup_cine(data_path: Path, overwrite: bool = False) -> None:
    """Reformat and save default test subject split file for M&Ms and M&Ms-2 datasets.

    Args:
        data_path (Path): path to data folder
        overwrite (bool, optional): Force reformat all datasets, overwriting any
            previous reformatted versions. Defaults to False.
    """
    mm1_available = reformat_mm1(data_path, overwrite=overwrite)
    mm2_available = reformat_mm2(data_path, overwrite=overwrite)

    split_path = data_path / "subject_splits" / "default-cine-test-split.yaml"
    split_path.parent.mkdir(exist_ok=True, parents=True)
    test_split = {"test": {}}
    if mm1_available:
        test_split["test"]["mm1"] = test_subjects_mm1(data_path)
    if mm2_available:
        test_split["test"]["mm2"] = test_subjects_mm2()
    data_to_file(test_split, split_path)

    print(f"Split file(s) written to '{split_path}'")


def setup_cardisort(
    data_path: Path,
    *,
    overwrite: bool = False,
    max_nr_slices: int | None = None,
    max_scan_nr_gap: int | None = None,
) -> None:
    """Reformat the Cardisort data and save an empty default test split.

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
            separate series. Defaults to None, which does not split series.

    Raises:
        ValueError: If max_nr_slices is smaller than 1.
        FileNotFoundError: If the Cardisort series-label mapping file does not exist.
        DuplicateScanIDError: If the pixels of an NPZ subject do not agree with the
            duplicate ScanID rule. This stops the run, because the rule must be
            updated.
    """
    reformat_cardisort(
        data_path,
        overwrite=overwrite,
        max_nr_slices=max_nr_slices,
        max_scan_nr_gap=max_scan_nr_gap,
    )

    split_path = data_path / "subject_splits" / "default-cardisort-test-split.yaml"
    split_path.parent.mkdir(exist_ok=True, parents=True)

    # Use an external test set, so the split has no Cardisort test subjects.
    test_split = {"test": {"cardisort": []}}

    data_to_file(test_split, split_path)

    print(f"Split file(s) written to '{split_path}'")
