from pathlib import Path

import pydicom
import pytest
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian

from qcardia.cardisort import (
    _cluster_by_acquisition_time,
    find_copied_files,
    get_acquisition_time_seconds,
    get_sequence_dirs,
    group_sequence_dirs,
    load_series_datasets,
    read_series_header,
)
from qcardia.series import BaseSeries

MR_IMAGE_STORAGE = "1.2.840.10008.5.1.4.1.1.4"


def _header(**attributes) -> pydicom.Dataset:
    header = pydicom.Dataset()
    for keyword, value in attributes.items():
        setattr(header, keyword, value)
    return header


def _write_series_dir(
    parent: Path,
    name: str,
    *,
    manufacturer: str = "SIEMENS",
    sop_class_uid: str = MR_IMAGE_STORAGE,
    **attributes,
) -> Path:
    """A directory holding one minimal DICOM header file, as read_series_header reads it."""
    sequence_dir = parent / name
    sequence_dir.mkdir()
    file_meta = FileMetaDataset()
    file_meta.MediaStorageSOPClassUID = sop_class_uid
    file_meta.MediaStorageSOPInstanceUID = pydicom.uid.generate_uid()
    file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    dataset = FileDataset(
        str(sequence_dir / "image.dcm"), {}, file_meta=file_meta, preamble=b"\0" * 128
    )
    dataset.SOPClassUID = sop_class_uid
    dataset.Manufacturer = manufacturer
    for keyword, value in attributes.items():
        setattr(dataset, keyword, value)
    dataset.save_as(sequence_dir / "image.dcm", write_like_original=False)
    return sequence_dir


def test_acquisition_time_reads_a_time_of_day():
    assert get_acquisition_time_seconds(
        _header(AcquisitionTime="123456.5")
    ) == 12 * 3600 + 34 * 60 + 56.5


def test_acquisition_time_prefers_the_datetime_field_and_drops_its_utc_offset():
    header = _header(
        AcquisitionDateTime="20240101123456.000+0200", AcquisitionTime="010101"
    )
    assert get_acquisition_time_seconds(header) == 12 * 3600 + 34 * 60 + 56.0


def test_acquisition_time_falls_back_through_the_other_fields():
    assert get_acquisition_time_seconds(_header(SeriesTime="000130")) == 90.0
    assert get_acquisition_time_seconds(_header(ContentTime="000130")) == 90.0


def test_acquisition_time_accepts_a_value_that_stops_early():
    assert get_acquisition_time_seconds(_header(AcquisitionTime="12")) == 12 * 3600
    assert get_acquisition_time_seconds(_header(AcquisitionTime="1234")) == 45240.0


def test_acquisition_time_is_none_when_no_field_is_readable():
    malformed = pydicom.Dataset()
    malformed.add_new(0x00080032, "SH", "oops")  # AcquisitionTime, VR widened to skip
    assert get_acquisition_time_seconds(_header()) is None
    assert get_acquisition_time_seconds(malformed) is None


def _dirs(count):
    return [Path(f"series_{i}") for i in range(count)]


def test_cluster_keeps_near_simultaneous_directories_together():
    group = _dirs(3)
    times = dict(zip(group, [100.0, 101.5, 103.0], strict=True))
    assert _cluster_by_acquisition_time(group, times) == [group]


def test_cluster_splits_a_repeat_later_in_the_exam():
    group = _dirs(4)
    times = dict(zip(group, [100.0, 102.0, 115.0, 116.0], strict=True))
    assert _cluster_by_acquisition_time(group, times) == [group[:2], group[2:]]


def test_cluster_keeps_a_long_run_of_small_steps_together():
    group = _dirs(10)
    times = {d: 100.0 + 5 * i for i, d in enumerate(group)}
    assert _cluster_by_acquisition_time(group, times) == [group]


def test_cluster_measures_elapsed_time_not_series_number_order():
    """A series-number walk overstates the step between two runs.

    A Siemens perfusion run numbers its AIF series first, but gives it a time about
    three seconds later than its motion-corrected series. The step from one run's
    last series number to the next run's first is then the real gap plus that
    offset, which splits one acquisition in two.
    """
    group = _dirs(8)
    times = dict(
        zip(
            group,
            [103.0, 100.0, 100.2, 100.4, 113.0, 110.0, 110.2, 110.4],
            strict=True,
        )
    )
    assert _cluster_by_acquisition_time(group, times) == [group]


def test_cluster_returns_each_cluster_in_the_order_it_was_given():
    group = _dirs(4)
    times = dict(zip(group, [102.0, 100.0, 140.0, 142.0], strict=True))
    assert _cluster_by_acquisition_time(group, times) == [group[:2], group[2:]]


def test_cluster_keeps_a_directory_without_a_time_in_place():
    group = _dirs(3)
    times = {group[0]: 100.0, group[1]: None, group[2]: 103.0}
    assert _cluster_by_acquisition_time(group, times) == [group]


def test_group_sequence_dirs_groups_the_parts_of_one_siemens_acquisition(tmp_path):
    common = {"ProtocolName": "Perfusion"}
    aif = _write_series_dir(
        tmp_path, "aif", SeriesNumber=12, AcquisitionTime="100000.0", **common
    )
    moco = _write_series_dir(
        tmp_path, "moco", SeriesNumber=13, AcquisitionTime="100002.0", **common
    )
    assert group_sequence_dirs([moco, aif]) == [[aif, moco]]


def test_group_sequence_dirs_splits_a_repeat_of_the_same_protocol(tmp_path):
    common = {"ProtocolName": "Aortic Flow"}
    first = _write_series_dir(
        tmp_path, "flow", SeriesNumber=4, AcquisitionTime="100000.0", **common
    )
    repeat = _write_series_dir(
        tmp_path, "flow_repeat", SeriesNumber=9, AcquisitionTime="100058.0", **common
    )
    assert group_sequence_dirs([first, repeat]) == [[first], [repeat]]


def test_group_sequence_dirs_leaves_other_vendors_alone(tmp_path):
    common = {"ProtocolName": "Cine SAX"}
    first = _write_series_dir(
        tmp_path,
        "philips_1",
        manufacturer="Philips Medical Systems",
        SeriesNumber=1,
        AcquisitionTime="100000.0",
        **common,
    )
    second = _write_series_dir(
        tmp_path,
        "philips_2",
        manufacturer="Philips Medical Systems",
        SeriesNumber=2,
        AcquisitionTime="100001.0",
        **common,
    )
    assert group_sequence_dirs([first, second]) == [[first], [second]]


@pytest.mark.parametrize("copy_folder", ["cardisort", "CardiSort"])
def test_get_sequence_dirs_leaves_out_copies_segmentations_hidden_folders_and_files(
    tmp_path: Path, copy_folder: str
) -> None:
    """Only the series folders of an exam are listed, in natural order."""
    for name in [
        "series_10",
        "series_2",
        copy_folder,
        "series_2_segmentation",
        ".cache",
    ]:
        (tmp_path / name).mkdir()
    (tmp_path / "DICOMDIR").write_bytes(b"")

    assert get_sequence_dirs(tmp_path) == [
        tmp_path / "series_2",
        tmp_path / "series_10",
    ]


def _write_images(sequence_dir: Path, series: str, n_images: int) -> list[Path]:
    """Write the images of a series. The same series and number give the same image."""
    sequence_dir.mkdir(exist_ok=True)
    paths = []
    for number in range(n_images):
        path = sequence_dir / f"{series}_{number}.dcm"
        file_meta = FileMetaDataset()
        file_meta.MediaStorageSOPClassUID = MR_IMAGE_STORAGE
        file_meta.MediaStorageSOPInstanceUID = pydicom.uid.generate_uid()
        file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
        dataset = FileDataset(str(path), {}, file_meta=file_meta, preamble=b"\0" * 128)
        dataset.SOPClassUID = MR_IMAGE_STORAGE
        dataset.SOPInstanceUID = pydicom.uid.generate_uid(
            entropy_srcs=[series, str(number)]
        )
        dataset.SeriesInstanceUID = pydicom.uid.generate_uid(entropy_srcs=[series])
        dataset.SeriesDescription = series
        dataset.save_as(path, enforce_file_format=True)
        paths.append(path)
    return paths


def test_a_directory_of_copied_images_is_left_out(tmp_path: Path) -> None:
    """The copies are part of a series that has more images in another directory."""
    copies = _write_images(tmp_path / "series_1", "cine", 2)
    _write_images(tmp_path / "series_2", "cine", 4)

    assert get_sequence_dirs(tmp_path) == [tmp_path / "series_2"]
    assert find_copied_files(tmp_path / "series_1") == frozenset(copies)
    assert find_copied_files(tmp_path / "series_2") == frozenset()


def test_the_readers_of_a_directory_leave_out_its_copied_files(tmp_path: Path) -> None:
    """Both directories hold all three cine images, and series_1 holds LGE images too.

    The cine images count in series_2, which holds no other series. In series_1
    the first file in natural order is a copy.
    """
    lge = _write_images(tmp_path / "series_1", "lge", 2)
    copies = _write_images(tmp_path / "series_1", "cine", 3)
    _write_images(tmp_path / "series_2", "cine", 3)
    series_1 = tmp_path / "series_1"

    assert get_sequence_dirs(tmp_path) == [series_1, tmp_path / "series_2"]
    assert find_copied_files(series_1) == frozenset(copies)
    assert find_copied_files(tmp_path / "series_2") == frozenset()
    assert read_series_header(series_1).SeriesDescription == "lge"
    assert [ds.SeriesDescription for ds in load_series_datasets(series_1)] == [
        "lge",
        "lge",
    ]
    assert BaseSeries._folder_files(series_1) == lge


def test_of_two_directories_with_the_same_images_the_first_keeps_them(
    tmp_path: Path,
) -> None:
    """On a tie, an image counts in the first directory in natural order."""
    _write_images(tmp_path / "series_1", "cine", 3)
    copies = _write_images(tmp_path / "series_2", "cine", 3)

    assert get_sequence_dirs(tmp_path) == [tmp_path / "series_1"]
    assert find_copied_files(tmp_path / "series_2") == frozenset(copies)
