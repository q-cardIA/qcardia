import pydicom
import pytest
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian

from qcardia.cardisort import load_series_datasets

MR_IMAGE_STORAGE = "1.2.840.10008.5.1.4.1.1.4"
SECONDARY_CAPTURE = "1.2.840.10008.5.1.4.1.1.7"


def _write_instance(sequence_dir, name, image_type, sop_class_uid=MR_IMAGE_STORAGE):
    sequence_dir.mkdir(exist_ok=True)
    file_meta = FileMetaDataset()
    file_meta.MediaStorageSOPClassUID = sop_class_uid
    file_meta.MediaStorageSOPInstanceUID = pydicom.uid.generate_uid()
    file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    path = sequence_dir / f"{name}.dcm"
    dataset = FileDataset(str(path), {}, file_meta=file_meta, preamble=b"\0" * 128)
    dataset.SOPClassUID = sop_class_uid
    dataset.SeriesDescription = name
    dataset.ImageType = list(image_type)
    dataset.save_as(path, write_like_original=False)
    return name


def _descriptions(sequence_dir):
    return sorted(str(ds.SeriesDescription) for ds in load_series_datasets(sequence_dir))


def test_an_r1_instance_is_left_out(tmp_path):
    _write_instance(tmp_path / "s", "kept", ["ORIGINAL", "PRIMARY", "M", "MOCO", "NORM"])
    _write_instance(tmp_path / "s", "r1", ["DERIVED", "PRIMARY", "M", "NORM", "R1", "PERF"])

    assert _descriptions(tmp_path / "s") == ["kept"]


def test_other_derived_reconstructions_are_kept(tmp_path):
    _write_instance(tmp_path / "s", "moco", ["ORIGINAL", "PRIMARY", "M", "MOCO"])
    _write_instance(tmp_path / "s", "psir", ["ORIGINAL", "PRIMARY", "R", "DIS2D"])
    _write_instance(tmp_path / "s", "t1map", ["DERIVED", "PRIMARY", "T1 MAP", "MOCO", "T1"])

    assert _descriptions(tmp_path / "s") == ["moco", "psir", "t1map"]


def test_a_seg_instance_is_left_out(tmp_path):
    _write_instance(tmp_path / "s", "kept", ["ORIGINAL", "PRIMARY", "M", "DIS2D"])
    _write_instance(tmp_path / "s", "seg", ["ORIGINAL", "PRIMARY", "M", "DIS2D", "SEG"])

    assert _descriptions(tmp_path / "s") == ["kept"]


@pytest.mark.parametrize("value", ["R10", "R1MAP", "NOTR1", "SEGMENTATION", "SEGS"])
def test_a_value_that_only_contains_a_skipped_one_is_kept(tmp_path, value):
    _write_instance(tmp_path / "s", "kept", ["DERIVED", "PRIMARY", "M", value])

    assert _descriptions(tmp_path / "s") == ["kept"]


def test_a_secondary_capture_instance_is_still_left_out(tmp_path):
    _write_instance(tmp_path / "s", "kept", ["ORIGINAL", "PRIMARY", "M"])
    _write_instance(
        tmp_path / "s", "screenshot", ["DERIVED", "SECONDARY"], SECONDARY_CAPTURE
    )

    assert _descriptions(tmp_path / "s") == ["kept"]


@pytest.mark.parametrize("value", ["R1", "SEG"])
def test_a_directory_of_only_skipped_instances_gives_nothing(tmp_path, value):
    for index in range(3):
        _write_instance(
            tmp_path / "s", f"{value}_{index}", ["DERIVED", "PRIMARY", "M", value, "PERF"]
        )

    assert load_series_datasets(tmp_path / "s") == []
