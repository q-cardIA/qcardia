import copy

import numpy as np
import pydicom
import pytest
import torch
import yaml
from monai.transforms import EnsureChannelFirstd, LoadImaged, ToTensord
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian
from torch import nn

from qcardia.cardisort import (
    build_label_mapped_input,
    classify_sequence_dir,
    get_class_names,
    load_cardisort_model,
    read_training_slices,
)
from qcardia_data.pipeline.transforms import (
    BuildImageMetaDatad,
    DimensionsTo2Dd,
    Ensure4Dd,
    ProcessIntensityd,
)
from qcardia_data.pipeline.transforms.compose import build_transform
from qcardia_data.setup.reformat.cardisort.dicom import (
    _is_skipped_dicom,
    _read_series_pixels,
)
from qcardia_data.setup.reformat.cardisort.shared import _save_series_nifti
from qcardia_data.setup.reformat.utils import load_dicom_series
from qcardia_models.models import EncoderMLP2dClassifier

MR_IMAGE_STORAGE = "1.2.840.10008.5.1.4.1.1.4"
PRIMARY = ("ORIGINAL", "PRIMARY", "M")

# The data settings of a label-mapped Cardisort run, with a small target size and
# model so the tests run fast.
CONFIG = {
    "dataset": {"key_pairs": [["image", "none"]]},
    "model": {
        "encoder_channels": [4, 8],
        "mlp_channels": [8],
        "max_nr_sequence_classes": 22,
        "max_nr_plane_classes": 18,
    },
    "data": {
        "augmentation": {},
        "dimensionality": "2D",
        "image_grid_sample_mode": "bicubic",
        "label_grid_sample_mode": "nearest",
        "intensity": {
            "clamp": {
                "active": False,
                "max_intensity": "None",
                "min_intensity": "None",
            },
            "normalization_mode": "standardize",
            "reference_level": "channel",
        },
        "label_class_mapping": {"sequence": [4, 6, [11, 12]], "plane": [0, 3]},
        "nr_sample_copies": 0,
        "preprocessing": {
            "rand_remove_channels": {
                "channel_prob": 0.2,
                "is_augmentation": True,
                "min_nr_channels": "nr_channels",
                "prob": 1,
            },
            "select_channels": {
                "is_augmentation": False,
                "mmap_load": False,
                "nr_channels": 5,
                "padding_mode": "zeros",
            },
        },
        "target_pixdim": [1, 1],
        "target_size": [32, 32],
        "to_one_hot": {"active": False, "nr_classes": 0},
        "translate_to_center": False,
    },
}


def _write_image(
    path,
    pixels,
    *,
    instance_number,
    image_type=PRIMARY,
    manufacturer="SIEMENS",
    protocol_name="Cine",
    series_uid="1.2.3",
    series_time="100000",
):
    path.parent.mkdir(parents=True, exist_ok=True)
    file_meta = FileMetaDataset()
    file_meta.MediaStorageSOPClassUID = MR_IMAGE_STORAGE
    file_meta.MediaStorageSOPInstanceUID = pydicom.uid.generate_uid()
    file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    dataset = FileDataset(str(path), {}, file_meta=file_meta, preamble=b"\0" * 128)
    dataset.SOPClassUID = MR_IMAGE_STORAGE
    dataset.Manufacturer = manufacturer
    dataset.ProtocolName = protocol_name
    dataset.SeriesInstanceUID = series_uid
    dataset.SeriesTime = series_time
    dataset.InstanceNumber = instance_number
    dataset.ImageType = list(image_type)
    dataset.Rows, dataset.Columns = pixels.shape
    dataset.SamplesPerPixel = 1
    dataset.PhotometricInterpretation = "MONOCHROME2"
    dataset.BitsAllocated = 16
    dataset.BitsStored = 16
    dataset.HighBit = 15
    dataset.PixelRepresentation = int(pixels.dtype == np.int16)
    dataset.PixelData = pixels.tobytes()
    dataset.save_as(path, enforce_file_format=True)


def _marked_image(mark, shape=(32, 32)):
    """An image with a bright band at rows 2 * mark, so the band shows which image a
    model input channel came from."""
    pixels = np.full(shape, 100, dtype=np.uint16)
    pixels[2 * mark : 2 * mark + 2] = 1000
    return pixels


def _marks(model_input):
    """The mark of the image of each channel, or None for an all-zero channel."""
    return [
        None if torch.all(channel == 0) else int(torch.argmax(channel.mean(dim=1))) // 2
        for channel in model_input[0]
    ]


def _write_marked_series(sequence_dir, marks, **attributes):
    for instance_number, mark in enumerate(marks, start=1):
        _write_image(
            sequence_dir / f"{instance_number}.dcm",
            _marked_image(mark),
            instance_number=instance_number,
            **attributes,
        )


def _model_input(sequence_dirs):
    return build_label_mapped_input(read_training_slices(sequence_dirs), CONFIG)


@pytest.mark.parametrize(
    ("nr_images", "expected_marks"),
    [
        (5, [0, 1, 2, 3, 4]),
        (7, [0, 2, 3, 4, 6]),
        (10, [1, 3, 5, 7, 9]),
        (12, [1, 3, 6, 8, 10]),
    ],
)
def test_five_images_are_picked_as_in_training(tmp_path, nr_images, expected_marks):
    _write_marked_series(tmp_path / "s", range(nr_images))

    assert _marks(_model_input([tmp_path / "s"])) == expected_marks


def test_a_short_series_gets_zero_images_at_the_end(tmp_path):
    _write_marked_series(tmp_path / "s", range(3))

    assert _marks(_model_input([tmp_path / "s"])) == [0, 1, 2, None, None]


def test_invalid_images_are_left_out_before_the_pick(tmp_path):
    constant = np.full((32, 32), 100, dtype=np.uint16)
    too_bright = _marked_image(9)
    too_bright[0, 0] = 7001
    negative = _marked_image(10).astype(np.int16)
    negative[0, 0] = -1
    images = [
        _marked_image(0),
        constant,
        _marked_image(1),
        too_bright,
        _marked_image(2),
        negative,
        _marked_image(3),
        _marked_image(4),
    ]
    for instance_number, pixels in enumerate(images, start=1):
        _write_image(
            tmp_path / "s" / f"{instance_number}.dcm",
            pixels,
            instance_number=instance_number,
        )

    assert _marks(_model_input([tmp_path / "s"])) == [0, 1, 2, 3, 4]


def test_images_are_skipped_by_their_image_type_as_in_training(tmp_path):
    image_types = [
        (PRIMARY, 0),
        (("DERIVED", "SECONDARY", "OTHER"), 5),
        (("DERIVED", "PRIMARY", "T1 MAP"), 1),
        (("ORIGINAL", "PRIMARY", "M", "SEG"), 6),
        (("DERIVED", "PRIMARY", "M", "R1"), 7),
        (PRIMARY, 2),
    ]
    for instance_number, (image_type, mark) in enumerate(image_types, start=1):
        _write_image(
            tmp_path / "s" / f"{instance_number}.dcm",
            _marked_image(mark),
            instance_number=instance_number,
            image_type=image_type,
        )

    assert _marks(_model_input([tmp_path / "s"])) == [0, 1, 2, None, None]


def test_siemens_images_are_ordered_by_series_time_as_in_training(tmp_path):
    _write_marked_series(
        tmp_path / "a", [2, 3], series_uid="1.2.4", series_time="101000"
    )
    _write_marked_series(
        tmp_path / "b", [0, 1], series_uid="1.2.3", series_time="100000"
    )

    marks = _marks(_model_input([tmp_path / "a", tmp_path / "b"]))

    assert marks == [0, 1, 2, 3, None]


def test_other_vendors_order_images_by_instance_number(tmp_path):
    for instance_number, file_name in zip([2, 1, 3], ["1", "2", "3"], strict=True):
        _write_image(
            tmp_path / "s" / f"{file_name}.dcm",
            _marked_image(instance_number),
            instance_number=instance_number,
            manufacturer="Philips Medical Systems",
        )

    assert _marks(_model_input([tmp_path / "s"])) == [1, 2, 3, None, None]


def _training_input(subject_dir, tmp_path, config):
    """The model input of the one series of a subject, made with the reformat, the
    caching transform and the training transform of qcardia-data."""
    (series_datasets,) = load_dicom_series(subject_dir).values()
    kept_datasets = [ds for ds in series_datasets if not _is_skipped_dicom(ds)]
    slices, _ = _read_series_pixels(kept_datasets)
    _, nifti_filename, _ = _save_series_nifti(
        slices, "series", "subject", tmp_path / "nifti", set()
    )

    cached = {"image": tmp_path / "nifti" / nifti_filename}
    for transform in [
        LoadImaged(keys="image", image_only=False),
        EnsureChannelFirstd(keys="image", channel_dim=-1),
        ToTensord(keys="image"),
        Ensure4Dd(keys="image"),
        ProcessIntensityd(keys="image"),
        BuildImageMetaDatad(
            keys="image", reset_meta_dict=True, pixdim=True, intensity=True
        ),
    ]:
        cached = transform(cached)
    (cached,) = DimensionsTo2Dd(keys="image", ignore_selected_frames=True)(cached)
    cached_path = tmp_path / "cached.pt"
    torch.save(cached, cached_path)

    transform = build_transform(
        config, augmentation=False, prediction=False, cached_path_key="cached_path"
    )
    return transform({"cached_path": cached_path})["image"].unsqueeze(0)


@pytest.mark.parametrize("nr_valid_images", [3, 9])
def test_the_input_matches_the_training_pipeline(tmp_path, nr_valid_images):
    # Images of two shapes and with a lowest value above 0, in a target size that
    # crops the rows and pads the columns, so the resize, the shift of the lowest
    # value and the zero padding of the resampling all have an effect.
    rng = np.random.default_rng(0)
    subject_dir = tmp_path / "subject"
    images = []
    for idx in range(nr_valid_images):
        shape = (36, 28) if idx == 1 else (40, 30)
        images.append((rng.integers(200, 3000, shape).astype(np.uint16), PRIMARY))
    images.insert(2, (np.full((40, 30), 500, dtype=np.uint16), PRIMARY))
    images.insert(4, (np.full((40, 30), 8000, dtype=np.uint16), PRIMARY))
    images.insert(
        1, (rng.integers(0, 50, (40, 30)).astype(np.uint16), ("DERIVED", "SECONDARY"))
    )
    for instance_number, (pixels, image_type) in enumerate(images, start=1):
        series_dir = subject_dir / ("a" if instance_number % 2 else "b")
        _write_image(
            series_dir / f"{instance_number}.dcm",
            pixels,
            instance_number=instance_number,
            image_type=image_type,
            series_uid=f"1.2.{instance_number % 2}",
            series_time=f"10000{instance_number % 2}",
        )

    expected = _training_input(subject_dir, tmp_path, CONFIG)
    actual = _model_input([subject_dir / "a", subject_dir / "b"])

    assert actual.shape == (1, 5, 32, 32)
    torch.testing.assert_close(actual, expected)


def _write_run(run_dir, config):
    files_dir = run_dir / "files"
    files_dir.mkdir(parents=True)
    with (files_dir / "config.yaml").open("w") as f:
        yaml.safe_dump({key: {"value": value} for key, value in config.items()}, f)
    torch.manual_seed(0)
    model = EncoderMLP2dClassifier(
        nr_input_channels=5,
        encoder_channels_list=config["model"]["encoder_channels"],
        mlp_channels_list=config["model"]["mlp_channels"],
        nr_head_classes=(4, 3),
    )
    torch.save(model.state_dict(), files_dir / "last_model.pt")


def test_a_label_mapped_run_loads_without_an_activation_before_the_heads(tmp_path):
    _write_run(tmp_path / "run", CONFIG)

    model, config = load_cardisort_model(tmp_path / "run")
    model.eval()
    x = torch.randn(2, 5, 32, 32)
    with torch.no_grad():
        features = model.backbone(x)
        logits = model(x)

    assert config == CONFIG
    assert [head.out_features for head in model.classification_heads] == [4, 3]
    for head, head_logits in zip(model.classification_heads, logits, strict=True):
        torch.testing.assert_close(head_logits, head(features))


def test_a_label_mapped_run_with_unsupported_preprocessing_does_not_load(tmp_path):
    config = copy.deepcopy(CONFIG)
    config["data"]["intensity"]["clamp"]["active"] = True
    _write_run(tmp_path / "run", config)

    with pytest.raises(NotImplementedError, match="clamp"):
        load_cardisort_model(tmp_path / "run")


def test_mapped_classes_are_named_as_in_the_training_metrics():
    sequence_names, plane_names = get_class_names(CONFIG)

    assert sequence_names == {0: "CINE", 1: "PC", 2: "DBLGE|WBLGE", 3: "other"}
    assert plane_names == {0: "SAX", 1: "4CH", 2: "other"}


def test_a_label_mapped_model_classifies_a_series(tmp_path):
    _write_run(tmp_path / "run", CONFIG)
    model, config = load_cardisort_model(tmp_path / "run")
    _write_marked_series(tmp_path / "s", range(6))
    sequence_names, plane_names = get_class_names(config)

    sequence_name, plane_name = classify_sequence_dir(tmp_path / "s", model, config)

    assert sequence_name in sequence_names.values()
    assert plane_name in plane_names.values()


def test_a_label_mapped_model_gives_none_for_a_series_without_valid_images(tmp_path):
    _write_run(tmp_path / "run", CONFIG)
    model, config = load_cardisort_model(tmp_path / "run")
    _write_image(
        tmp_path / "s" / "1.dcm",
        np.full((32, 32), 100, dtype=np.uint16),
        instance_number=1,
    )

    assert classify_sequence_dir(tmp_path / "s", model, config) is None
    assert isinstance(model.feature_activation, nn.Identity)
