import nibabel as nib
import numpy as np
import pytest

from qcardia.series import LGESeries


def _lge_with_landmarks(folder, prediction):
    """An LGESeries without its DICOM loading, holding only what saving landmarks reads."""
    series = object.__new__(LGESeries)
    series.folder = folder
    series._rv_insertion_prediction = prediction
    return series


def _saved_volume(output_path):
    """The saved label volume back in (Z, H, W), undoing the transpose and flip of
    save_predictions."""
    return np.transpose(np.asarray(nib.load(output_path / "segmentation.nii").dataobj)[..., ::-1])


def test_save_rv_insertion_points_writes_one_voxel_per_class(tmp_path):
    series = _lge_with_landmarks(tmp_path, np.zeros((1, 16, 16), np.uint8))
    series.save_rv_insertion_points(tmp_path / "out", [[[2.0, 3.0], [11.4, 4.6], None]])

    volume = _saved_volume(tmp_path / "out")
    assert volume[0, 2, 3] == 1
    assert volume[0, 11, 5] == 2
    assert np.count_nonzero(volume) == 2


def test_save_rv_insertion_points_rejects_a_rounding_collision(tmp_path):
    series = _lge_with_landmarks(tmp_path, np.zeros((1, 16, 16), np.uint8))
    with pytest.raises(ValueError, match=r"Landmarks 1 and 2 .* both round to \(6, 6\)"):
        series.save_rv_insertion_points(tmp_path / "out", [[[6.1, 6.1], [5.9, 5.9], None]])
