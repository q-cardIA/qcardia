import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from qcardia_viewer.model import dicom_model  # noqa: E402


def _model():
    """A DICOMModel without its __init__, which builds state this test does not need."""
    return object.__new__(dicom_model.DICOMModel)


def _dirs(tmp_path, names):
    made = []
    for name in names:
        d = tmp_path / name
        d.mkdir()
        (d / "image.dcm").write_bytes(b"")
        made.append(d)
    return made


@pytest.fixture
def stub(monkeypatch):
    """Stands in for the LLM and records what it was offered."""
    offered = {}

    def disambiguate(class_label, candidates):
        offered["candidates"] = [c["series"] for c in candidates]
        return {"primary_series": candidates[0]["series"]}

    monkeypatch.setattr(dicom_model, "disambiguate_duplicates", disambiguate)
    monkeypatch.setattr(
        dicom_model, "summarize_sequence_dir", lambda d, datasets: {"series": d.name}
    )
    return offered


def test_a_directory_with_no_instances_is_not_offered_as_a_candidate(
    tmp_path, monkeypatch, stub
):
    empty, first, second = _dirs(tmp_path, ["empty", "real_a", "real_b"])
    monkeypatch.setattr(
        dicom_model,
        "load_series_datasets",
        lambda d: [] if d == empty else ["instance"],
    )

    primary, confident = _model()._resolve_primary_dir(
        "CINE_2CH", [empty, first, second], {}
    )

    assert stub["candidates"] == ["real_a", "real_b"]
    assert primary in (first, second)
    assert confident


def test_a_group_whose_directories_all_have_no_instances_falls_back(
    tmp_path, monkeypatch, stub
):
    dirs = _dirs(tmp_path, ["empty_a", "empty_b"])
    monkeypatch.setattr(dicom_model, "load_series_datasets", lambda d: [])

    primary, confident = _model()._resolve_primary_dir("CINE_2CH", dirs, {})

    assert "candidates" not in stub  # the LLM was never asked
    assert primary in dirs
    assert not confident


def test_the_fallback_skips_a_directory_with_no_instances(tmp_path, monkeypatch, stub):
    empty, real = _dirs(tmp_path, ["empty", "real"])
    for i in range(3):  # the empty directory has the most files
        (empty / f"r1_{i}.dcm").write_bytes(b"")
    monkeypatch.setattr(
        dicom_model,
        "load_series_datasets",
        lambda d: [] if d == empty else ["instance"],
    )
    # As when Ollama is not running.
    monkeypatch.setattr(
        dicom_model, "disambiguate_duplicates", Mock(side_effect=ConnectionError)
    )

    primary, confident = _model()._resolve_primary_dir("CINE_2CH", [empty, real], {})

    assert primary == real
    assert not confident
