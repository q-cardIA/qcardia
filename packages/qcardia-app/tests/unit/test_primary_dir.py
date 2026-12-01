import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from qcardia_app.model import dicom_model  # noqa: E402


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


def test_the_model_is_not_asked_when_the_instance_counts_settle_the_group(
    tmp_path, monkeypatch
):
    """A full stack beside a planning acquisition is settled without Ollama.

    try_deterministic_primary resolves the group, so the model is never contacted.
    """
    asked = []
    stack, planning = _dirs(tmp_path, ["full_stack", "planning"])
    instances = {stack: 250, planning: 20}

    monkeypatch.setattr(
        dicom_model, "load_series_datasets", lambda d: ["x"] * instances[d]
    )
    monkeypatch.setattr(
        dicom_model,
        "summarize_sequence_dir",
        lambda d, datasets: {"series": d.name, "n_instances": len(datasets)},
    )
    monkeypatch.setattr(
        dicom_model, "disambiguate_duplicates", lambda *a: asked.append(a) or {}
    )

    primary, confident = _model()._resolve_primary_dir(
        "CINE_SAX", [stack, planning], {}
    )

    assert asked == []
    assert primary == stack
    assert confident


def test_the_model_is_asked_for_a_long_axis_group(tmp_path, monkeypatch):
    """The same counts on a long axis settle nothing, so the group still goes out."""
    asked = []
    large, small = _dirs(tmp_path, ["large", "small"])
    instances = {large: 125, small: 20}

    monkeypatch.setattr(
        dicom_model, "load_series_datasets", lambda d: ["x"] * instances[d]
    )
    monkeypatch.setattr(
        dicom_model,
        "summarize_sequence_dir",
        lambda d, datasets: {"series": d.name, "n_instances": len(datasets)},
    )

    def disambiguate(class_label, candidates):
        asked.append(class_label)
        return {"primary_series": "small"}

    monkeypatch.setattr(dicom_model, "disambiguate_duplicates", disambiguate)

    primary, _ = _model()._resolve_primary_dir("CINE_4CH", [large, small], {})

    assert asked == [("CINE", "4CH")]
    assert primary == small
