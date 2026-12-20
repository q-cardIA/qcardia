import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from qcardia_viewer.model import dicom_model  # noqa: E402
from qcardia_viewer.model.dicom_model import SequenceDescriptor  # noqa: E402
from qcardia_viewer.model.subject_labels import SubjectLabels  # noqa: E402

from qcardia import primary_series  # noqa: E402


def _model():
    """A DICOMModel without its __init__, which builds state this test does not need."""
    model = object.__new__(dicom_model.DICOMModel)
    model.use_cardisort_cache = True
    return model


def _dirs(tmp_path, names, nr_files=1):
    made = []
    for name in names:
        d = tmp_path / name
        d.mkdir()
        for idx in range(nr_files):
            (d / f"image_{idx}.dcm").write_bytes(b"")
        made.append(d)
    return made


def _descriptors(dirs, sequence_name, plane_name, key=None):
    return [SequenceDescriptor(d, sequence_name, plane_name, key) for d in dirs]


@pytest.fixture
def cache(monkeypatch):
    """The subject's label cache, as load_labels reads it."""
    primary_by_key = {}
    monkeypatch.setattr(
        dicom_model,
        "load_labels",
        lambda folder: SubjectLabels(series=[], primary_by_key=primary_by_key),
    )
    return primary_by_key


@pytest.fixture
def llm(monkeypatch):
    choose = Mock(side_effect=lambda key, candidates: candidates[-1])
    monkeypatch.setattr(dicom_model, "choose_with_llm", choose)
    monkeypatch.setattr(primary_series, "select_lge_series", lambda dirs: [[d] for d in dirs])
    return choose


def test_a_cached_choice_is_used_while_the_candidates_are_the_same(tmp_path, cache, llm):
    first, second = _dirs(tmp_path, ["a", "b"])
    cache["CINE_2CH"] = {"candidates": ["a", "b"], "primary": "a"}

    classified, resolved = _model()._group_and_resolve(
        _descriptors([first, second], "CINE", "2CH"), tmp_path
    )

    assert classified == {"CINE_2CH": first}
    assert resolved["CINE_2CH"] == {"candidates": ["a", "b"], "primary": "a"}
    llm.assert_not_called()


def test_the_llm_chooses_when_the_candidates_changed(tmp_path, cache, llm):
    first, second, third = _dirs(tmp_path, ["a", "b", "c"])
    cache["CINE_2CH"] = {"candidates": ["a", "b"], "primary": "a"}

    classified, resolved = _model()._group_and_resolve(
        _descriptors([first, second, third], "CINE", "2CH"), tmp_path
    )

    assert classified == {"CINE_2CH": third}
    assert resolved["CINE_2CH"] == {"candidates": ["a", "b", "c"], "primary": "c"}


def test_a_fallback_choice_is_not_cached(tmp_path, cache, monkeypatch):
    small = _dirs(tmp_path, ["small"])[0]
    large = _dirs(tmp_path, ["large"], nr_files=3)[0]
    # As when Ollama is not running.
    monkeypatch.setattr(dicom_model, "choose_with_llm", Mock(side_effect=ConnectionError))
    monkeypatch.setattr(primary_series, "_has_classifiable_instance", lambda d: True)
    descriptors = _descriptors([small, large], "CINE", "SAX")

    classified, resolved = _model()._group_and_resolve(descriptors, tmp_path)

    assert classified == {"CINE_SAX": large}
    assert "CINE_SAX" not in resolved
    assert [d.is_primary for d in descriptors] == [False, True]


def test_cached_perfusion_keys_are_used_while_the_runs_are_the_same(
    tmp_path, cache, llm, monkeypatch
):
    stress, rest = _dirs(tmp_path, ["stress", "rest"])
    cache["PERF"] = {"candidates": ["rest", "stress"]}
    monkeypatch.setattr(dicom_model, "find_perfusion_keys", Mock(side_effect=AssertionError))
    descriptors = [
        SequenceDescriptor(stress, "PERF", "SAX", "PERF_STRESS_SAX"),
        SequenceDescriptor(rest, "PERF", "SAX", "PERF_REST_SAX"),
    ]

    classified, resolved = _model()._group_and_resolve(descriptors, tmp_path)

    assert classified == {"PERF_STRESS_SAX": stress, "PERF_REST_SAX": rest}
    assert resolved["PERF"] == {"candidates": ["rest", "stress"]}


def test_a_failed_perfusion_grouping_is_not_cached(tmp_path, cache, llm, monkeypatch):
    run = _dirs(tmp_path, ["run"])[0]
    monkeypatch.setattr(dicom_model, "find_perfusion_keys", Mock(side_effect=ValueError))

    classified, resolved = _model()._group_and_resolve(
        _descriptors([run], "PERF", "SAX"), tmp_path
    )

    assert classified == {}
    assert "PERF" not in resolved


def test_only_the_first_series_of_a_flow_acquisition_is_its_card(
    tmp_path, cache, llm, monkeypatch
):
    phase, magnitude = _dirs(tmp_path, ["phase", "magnitude"])
    monkeypatch.setattr(
        dicom_model,
        "find_flow_keys",
        lambda labels: {phase: "PC_AORTA", magnitude: "PC_AORTA"},
    )
    model = _model()
    descriptors = _descriptors([phase], "PC", "AORTA") + _descriptors([magnitude], "CINE", "SAX")

    classified, resolved = model._group_and_resolve(descriptors, tmp_path)

    assert classified == {"PC_AORTA": phase}
    assert model._flow_dirs == {"PC_AORTA": [phase, magnitude]}
    assert [d.key for d in descriptors] == ["PC_AORTA", "PC_AORTA"]
    assert [d.is_primary for d in descriptors] == [True, False]
    assert resolved["PC"] == {"candidates": ["magnitude", "phase"]}
