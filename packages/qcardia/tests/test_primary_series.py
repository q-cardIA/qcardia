import logging
from pathlib import Path
from unittest.mock import Mock

import pydicom
import pytest
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian

from qcardia import disambiguate, primary_series
from qcardia.primary_series import (
    choose_with_llm,
    largest_series,
    select_primary_series,
    series_key,
)

MR_IMAGE_STORAGE = "1.2.840.10008.5.1.4.1.1.4"


def _write_instance(
    path, image_type=("ORIGINAL", "PRIMARY", "M"), **attributes: object
):
    path.parent.mkdir(parents=True, exist_ok=True)
    file_meta = FileMetaDataset()
    file_meta.MediaStorageSOPClassUID = MR_IMAGE_STORAGE
    file_meta.MediaStorageSOPInstanceUID = pydicom.uid.generate_uid()
    file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    dataset = FileDataset(str(path), {}, file_meta=file_meta, preamble=b"\0" * 128)
    dataset.SOPClassUID = MR_IMAGE_STORAGE
    dataset.ImageType = list(image_type)
    for keyword, value in attributes.items():
        setattr(dataset, keyword, value)
    dataset.save_as(path, enforce_file_format=True)


def _series_dir(parent, name, nr_files=1, image_type=("ORIGINAL", "PRIMARY", "M")):
    for idx in range(nr_files):
        _write_instance(parent / name / f"{idx}.dcm", image_type)
    return parent / name


@pytest.fixture
def no_perfusion_or_flow(monkeypatch):
    """Stand-ins for the perfusion and flow rules, which read real DICOM headers."""
    monkeypatch.setattr(primary_series, "select_perfusion_series", lambda dirs: {})
    monkeypatch.setattr(primary_series, "select_flow_series", lambda labels: {})


@pytest.mark.parametrize(
    ("label", "expected"),
    [
        (("CINE", "SAX"), "CINE_SAX"),
        (("DBLGE", "4CH"), "LGE_4CH"),
        (("WBLGE", "4CH"), "LGE_4CH"),
        (("CINE", "LVOT2"), None),
        (("MOLLI+", "SAX"), None),
        (("PERF", "SAX"), None),
        ((None, None), None),
    ],
)
def test_series_key(label, expected):
    assert series_key(*label) == expected


def test_a_key_with_one_directory_needs_no_choice(tmp_path, no_perfusion_or_flow):
    cine = _series_dir(tmp_path, "cine")
    other = _series_dir(tmp_path, "t1")

    choice = select_primary_series({cine: ("CINE", "SAX"), other: ("MOLLI+", "SAX")})

    assert choice.key_by_dir == {cine: "CINE_SAX", other: None}
    assert choice.choices["CINE_SAX"].primary == cine
    assert choice.choices["CINE_SAX"].decided_by == "only"
    assert set(choice.choices) == {"CINE_SAX"}


def test_without_a_choose_function_the_largest_series_is_the_primary(
    tmp_path, no_perfusion_or_flow
):
    small = _series_dir(tmp_path, "planning", nr_files=2)
    large = _series_dir(tmp_path, "stack", nr_files=5)

    choice = select_primary_series({small: ("CINE", "SAX"), large: ("CINE", "SAX")})

    key_choice = choice.choices["CINE_SAX"]
    assert key_choice.primary == large
    assert key_choice.candidates == [small, large]
    assert key_choice.decided_by == "largest"


def test_dark_and_white_blood_lge_are_candidates_for_one_key(
    tmp_path, monkeypatch, no_perfusion_or_flow
):
    dark = _series_dir(tmp_path, "db_lge")
    white = _series_dir(tmp_path, "wb_lge")
    monkeypatch.setattr(
        primary_series, "select_lge_series", lambda dirs: [[d] for d in dirs]
    )

    choice = select_primary_series(
        {dark: ("DBLGE", "SAX"), white: ("WBLGE", "SAX")}, lambda key, candidates: dark
    )

    assert choice.choices["LGE_SAX"].candidates == [dark, white]
    assert choice.choices["LGE_SAX"].primary == dark
    assert choice.choices["LGE_SAX"].decided_by == "choose"


def test_the_magnitude_and_psir_of_an_lge_load_together(
    tmp_path, monkeypatch, no_perfusion_or_flow
):
    first_mag, first_psir, repeat_mag = (
        _series_dir(tmp_path, name) for name in ["mag", "psir", "repeat_mag"]
    )
    monkeypatch.setattr(
        primary_series,
        "select_lge_series",
        lambda dirs: [[first_mag, first_psir], [repeat_mag]],
    )
    offered = {}

    def choose(key, candidates):
        offered[key] = candidates
        return first_mag

    choice = select_primary_series(
        {d: ("DBLGE", "SAX") for d in [first_mag, first_psir, repeat_mag]}, choose
    )

    assert offered == {"LGE_SAX": [first_mag, repeat_mag]}
    assert choice.choices["LGE_SAX"].dirs == [first_mag, first_psir]
    assert choice.acquisition_dirs[repeat_mag] == [repeat_mag]


@pytest.mark.parametrize(
    "choose",
    [lambda key, candidates: None, Mock(side_effect=ConnectionError)],
    ids=["no choice", "error"],
)
def test_the_largest_series_is_the_fallback_of_the_choose_function(
    tmp_path, no_perfusion_or_flow, choose
):
    small = _series_dir(tmp_path, "planning", nr_files=2)
    large = _series_dir(tmp_path, "stack", nr_files=5)

    choice = select_primary_series(
        {small: ("CINE", "SAX"), large: ("CINE", "SAX")}, choose
    )

    assert choice.choices["CINE_SAX"].primary == large
    assert choice.choices["CINE_SAX"].decided_by == "largest"


def test_a_choice_that_is_no_candidate_is_an_error(tmp_path, no_perfusion_or_flow):
    first = _series_dir(tmp_path, "a")
    second = _series_dir(tmp_path, "b")

    with pytest.raises(ValueError, match="no candidate"):
        select_primary_series(
            {first: ("CINE", "2CH"), second: ("CINE", "2CH")},
            lambda key, candidates: tmp_path / "elsewhere",
        )


def test_perfusion_directories_get_the_key_of_their_run(tmp_path, monkeypatch):
    stress_slices = [_series_dir(tmp_path, f"stress_{i}") for i in range(2)]
    rest = _series_dir(tmp_path, "rest")
    test_run = _series_dir(tmp_path, "test_run")
    monkeypatch.setattr(
        primary_series,
        "select_perfusion_series",
        lambda dirs: {"stress": stress_slices, "rest": [rest]},
    )
    monkeypatch.setattr(primary_series, "select_flow_series", lambda labels: {})
    labels = {d: ("PERF", "SAX") for d in [*stress_slices, rest]}
    labels[test_run] = ("TestPERF", "SAX")

    choice = select_primary_series(labels)

    assert choice.key_by_dir[test_run] is None
    assert choice.choices["PERF_STRESS_SAX"].dirs == stress_slices
    assert choice.choices["PERF_STRESS_SAX"].decided_by == "perfusion"
    assert choice.choices["PERF_REST_SAX"].primary == rest


def test_a_failed_perfusion_rule_gives_no_perfusion_keys(tmp_path, monkeypatch):
    run = _series_dir(tmp_path, "run")
    monkeypatch.setattr(
        primary_series, "select_perfusion_series", Mock(side_effect=ValueError)
    )
    monkeypatch.setattr(primary_series, "select_flow_series", lambda labels: {})

    choice = select_primary_series({run: ("PERF", "SAX")})

    assert choice.key_by_dir == {run: None}
    assert choice.choices == {}


def _perfusion_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, start_minutes: dict[str, float]
) -> dict[Path, tuple[str, str]]:
    """Labels of perfusion runs of one minute that start at the given minutes."""
    start_by_dir = {}
    for name, start in start_minutes.items():
        (tmp_path / name).mkdir()
        start_by_dir[tmp_path / name] = 60.0 * start
    monkeypatch.setattr(
        disambiguate,
        "_summarize_perfusion_dir",
        lambda d: {
            "dir": d,
            "n_dynamics": 60,
            "start_time": start_by_dir[d],
            "end_time": start_by_dir[d] + 60.0,
        },
    )
    return dict.fromkeys(start_by_dir, ("PERF", "SAX"))


STRESS = primary_series.PERF_STRESS_KEY
REST = primary_series.PERF_REST_KEY


@pytest.mark.parametrize(
    ("start_minutes", "expected"),
    [
        ({"perf_a": 10}, {"perf_a": STRESS}),
        ({"perf_a": 10, "perf_b": 20}, {"perf_a": STRESS, "perf_b": REST}),
        ({"perf_a": 4, "perf_b": 9, "perf_c": 19}, {"perf_b": STRESS, "perf_c": REST}),
        ({"perf_a": 4, "perf_b": 14, "perf_c": 19}, {"perf_a": STRESS, "perf_c": REST}),
    ],
    ids=["one run", "two runs", "stress repeated", "rest repeated"],
)
def test_the_perfusion_runs_get_the_stress_and_rest_keys(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    start_minutes: dict[str, float],
    expected: dict[str, str],
) -> None:
    """One run is stress, and of three runs the earlier of the closest two is left out."""
    labels = _perfusion_runs(tmp_path, monkeypatch, start_minutes)

    keys = primary_series.find_perfusion_keys(labels)

    assert {d.name: key for d, key in keys.items()} == expected


def test_a_perfusion_exam_with_more_than_three_runs_logs_a_warning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The warning goes to the log, where a caller such as a run script keeps it."""
    labels = _perfusion_runs(
        tmp_path, monkeypatch, {"perf_a": 0, "perf_b": 10, "perf_c": 20, "perf_d": 30}
    )

    with caplog.at_level(logging.WARNING):
        keys = primary_series.find_perfusion_keys(labels)

    assert keys == {}
    assert (
        "found 4: [['perf_a'], ['perf_b'], ['perf_c'], ['perf_d']]; perfusion skipped"
        in caplog.text
    )


def test_copied_images_do_not_join_a_test_directory_to_the_stress_run(
    tmp_path: Path,
) -> None:
    """With copies of a later test, a test directory spans the stress run.

    test_a holds its own images and all the images of test_b, which count in
    test_b because it holds no other series. Both tests are left out as test
    runs.
    """
    test_a = _write_images(tmp_path / "test_a", "test_a", 3)
    _write_images(test_a, "test_b", 4, start_minute=30, position=10.0)
    stress = _write_images(tmp_path / "stress", "stress", 10, start_minute=10)
    test_b = _write_images(
        tmp_path / "test_b", "test_b", 4, start_minute=30, position=10.0
    )
    rest = _write_images(tmp_path / "rest", "rest", 10, start_minute=40)
    labels = dict.fromkeys([test_a, stress, test_b, rest], ("PERF", "SAX"))

    keys = primary_series.find_perfusion_keys(labels)

    assert keys == {stress: STRESS, rest: REST}


def test_a_flow_acquisition_keeps_its_series_whatever_their_label(
    tmp_path, monkeypatch
):
    phase = _series_dir(tmp_path, "phase")
    magnitude = _series_dir(tmp_path, "magnitude")
    monkeypatch.setattr(primary_series, "select_perfusion_series", lambda dirs: {})
    monkeypatch.setattr(
        primary_series,
        "select_flow_series",
        lambda labels: {"aorta": [phase, magnitude]},
    )

    choice = select_primary_series({phase: ("PC", "AORTA"), magnitude: ("CINE", "SAX")})

    assert choice.key_by_dir == {phase: "PC_AORTA", magnitude: "PC_AORTA"}
    assert choice.choices["PC_AORTA"].dirs == [phase, magnitude]
    assert choice.choices["PC_AORTA"].decided_by == "flow"
    assert "CINE_SAX" not in choice.choices


def test_given_perfusion_and_flow_keys_are_used_without_their_rules(
    tmp_path, monkeypatch
):
    run = _series_dir(tmp_path, "run")
    flow = _series_dir(tmp_path, "flow")
    monkeypatch.setattr(
        primary_series, "select_perfusion_series", Mock(side_effect=AssertionError)
    )
    monkeypatch.setattr(
        primary_series, "select_flow_series", Mock(side_effect=AssertionError)
    )

    choice = select_primary_series(
        {run: ("PERF", "SAX"), flow: ("PC", "MPA")},
        perfusion_keys={run: "PERF_REST_SAX"},
        flow_keys={flow: "PC_MPA"},
    )

    assert choice.key_by_dir == {run: "PERF_REST_SAX", flow: "PC_MPA"}


def test_the_fallback_skips_a_directory_with_no_classifiable_instance(tmp_path):
    seg_only = _series_dir(
        tmp_path, "seg", nr_files=4, image_type=("DERIVED", "PRIMARY", "SEG")
    )
    real = _series_dir(tmp_path, "real", nr_files=1)

    assert largest_series([seg_only, real]) == real


def test_the_fallback_takes_the_largest_when_no_directory_has_a_classifiable_instance(
    tmp_path,
):
    small = _series_dir(
        tmp_path, "r1", nr_files=1, image_type=("DERIVED", "PRIMARY", "R1")
    )
    large = _series_dir(
        tmp_path, "seg", nr_files=3, image_type=("DERIVED", "PRIMARY", "SEG")
    )

    assert largest_series([small, large]) == large


def _write_images(
    sequence_dir: Path,
    series: str,
    n_images: int,
    start_minute: float = 0.0,
    position: float = 0.0,
) -> Path:
    """Write the images of a series, one second apart, all at one slice position.

    The same series and number give the same image. As perfusion dynamics, the
    images are one slice: they share a position and a trigger time.
    """
    for number in range(n_images):
        hours, seconds = divmod(10 * 3600 + 60 * start_minute + number, 3600)
        _write_instance(
            sequence_dir / f"{series}_{number}.dcm",
            SOPInstanceUID=pydicom.uid.generate_uid(entropy_srcs=[series, str(number)]),
            SeriesInstanceUID=pydicom.uid.generate_uid(entropy_srcs=[series]),
            ImageOrientationPatient=[1, 0, 0, 0, 1, 0],
            ImagePositionPatient=[0, 0, position],
            TriggerTime=0,
            AcquisitionTime=(
                f"{int(hours):02d}{int(seconds // 60):02d}{seconds % 60:05.2f}"
            ),
        )
    return sequence_dir


def test_the_largest_series_does_not_count_copied_files(tmp_path: Path) -> None:
    """The copies in mixed count in clean, which holds no other series."""
    mixed = _write_images(tmp_path / "mixed", "lge", 2)
    _write_images(mixed, "cine", 3)
    clean = _write_images(tmp_path / "clean", "cine", 3)

    assert largest_series([mixed, clean]) == clean


def test_the_largest_series_does_not_count_hidden_files(tmp_path: Path) -> None:
    """Some exports put a macOS "._" file next to each image and each copy."""
    mixed = _write_images(tmp_path / "mixed", "lge", 2)
    _write_images(mixed, "cine", 3)
    clean = _write_images(tmp_path / "clean", "cine", 3)
    for f in [*mixed.iterdir(), *clean.iterdir()]:
        (f.parent / f"._{f.name}").write_bytes(b"")

    assert largest_series([mixed, clean]) == clean


def test_the_llm_is_not_offered_a_directory_with_no_classifiable_instance(
    tmp_path, monkeypatch
):
    empty, first, second = (
        _series_dir(tmp_path, n) for n in ["empty", "real_a", "real_b"]
    )
    monkeypatch.setattr(
        primary_series,
        "load_series_datasets",
        lambda d: [] if d == empty else ["instance"],
    )
    monkeypatch.setattr(
        primary_series, "summarize_sequence_dir", lambda d, datasets: {"series": d.name}
    )
    offered = {}

    def disambiguate(class_label, candidates):
        offered["class_label"] = class_label
        offered["candidates"] = [c["series"] for c in candidates]
        return {"primary_series": "real_b"}

    monkeypatch.setattr(primary_series, "disambiguate_duplicates", disambiguate)

    assert choose_with_llm("CINE_2CH", [empty, first, second]) == second
    assert offered == {
        "class_label": ("CINE", "2CH"),
        "candidates": ["real_a", "real_b"],
    }


def test_the_llm_is_not_asked_when_no_directory_has_a_classifiable_instance(
    tmp_path, monkeypatch
):
    dirs = [_series_dir(tmp_path, n) for n in ["empty_a", "empty_b"]]
    monkeypatch.setattr(primary_series, "load_series_datasets", lambda d: [])
    llm = Mock()
    monkeypatch.setattr(primary_series, "disambiguate_duplicates", llm)

    assert choose_with_llm("CINE_2CH", dirs) is None
    llm.assert_not_called()


def test_an_llm_choice_that_is_no_candidate_is_an_error(tmp_path, monkeypatch):
    dirs = [_series_dir(tmp_path, n) for n in ["real_a", "real_b"]]
    monkeypatch.setattr(primary_series, "load_series_datasets", lambda d: ["instance"])
    monkeypatch.setattr(
        primary_series, "summarize_sequence_dir", lambda d, datasets: {"series": d.name}
    )
    monkeypatch.setattr(
        primary_series,
        "disambiguate_duplicates",
        lambda class_label, candidates: {"primary_series": "invented"},
    )

    with pytest.raises(RuntimeError, match="no candidate"):
        choose_with_llm("CINE_2CH", dirs)
