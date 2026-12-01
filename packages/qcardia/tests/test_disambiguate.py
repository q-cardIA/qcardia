import json
from pathlib import Path

import pydicom
import pytest

from qcardia import disambiguate

from qcardia.disambiguate import (
    LOW_INSTANCE_COUNT_RATIO,
    flag_low_instance_count,
    summarize_sequence_dir,
    try_deterministic_primary,
)

SAX = ("CINE", "SAX")
LAX = ("CINE", "4CH")


def _candidates(*counts):
    return [
        {"series": f"series{i:04d}", "n_instances": n}
        for i, n in enumerate(counts, start=1)
    ]


def _flagged(class_label, *counts):
    return sorted(
        name
        for name, reasons in flag_low_instance_count(
            class_label, _candidates(*counts)
        ).items()
        if reasons
    )


def test_a_short_axis_planning_stack_is_flagged():
    assert _flagged(SAX, 250, 25) == ["series0002"]


def test_comparable_short_axis_candidates_are_not_flagged():
    assert _flagged(SAX, 250, 240, 200) == []


def test_the_ratio_is_the_boundary():
    largest = 300
    just_under = int(LOW_INSTANCE_COUNT_RATIO * largest) - 1
    assert _flagged(SAX, largest, just_under) == ["series0002"]
    assert _flagged(SAX, largest, largest) == []


@pytest.mark.parametrize("plane", ["4CH", "2CH", "3CH", "LVOT2"])
def test_a_long_axis_group_is_never_flagged(plane):
    """A larger count on a long axis marks a different acquisition, not a better one.

    A long-axis series is one slice. Flagging there contradicted the reviewed answer
    every time it decided on the development data.
    """
    assert _flagged(("CINE", plane), 125, 25, 25) == []


def test_a_group_of_one_usable_count_is_not_flagged():
    assert _flagged(SAX, 250) == []
    assert _flagged(SAX, 250, 0) == []
    countless = [{"series": "a"}, {"series": "b"}]
    assert flag_low_instance_count(SAX, countless) == {"a": [], "b": []}


def test_an_unusable_count_never_sets_the_largest():
    unusable = [{"series": "x", "n_instances": None}]
    flags = flag_low_instance_count(SAX, _candidates(90, 30) + unusable)

    # 30 is a third of 90, so only a larger peer could have flagged it.
    assert flags["series0002"] == []
    assert flags["x"] == []


def test_a_settled_group_names_its_primary_and_every_candidate():
    result = try_deterministic_primary(SAX, _candidates(250, 25, 20))

    assert result["primary_series"] == "series0001"
    roles = [a["role"] for a in result["assessments"]]
    assert roles == ["primary", "planning", "planning"]
    named = {a["series"] for a in result["assessments"]}
    assert named == {"series0001", "series0002", "series0003"}
    assert all(a["reasoning"] for a in result["assessments"])


@pytest.mark.parametrize(
    ("class_label", "counts"),
    [
        (SAX, (250, 240)),  # comparable, nothing to tell them apart
        (SAX, (250,)),  # one candidate, so no largest to compare against
        (LAX, (125, 25, 25)),  # long axis, whatever the counts
    ],
    ids=["comparable", "alone", "long_axis"],
)
def test_a_group_the_counts_do_not_settle_returns_none(class_label, counts):
    assert try_deterministic_primary(class_label, _candidates(*counts)) is None


def test_several_small_candidates_still_leave_one_primary():
    result = try_deterministic_primary(SAX, _candidates(250, 25, 24))

    assert result["primary_series"] == "series0001"


def test_the_prompt_names_a_flagged_candidate(monkeypatch):
    sent = {}

    class _Response:
        def raise_for_status(self):
            pass

        def json(self):
            return {
                "message": {
                    "content": json.dumps(
                        {"primary_series": "series0001", "assessments": []}
                    )
                }
            }

    def post(url, json=None, timeout=None):
        sent["prompt"] = json["messages"][0]["content"]
        return _Response()

    monkeypatch.setattr(disambiguate.requests, "post", post)
    # 25 against 250 is flagged; 240 is not.
    disambiguate.disambiguate_duplicates(SAX, _candidates(250, 240, 25))

    assert "series0003" in sent["prompt"]
    assert "only 25 instances against 250" in sent["prompt"]
    assert "series0002:" not in sent["prompt"]  # not named as flagged


def test_the_prompt_names_nothing_for_a_long_axis_group(monkeypatch):
    sent = {}

    class _Response:
        def raise_for_status(self):
            pass

        def json(self):
            return {
                "message": {
                    "content": json.dumps(
                        {"primary_series": "series0001", "assessments": []}
                    )
                }
            }

    def post(url, json=None, timeout=None):
        sent["prompt"] = json["messages"][0]["content"]
        return _Response()

    monkeypatch.setattr(disambiguate.requests, "post", post)
    disambiguate.disambiguate_duplicates(LAX, _candidates(125, 25, 25))

    assert "automated check" not in sent["prompt"]


def test_summarize_reads_the_scanner_written_fields():
    ds = pydicom.Dataset()
    ds.SeriesDescription = "Cine SAX"
    ds.SeriesNumber = 7
    ds.AcquisitionTime = "123456.5"
    ds.ImageType = ["ORIGINAL", "PRIMARY", "M"]

    summary = summarize_sequence_dir(Path("series0007"), [ds, ds])

    assert summary["series"] == "series0007"
    assert summary["n_instances"] == 2
    assert summary["acquisition_time_seconds"] == 12 * 3600 + 34 * 60 + 56.5
    assert summary["image_type"] == ["ORIGINAL", "PRIMARY", "M"]


def test_summarize_tolerates_a_header_without_a_time_or_image_type():
    ds = pydicom.Dataset()
    ds.SeriesDescription = "Cine SAX"

    summary = summarize_sequence_dir(Path("series0001"), [ds])

    assert summary["acquisition_time_seconds"] is None
    assert summary["image_type"] is None
