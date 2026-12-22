"""Choice of the primary series of each series key of a subject.

Cardisort labels each sequence directory of a subject with a (sequence, plane)
pair, and a label gives a series key (see series_key), e.g. "CINE_SAX". More
than one directory can get the same key, e.g. a planning cine and the real
short-axis stack, and one of them must be chosen as the series to analyse.

select_primary_series makes that choice with the same steps for every caller:

1. Perfusion directories get the key of their stress or rest run
   (select_perfusion_series), and all directories of a run load together.
2. The series of each flow acquisition get the key of its vessel
   (select_flow_series), and load together.
3. The magnitude and PSIR series of one LGE acquisition are one candidate
   (select_lge_series).
4. A key with more than one candidate goes to the choose function of the caller
   (e.g. choose_with_llm). Without one, or when it gives no choice, the largest
   candidate is the primary series (see largest_series).

Each choice records how it was made, so a caller can tell a decision from the
fallback, e.g. to leave the fallback out of a cache.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import pydicom

from qcardia.cardisort import (
    _is_skipped_image,
    find_copied_files,
    load_series_datasets,
)
from qcardia.disambiguate import (
    PERFUSION_SEQUENCE_NAMES,
    disambiguate_duplicates,
    select_flow_series,
    select_lge_series,
    select_perfusion_series,
    summarize_sequence_dir,
)

# The key prefix of each Cardisort sequence that has a series key. Dark-blood and
# white-blood LGE share a prefix, so they are candidates for the same key.
SEQUENCE_KEY_PREFIXES = {"CINE": "CINE", "DBLGE": "LGE", "WBLGE": "LGE"}
SUPPORTED_PLANES = {"SAX", "2CH", "3CH", "4CH"}
PERF_STRESS_KEY = "PERF_STRESS_SAX"
PERF_REST_KEY = "PERF_REST_SAX"
PERFUSION_RUN_KEYS = {"stress": PERF_STRESS_KEY, "rest": PERF_REST_KEY}
FLOW_KEYS = {"aorta": "PC_AORTA", "pulmonary": "PC_MPA"}

Label = tuple[str | None, str | None]
ChooseFunction = Callable[[str, list[Path]], Path | None]


def series_key(sequence_name: str | None, plane_name: str | None) -> str | None:
    """Return the series key of a Cardisort label, or None if it has none.

    Perfusion and flow directories get their keys from their runs and
    acquisitions instead (see select_primary_series).
    """
    prefix = SEQUENCE_KEY_PREFIXES.get(sequence_name)
    if prefix is None or plane_name not in SUPPORTED_PLANES:
        return None
    return f"{prefix}_{plane_name}"


@dataclass
class KeyChoice:
    """The primary series of one series key.

    Attributes:
        primary: The directory the series is loaded from (for a run or an
            acquisition, its first directory).
        dirs: All directories that load as the series, e.g. the slices of a
            perfusion run or the magnitude and PSIR series of an LGE.
        candidates: The first directory of each candidate that was compared.
        decided_by: How the choice was made: "only" (one candidate),
            "perfusion" or "flow" (by their own rules), "choose" (the choose
            function of the caller) or "largest" (the fallback).
    """

    primary: Path
    dirs: list[Path]
    candidates: list[Path]
    decided_by: str


@dataclass
class SeriesChoice:
    """The series keys and the primary series of one subject.

    Attributes:
        key_by_dir: The series key of each directory, or None.
        choices: The primary series of each key.
        acquisition_dirs: The directories of the acquisition of each LGE
            directory, also for the acquisitions that were not chosen.
    """

    key_by_dir: dict[Path, str | None]
    choices: dict[str, KeyChoice]
    acquisition_dirs: dict[Path, list[Path]]


def largest_series(dirs: list[Path]) -> Path:
    """Return the directory with the most files (the first one of a tie).

    Only directories that hold an instance the classifier may see (see
    _is_skipped_image in cardisort) are compared, unless no directory holds one.
    Hidden files (e.g. the "._" files of macOS) and copied files (see
    find_copied_files in cardisort) are not counted.
    """
    with_instances = [d for d in dirs if _has_classifiable_instance(d)] or dirs
    return max(with_instances, key=_count_files)


def _count_files(sequence_dir: Path) -> int:
    copied_files = find_copied_files(sequence_dir)
    return sum(
        1
        for f in sequence_dir.rglob("*")
        if f.is_file() and not f.name.startswith(".") and f not in copied_files
    )


def _has_classifiable_instance(sequence_dir: Path) -> bool:
    copied_files = find_copied_files(sequence_dir)
    for f in sequence_dir.rglob("*"):
        if not f.is_file() or f.name.startswith(".") or f in copied_files:
            continue
        try:
            ds = pydicom.dcmread(f, stop_before_pixels=True)
        except Exception:  # noqa: BLE001  # not a DICOM file
            continue
        if not _is_skipped_image(ds):
            return True
    return False


def find_perfusion_keys(labels: dict[Path, Label]) -> dict[Path, str]:
    """Return the stress or rest key of each directory of the perfusion runs.

    Test runs and perfusion directories outside the runs get no key. Reads the
    header of every file of each perfusion directory (see select_perfusion_series).
    """
    perfusion_dirs = [
        d for d, (sequence, _) in labels.items() if sequence in PERFUSION_SEQUENCE_NAMES
    ]
    if not perfusion_dirs:
        return {}
    runs = select_perfusion_series(perfusion_dirs)
    return {d: PERFUSION_RUN_KEYS[role] for role, dirs in runs.items() for d in dirs}


def find_flow_keys(labels: dict[Path, Label]) -> dict[Path, str]:
    """Return the vessel key of each series of a flow acquisition.

    Reads a header of every directory of the subject (see select_flow_series).
    """
    acquisitions = select_flow_series(labels)
    return {d: FLOW_KEYS[vessel] for vessel, dirs in acquisitions.items() for d in dirs}


def _find_or_empty(
    find: Callable[[dict[Path, Label]], dict[Path, str]],
    labels: dict[Path, Label],
    what: str,
) -> dict[Path, str]:
    try:
        return find(labels)
    except Exception as e:  # noqa: BLE001  # one subject must not stop the others
        logging.warning(f"Could not find the {what}: {e}")
        return {}


def _choose(
    key: str, candidates: list[Path], choose: ChooseFunction | None
) -> tuple[Path, str]:
    if len(candidates) == 1:
        return candidates[0], "only"
    if choose is not None:
        try:
            primary = choose(key, candidates)
        except Exception as e:  # noqa: BLE001  # e.g. an LLM that cannot be reached
            logging.warning(
                f"Could not choose the primary series of {key} "
                f"({[d.name for d in candidates]}): {e}; using the largest series"
            )
            primary = None
        if primary is not None:
            if primary not in candidates:
                msg = f"The choice for {key} is no candidate: {primary}"
                raise ValueError(msg)
            return primary, "choose"
    return largest_series(candidates), "largest"


def select_primary_series(
    labels: dict[Path, Label],
    choose: ChooseFunction | None = None,
    *,
    perfusion_keys: dict[Path, str] | None = None,
    flow_keys: dict[Path, str] | None = None,
) -> SeriesChoice:
    """Choose the primary series of each series key of a subject.

    See the module docstring for the steps.

    Args:
        labels: The Cardisort (sequence_name, plane_name) of each sequence
            directory of the subject, in directory order.
        choose: A function that gets a series key and its candidates (the first
            directory of each) and returns the primary one, or None to leave the
            choice to the fallback. An error also leaves it to the fallback.
            Defaults to None, which always uses the fallback.
        perfusion_keys: The keys of the perfusion directories, e.g. from a cache
            of an earlier find_perfusion_keys. Defaults to None, which finds them.
        flow_keys: The keys of the flow series, e.g. from a cache of an earlier
            find_flow_keys. Defaults to None, which finds them.

    Returns:
        The key of each directory and the primary series of each key.
    """
    if perfusion_keys is None:
        perfusion_keys = _find_or_empty(find_perfusion_keys, labels, "perfusion runs")
    if flow_keys is None:
        flow_keys = _find_or_empty(find_flow_keys, labels, "flow acquisitions")

    key_by_dir = {d: series_key(*label) for d, label in labels.items()}
    for d, (sequence, _) in labels.items():
        if sequence in PERFUSION_SEQUENCE_NAMES:
            key_by_dir[d] = perfusion_keys.get(d)
    # A flow series keeps its acquisition whatever its label.
    key_by_dir.update(flow_keys)

    dirs_by_key: dict[str, list[Path]] = {}
    for d, key in key_by_dir.items():
        if key is not None:
            dirs_by_key.setdefault(key, []).append(d)

    choices: dict[str, KeyChoice] = {}
    acquisition_dirs: dict[Path, list[Path]] = {}
    for key, dirs in dirs_by_key.items():
        if key in PERFUSION_RUN_KEYS.values():
            choices[key] = KeyChoice(dirs[0], dirs, [dirs[0]], "perfusion")
            continue
        if key in FLOW_KEYS.values():
            choices[key] = KeyChoice(dirs[0], dirs, [dirs[0]], "flow")
            continue
        candidates = dirs
        if key.startswith("LGE_"):
            acquisitions = select_lge_series(dirs)
            acquisition_dirs.update({d: a for a in acquisitions for d in a})
            candidates = [a[0] for a in acquisitions]
        primary, decided_by = _choose(key, candidates, choose)
        choices[key] = KeyChoice(
            primary, acquisition_dirs.get(primary, [primary]), candidates, decided_by
        )

    return SeriesChoice(key_by_dir, choices, acquisition_dirs)


def choose_with_llm(key: str, candidates: list[Path]) -> Path | None:
    """Choose the primary series of a key with the local LLM (disambiguate_duplicates).

    A directory can hold no instance the classifier may see (see
    SKIPPED_IMAGE_TYPE_VALUES in cardisort), e.g. when an old label cache still
    gives it a key. It cannot be summarized, so it is no candidate, and the
    others are still offered. Each directory is summarized and deleted before
    the next loads, so one holds its pixels at a time.

    Returns:
        The chosen directory, or None if no candidate holds a readable instance.

    Raises:
        RuntimeError: If the LLM cannot be reached or gives no valid choice.
    """
    summaries = []
    for d in candidates:
        datasets = load_series_datasets(d)
        if datasets:
            summaries.append(summarize_sequence_dir(d, datasets))
        del datasets
    if not summaries:
        return None
    prefix, _, plane_name = key.partition("_")
    result = disambiguate_duplicates((prefix, plane_name), summaries)
    chosen = next((d for d in candidates if d.name == result["primary_series"]), None)
    if chosen is None:
        msg = f"The LLM chose no candidate of {key}: {result['primary_series']}"
        raise RuntimeError(msg)
    return chosen
