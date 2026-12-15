"""Reformat of NPZ Cardisort subjects, which have one NPZ file per slice.

Terms: a ScanID is one scanner series of a Siemens NPZ export, with its own
SeriesDescription. A series is an output series: one or more ScanIDs of one
acquisition (e.g. the MAG and PSIR parts of an LGE), saved as one NIfTI file.

The ScanIDs of a subject are first cleaned (derived ScanIDs and duplicate exports are
removed), then grouped into series (see _group_scan_ids_into_series).

Typical usage example::

  if _is_npz_subject(subject_folder):
      csv_rows = _process_npz_subject(
          subject_folder, subject_folder.name, subject_out_path, label_maps
      )  # one dataset .csv row per saved series
"""

from __future__ import annotations

import hashlib
import re
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from natsort import natsort_keygen, natsorted

from qcardia_data.setup.reformat.cardisort.shared import (
    SeriesLabelMaps,
    _build_csv_row,
    _normalise_description_full,
    _remove_part_tokens,
    _save_series_nifti,
    _split_at_scan_nr_gaps,
)

if TYPE_CHECKING:
    from pathlib import Path

# Layout of an NPZ subject folder: the "images" folder has one NPZ file per slice, with
# the 2D slice under the key "img". The .csv file gives the ScanID, SeriesDescription
# and FileName (the NPZ filename, with or without ".npz") of each NPZ file.
_IMAGES_FOLDER_NAME = "images"
_SERIES_CSV_NAME = "series_descriptions.csv"
_SERIES_CSV_COLUMNS = ("ScanID", "SeriesDescription", "FileName")
_NPZ_IMAGE_KEY = "img"

# Descriptions of derived ScanIDs to skip in NPZ subjects: segmentations, perfusion
# maps, bullseye plots and processed R1 images (e.g. "stressperfusion_1.4mm_AIF_R1").
# Only letters count as word characters, so "LV_Seg", "PERFMAP", "Perf_Map" and
# "map_perf" match, but "segmented" and "map_perfusion" do not. Other maps (e.g.
# "T1 Map") are kept. "R1" must also not have a digit after it, so "R10" does not
# match. "bullseye" matches anywhere in the description.
_DERIVED_DESCRIPTION_PATTERN = re.compile(
    r"(?<![a-z])"  # no letter directly before the group
    r"("  # start of the group, 1 of these alternatives must match:
    r"seg"  # "seg", e.g. "LV_Seg"
    r"|segmentation"  # "segmentation"; not detected by "seg" with no letter after
    r"|perf[\s_-]?maps?"  # "perf", 0 or 1 space/underscore/hyphen, "map" or "maps"
    r"|maps?[\s_-]?perf"  # the same in the other order, e.g. "map_perf"
    r"|r1(?!\d)"  # "r1" without a digit after it, so "R10" does not match
    r")"  # end of the group
    r"(?![a-z])"  # no letter directly after the group
    r"|bullseye",  # or "bullseye" anywhere, also between letters
    re.IGNORECASE,  # ignore case
)


class DuplicateScanIDError(RuntimeError):
    """Error for loaded pixels that do not agree with the duplicate ScanID rule.

    _reformat_cardisort stops the run on this error (other errors skip only the
    subject), so the duplicate ScanID rule (see _find_duplicate_scan_ids) can be updated
    for the new data.
    """


def _is_npz_subject(subject_folder: Path) -> bool:
    """Return True if the subject uses NPZ files.

    A subject uses NPZ files if it has a series_descriptions.csv file, or if its
    "images" folder has at least 1 NPZ file. A subject with only 1 of the 2 is also an
    NPZ subject: without the .csv file it is invalid, and without the "images" folder
    all its files are missing (see _list_npz_files).
    """
    has_series_csv = (subject_folder / _SERIES_CSV_NAME).exists()
    has_npz_files = any((subject_folder / _IMAGES_FOLDER_NAME).glob("*.npz"))
    return has_series_csv or has_npz_files


def _scan_id_nr(scan_id: str) -> str:
    """Return the number of a ScanID, e.g. "16" for "16-MR2-MR1"."""
    return scan_id.split("-", 1)[0]


def _instance_num_from_filename(filename_stem: str, scan_id: str) -> int:
    """Extract the instance number from an NPZ filename (0 if the name is unexpected).

    The filename format is ``{SeriesUID}-{numeric_scan_id}-{instance_num}-{hash}``.
    The SeriesUID contains only digits and dots (no dashes). Only the number of the
    ScanID is in the name. The instance number is the DICOM InstanceNumber: the
    number of the image in its series, used to sort the slices of a ScanID. Slices
    with an unexpected filename format are assigned the number 0.

    Args:
        filename_stem: The NPZ filename without the ".npz" extension (the stem of the
            file path).
        scan_id: The ScanID of the file, e.g. "16" or "16-MR2". Only the number before
            the first "-" is used.

    Returns:
        The instance number, or 0 if the filename has an unexpected format.

    Examples:
        - "1.2.34.5.6789.8.7-16-5-a1b2c3" with ScanID "16-MR2" gives 5.
        - "1.2.34.5.6789.8.7-16-MR2-5-a1b2c3" with ScanID "16-MR2" gives 0
          (unexpected, because the name contains the full ScanID).
        - "1.2.34.5.6789.8.7-17-5-a1b2c3" with ScanID "16" gives 0 (unexpected,
          because the name contains another ScanID number).
    """
    parts = filename_stem.split("-")
    numeric_scan_id = _scan_id_nr(str(scan_id))
    if len(parts) > 2 and parts[1] == numeric_scan_id and parts[2].isdecimal():  # noqa: PLR2004
        return int(parts[2])
    return 0


def _list_npz_files(
    subject_folder: Path,
) -> tuple[dict[str, str], dict[str, list[Path]], list[str]]:
    """List the NPZ files of a subject from its series_descriptions.csv file.

    Column names and values are stripped, and a FileName that ends with ".npz" is used
    without that extension. A file that is in more than one row is used once, with a
    warning.

    Args:
        subject_folder: The folder of the subject.

    Returns:
        A tuple (scan_id_to_description, scan_id_to_npz_paths, missing_stems).

        - scan_id_to_description: The SeriesDescription of each ScanID, from its first
          row. This includes the ScanIDs without existing files.
        - scan_id_to_npz_paths: The paths of the existing NPZ files of each ScanID,
          sorted by instance number (see _instance_num_from_filename).
        - missing_stems: The FileName stems of the files that do not exist.

    Raises:
        FileNotFoundError: If the subject has no series_descriptions.csv file.
        ValueError: If the .csv file does not have the columns ScanID,
            SeriesDescription and FileName.
    """
    series_csv_path = subject_folder / _SERIES_CSV_NAME
    if not series_csv_path.exists():
        msg = f"invalid NPZ subject, '{series_csv_path}' not found"
        raise FileNotFoundError(msg)
    series_df = pd.read_csv(series_csv_path, dtype=str).fillna("")
    series_df.columns = [str(column).strip() for column in series_df.columns]
    missing_columns = [
        column for column in _SERIES_CSV_COLUMNS if column not in series_df.columns
    ]
    if missing_columns:
        msg = f"'{series_csv_path}' has no column(s) {missing_columns}"
        raise ValueError(msg)

    # Without an "images" folder, all files of the .csv file are missing.
    images_dir = subject_folder / _IMAGES_FOLDER_NAME
    existing_paths = set(images_dir.iterdir()) if images_dir.is_dir() else set()

    scan_id_to_description: dict[str, str] = {}
    scan_id_to_npz_paths: dict[str, list[Path]] = {}
    missing_stems: list[str] = []
    listed_paths: set[Path] = set()
    nr_repeated_rows = 0
    for scan_id_value, description_value, stem_value in zip(
        series_df["ScanID"],
        series_df["SeriesDescription"],
        series_df["FileName"],
        strict=True,
    ):
        scan_id = str(scan_id_value).strip()
        scan_id_to_description.setdefault(scan_id, str(description_value).strip())
        stem = str(stem_value).strip().removesuffix(".npz")
        npz_path = images_dir / f"{stem}.npz"
        if npz_path not in existing_paths:
            missing_stems.append(stem)
            continue
        if npz_path in listed_paths:
            nr_repeated_rows += 1
            continue
        listed_paths.add(npz_path)
        scan_id_to_npz_paths.setdefault(scan_id, []).append(npz_path)

    if nr_repeated_rows:
        print(
            f"  Warning: {nr_repeated_rows} repeated FileName row(s) in '{series_csv_path}', each file is used once"
        )

    # Sort the files of each ScanID by instance number. The sort is stable, so files
    # with the same number keep the order of the .csv file.
    for scan_id, npz_paths in scan_id_to_npz_paths.items():
        npz_paths.sort(key=lambda path: _instance_num_from_filename(path.stem, scan_id))
    return scan_id_to_description, scan_id_to_npz_paths, missing_stems


def _find_duplicate_scan_ids(
    scan_id_to_description: dict[str, str],
    scan_id_to_instance_nums: dict[str, list[int]],
) -> dict[str, str]:
    """Find the NPZ ScanIDs that are duplicate exports of another ScanID.

    ScanIDs can have "-MR<n>" addons, e.g. "16", "16-MR1", "16-MR2" and "16-MR1-MR1".
    Some are pixel-identical copies (e.g. "16-MR1" of "16", or "16-MR1-MR1" of
    "16-MR2"), others are different acquisitions (e.g. "16-MR1" and "16-MR2" when "16"
    does not exist). The addon does not show which, thus the metadata is used: a
    ScanID is a copy when another ScanID with the same number has the same normalised
    description and the same instance numbers. The ScanID with the fewest addons is kept
    as the original.

    Args:
        scan_id_to_description: The SeriesDescription of each ScanID.
        scan_id_to_instance_nums: The instance numbers of the files of each ScanID.
            Only these ScanIDs are checked.

    Returns:
        The original ScanID that is kept, for each duplicate ScanID.
    """
    natural_key = natsort_keygen()
    originals: dict[tuple[str, str, tuple[int, ...]], str] = {}
    duplicates: dict[str, str] = {}
    for scan_id in sorted(
        scan_id_to_instance_nums,
        key=lambda scan_id: (scan_id.count("-MR"), natural_key(scan_id)),
    ):
        duplicate_key = (
            _scan_id_nr(scan_id),
            _normalise_description_full(scan_id_to_description.get(scan_id, "")),
            tuple(sorted(scan_id_to_instance_nums[scan_id])),
        )
        original = originals.setdefault(duplicate_key, scan_id)
        if original != scan_id:
            duplicates[scan_id] = original
    return duplicates


def _check_duplicates_with_pixels(
    subject_id: str,
    duplicates: dict[str, str],
    scan_id_to_slices: dict[str, list[np.ndarray]],
) -> None:
    """Confirm the result of _find_duplicate_scan_ids with the loaded images.

    There are two checks:

    1. Each duplicate has the same images as its original, thus no images are lost
       when the duplicate is dropped.
    2. The kept ScanIDs with the same number have different images, thus
       _find_duplicate_scan_ids did not miss a duplicate.

    Args:
        subject_id: The subject ID, for the error message.
        duplicates: The original ScanID of each duplicate ScanID (from
            _find_duplicate_scan_ids).
        scan_id_to_slices: The loaded slices of each ScanID, with the duplicates.

    Raises:
        DuplicateScanIDError: If check 1 or check 2 fails.
    """
    # The number and the images of each ScanID, e.g. ("16", <images>) for "16-MR2".
    # The number limits check 2 to ScanIDs with the same number. The images are
    # sorted, so the slice order does not matter. A hash of the pixels is used to keep
    # the key small.
    image_fingerprints = {
        scan_id: (
            _scan_id_nr(scan_id),
            *sorted(
                (img.shape, img.dtype.str, hashlib.blake2b(img.tobytes()).digest())
                for img in slices
            ),
        )
        for scan_id, slices in scan_id_to_slices.items()
    }

    # Check 1: No lost images; each duplicate has the same images as its original. A
    # duplicate that is not loaded (e.g. a derived ScanID) is not used, thus it is not
    # checked. An original that is not loaded has no images, thus its duplicate fails
    # the check.
    for duplicate, original in duplicates.items():
        if duplicate in image_fingerprints and image_fingerprints[
            duplicate
        ] != image_fingerprints.get(original):
            msg = (
                f"Subject '{subject_id}': possible lost images; duplicate ScanID "
                f"'{duplicate}' has other images than its original ScanID "
                f"'{original}' (or '{original}' has no loaded images). Thus "
                f"'{duplicate}' is possibly not a copy, and dropping it can lose "
                "images. Check _find_duplicate_scan_ids."
            )
            raise DuplicateScanIDError(msg)

    # Check 2: No missed duplicates; the kept ScanIDs with the same number have
    # different images, thus _find_duplicate_scan_ids did not miss a duplicate.
    kept_images: dict[tuple, str] = {}
    for scan_id, scan_id_images in image_fingerprints.items():
        if scan_id in duplicates:
            continue
        if scan_id_images in kept_images:
            msg = (
                f"Subject '{subject_id}': possible missed duplicates; kept ScanIDs "
                f"'{kept_images[scan_id_images]}' and '{scan_id}' have the same "
                "number and the same images. _find_duplicate_scan_ids missed this "
                "duplicate."
            )
            raise DuplicateScanIDError(msg)
        kept_images[scan_id_images] = scan_id


def _descriptions_match(
    tokens_a: list[str], tokens_b: list[str], *, has_part_tokens: bool
) -> bool:
    """Return True if two series descriptions belong to the same series.

    The descriptions are given as the tokens of their base: the full normalised
    description (see _normalise_description_full, which also replaces whitespace with
    an underscore) without the part tokens at the end (see _remove_part_tokens), split
    on underscores. The descriptions match if 1 of these 3 conditions is True:

    1. The bases are equal, and at least 1 of the 2 descriptions had part tokens at
       the end. Then the descriptions differ only in their part tokens.
    2. They start with 2 or more equal tokens. The tokens after this start can be
       different.
    3. The shorter description is the full start of the longer description, with 1
       or more equal tokens. Then 1 equal token is sufficient, because the longer
       description only adds tokens at the end.

    In all other cases, 1 equal token is not sufficient: the first token is often a
    general name, and the second token can show a different protocol.

    Examples (bases between brackets):

    - "Flow" and "Flow_MAG": equal bases ("flow") and part tokens, match by
      condition 1.
    - "REST_AIF" and "REST_HR_MOCO": equal bases ("rest") and part tokens, match by
      condition 1.
    - "stressperfusion_1.4mm_AIF" and "stressperfusion_1.4mm_HR_MOCO": equal
      bases ("stressperfusion_1.4mm") and part tokens, match by condition 1.
    - "Aortic Flow" and "Aortic Flow_MAG": equal bases ("aortic_flow") and part
      tokens, match by condition 1.
    - "Cine SAX" and "Cine SAX": 2 equal tokens and no part tokens, match by
      condition 2.
    - "T1" and "T1_MOLLI": 1 equal token and a full start, match by condition 3.
    - "stressperfusion_1.4mm" and "stressperfusion_3.0mm": 1 equal token and no full
      start, no match (different resolutions).
    - "Cine" and "Cine": 1 equal token, the same length and no part tokens, no match.

    Args:
        tokens_a: The tokens of the base of description A.
        tokens_b: The tokens of the base of description B.
        has_part_tokens: A flag indicating whether description A or B (or both) had
            part tokens at the end.

    Returns:
        True if the descriptions match, else False.
    """
    # Condition 1: the descriptions differ only in their part tokens.
    if has_part_tokens and tokens_a == tokens_b:
        return True

    # Count the equal tokens at the start of both descriptions, until the first token
    # that is different. zip() stops at the end of the shorter description.
    nr_common_tokens = 0
    for token_a, token_b in zip(tokens_a, tokens_b, strict=False):
        if token_a != token_b:
            break
        nr_common_tokens += 1

    # Condition 2: two or more equal tokens.
    if nr_common_tokens >= 2:  # noqa: PLR2004
        return True

    # Condition 3: the shorter description is the full start of the longer one, with
    # 1 or more equal tokens. The lengths must be different, so identical 1-token
    # descriptions do not match.
    is_full_prefix = nr_common_tokens == min(len(tokens_a), len(tokens_b))
    is_same_length = len(tokens_a) == len(tokens_b)
    return nr_common_tokens >= 1 and is_full_prefix and not is_same_length


def _group_scan_ids_into_series(
    scan_id_to_description: dict[str, str],
    scan_id_to_label: dict[str, str],
    scan_ids: list[str],
    *,
    max_scan_nr_gap: int | None = None,
) -> list[list[str]]:
    """Group the ScanIDs that are parts of the same series.

    E.g. the MAG and P parts of a flow series, the PSIR and MAG parts of an LGE
    series, or the AIF and HR parts of a perfusion series.

    Only ScanIDs with the same label can be grouped. This prevents an unlabelled ScanID
    (e.g. a derived "T1 Map" ScanID that is not in the mapping file) from being grouped
    with a labelled ScanID and giving its "NoGroup" label to the whole series.

    Two ScanIDs with the same label go in the same group when their descriptions match
    according to the _descriptions_match function.

    Grouping is transitive (union-find): if A matches B and B matches C, then A, B
    and C are in one group, even when A does not match C directly. All ScanIDs in a
    group still have the same label, as only ScanIDs with the same label are joined.

    Then each group is split where the ScanID numbers have a step larger than
    max_scan_nr_gap (see shared._split_at_scan_nr_gaps), so a repeat of the
    same scan later in the exam is a separate series.

    Args:
        scan_id_to_description: The SeriesDescription of each ScanID.
        scan_id_to_label: The label of each ScanID.
        scan_ids: The ScanIDs to group.
        max_scan_nr_gap: The largest step between the ScanID numbers (e.g. 16 for
            "16-MR2") in one series. Defaults to None, which does not split series.

    Returns:
        One group of ScanIDs per series. The ScanIDs in each group, and the groups (by
        their first ScanID), are in the order of scan_ids.
    """
    # Tokens of the base of each description (without the part tokens at the end), and
    # if the description had part tokens.
    base_tokens: dict[str, list[str]] = {}
    has_part_tokens: dict[str, bool] = {}
    for scan_id in scan_ids:
        full_desc = _normalise_description_full(scan_id_to_description.get(scan_id, ""))
        base_desc = _remove_part_tokens(full_desc)
        base_tokens[scan_id] = base_desc.split("_")
        has_part_tokens[scan_id] = base_desc != full_desc

    # Union-find: each ScanID points to a parent ScanID in its group, and the root of
    # a group points to itself. Initialize parent dictionary so each ScanID points to
    # itself, i.e. each ScanID is a group of its own. This dictionary is updated below.
    parent: dict[str, str] = {scan_id: scan_id for scan_id in scan_ids}

    def _find_root(scan_id: str) -> str:
        """Return the root ScanID of the group that scan_id is in."""
        while parent[scan_id] != scan_id:
            scan_id = parent[scan_id]
        return scan_id

    # Compare each pair of ScanIDs once.
    for idx, scan_id_a in enumerate(scan_ids):
        for scan_id_b in scan_ids[idx + 1 :]:
            if scan_id_to_label[scan_id_a] != scan_id_to_label[scan_id_b]:
                continue  # no grouping; labels do not match
            if not _descriptions_match(
                base_tokens[scan_id_a],
                base_tokens[scan_id_b],
                has_part_tokens=has_part_tokens[scan_id_a]
                or has_part_tokens[scan_id_b],
            ):
                continue  # no grouping; descriptions do not match

            # Join the two groups: the root of the group of A points to the root of
            # the group of B. This makes the grouping transitive, e.g. "T1_MOLLI" and
            # "T1_SHMOLLI" do not match (1 equal token), but both join the group of
            # "T1" when it is also in scan_ids.
            root_a = _find_root(scan_id_a)
            root_b = _find_root(scan_id_b)
            if root_a != root_b:
                parent[root_a] = root_b

    # Group all ScanIDs by their root in a dictionary.
    groups: dict[str, list[str]] = {}
    for scan_id in scan_ids:
        groups.setdefault(_find_root(scan_id), []).append(scan_id)

    # Split off the repeats of the same scan, and keep the groups in the order of
    # their first ScanID.
    scan_id_position = {scan_id: idx for idx, scan_id in enumerate(scan_ids)}
    return sorted(
        (
            part
            for group in groups.values()
            for part in _split_at_scan_nr_gaps(
                group,
                _scan_id_nr,
                max_scan_nr_gap,
            )
        ),
        key=lambda part: scan_id_position[part[0]],
    )


def _load_npz_slices(
    scan_id_to_npz_paths: dict[str, list[Path]],
    scan_id_to_description: dict[str, str],
) -> dict[str, list[np.ndarray]]:
    """Load the slices of each ScanID, in the order of their files.

    Derived ScanIDs are skipped (see _DERIVED_DESCRIPTION_PATTERN). A file that cannot
    be loaded is skipped with a warning, and the other slices of its ScanID are kept.

    Args:
        scan_id_to_npz_paths: The NPZ paths of each ScanID, sorted by instance number
            (from _list_npz_files).
        scan_id_to_description: The SeriesDescription of each ScanID, for the
            _DERIVED_DESCRIPTION_PATTERN check.

    Returns:
        The loaded slices of each ScanID, with the ScanIDs in natural order ("9" before
        "10"; a string sort puts "10" first). This order sets the slice order of a
        merged series and the ScanID that names it (PSIR ScanIDs are put last, see
        _process_npz_subject). ScanIDs without loaded slices are not included.
    """
    scan_id_to_slices: dict[str, list[np.ndarray]] = {}
    for scan_id in natsorted(scan_id_to_npz_paths):
        if _DERIVED_DESCRIPTION_PATTERN.search(scan_id_to_description.get(scan_id, "")):
            continue
        slices: list[np.ndarray] = []
        for npz_path in scan_id_to_npz_paths[scan_id]:
            try:
                slices.append(np.load(npz_path)[_NPZ_IMAGE_KEY])
            except Exception as e:  # noqa: BLE001  # any broken file: skip slice, keep ScanID
                print(f"  Warning: could not load '{npz_path}': {e}")
        if slices:
            scan_id_to_slices[scan_id] = slices
    return scan_id_to_slices


def _has_negative_values(slices: list[np.ndarray]) -> bool:
    """Return True if a slice has a negative value, as PSIR slices can have."""
    return any(np.min(img) < 0 for img in slices)


def _process_npz_subject(
    subject_folder: Path,
    subject_id: str,
    subject_out_path: Path,
    label_maps: SeriesLabelMaps,
    *,
    max_nr_slices: int | None = None,
    max_scan_nr_gap: int | None = None,
) -> list[dict[str, str | int | float]]:
    """Reformat one NPZ Cardisort subject into NIfTI files.

    The NPZ files are listed and loaded, derived and duplicate ScanIDs are removed, and
    the other ScanIDs are grouped into series. One NIfTI file is saved per series.

    The subject folder has an "images" folder (_IMAGES_FOLDER_NAME) with one NPZ file
    per slice, and a "series_descriptions.csv" file (_SERIES_CSV_NAME) with the ScanID,
    SeriesDescription and FileName of each NPZ file.

    Args:
        subject_folder: The folder of the subject.
        subject_id: The subject ID.
        subject_out_path: The folder to save the NIfTI files of the subject in.
        label_maps: The lookups to find the label of each series.
        max_nr_slices: The maximum number of slices to save per series. Defaults to
            None, which keeps all slices.
        max_scan_nr_gap: The largest step between the ScanID numbers in one series
            (see _group_scan_ids_into_series). Defaults to None, which does not split
            series.

    Returns:
        The dataset .csv rows, one per saved series.

    Raises:
        DuplicateScanIDError: If the loaded pixels do not agree with the duplicate
            ScanID rule (see _check_duplicates_with_pixels). This stops the run.
        FileNotFoundError: If series_descriptions.csv does not exist. This skips the
            subject.
        ValueError: If series_descriptions.csv misses a column. This skips the subject.
    """
    scan_id_to_description, scan_id_to_npz_paths, missing_stems = _list_npz_files(
        subject_folder
    )
    if missing_stems:
        print(
            f"  Warning: {len(missing_stems)} NPZ file(s) not found for subject '{subject_id}'"
        )

    # ScanIDs that are duplicate exports of another ScanID, e.g. "16-MR1" of "16".
    # They are loaded below to confirm them with the pixels, then dropped.
    duplicates = _find_duplicate_scan_ids(
        scan_id_to_description,
        {
            scan_id: [_instance_num_from_filename(path.stem, scan_id) for path in paths]
            for scan_id, paths in scan_id_to_npz_paths.items()
        },
    )

    # Load the slices of all non-derived ScanIDs, with the duplicates (for the pixel
    # check).
    scan_id_to_slices = _load_npz_slices(scan_id_to_npz_paths, scan_id_to_description)

    # Use all loaded slices to verify the duplicate detection.
    _check_duplicates_with_pixels(subject_id, duplicates, scan_id_to_slices)
    for duplicate in duplicates:
        scan_id_to_slices.pop(duplicate, None)  # remove the duplicate

    scan_id_to_label = {
        scan_id: label_maps.classify(scan_id_to_description.get(scan_id, ""))[0]
        for scan_id in scan_id_to_slices
    }

    used_filenames: set[str] = set()
    csv_rows: list[dict[str, str | int | float]] = []
    for series_scan_ids in _group_scan_ids_into_series(
        scan_id_to_description,
        scan_id_to_label,
        list(scan_id_to_slices),
        max_scan_nr_gap=max_scan_nr_gap,
    ):
        # Put PSIR ScanIDs (with a negative value) last, so the series gets the ScanID
        # and SeriesDescription of a magnitude ScanID. The sort is stable, so the
        # natural order stays. Slices with a negative value are removed later (see
        # shared._save_series_nifti).
        series_scan_ids.sort(
            key=lambda member_scan_id: _has_negative_values(
                scan_id_to_slices[member_scan_id]
            )
        )
        scan_id = series_scan_ids[0]
        slices = [
            img
            for series_scan_id in series_scan_ids
            for img in scan_id_to_slices[series_scan_id]
        ]

        saved_series = _save_series_nifti(
            slices,
            scan_id,
            subject_id,
            subject_out_path,
            used_filenames,
            dtype=np.int16,
            max_nr_slices=max_nr_slices,
        )
        if saved_series is None:
            continue
        stacked_image, nifti_filename, original_nr_valid_slices = saved_series
        csv_rows.append(
            _build_csv_row(
                subject_id,
                scan_id,
                scan_id_to_description.get(scan_id, ""),
                label_maps=label_maps,
                stacked_image=stacked_image,
                nifti_filename=nifti_filename,
                original_nr_valid_slices=original_nr_valid_slices,
                vendor_name="Siemens",  # all current NPZ data is from Siemens
            )
        )

    return csv_rows
