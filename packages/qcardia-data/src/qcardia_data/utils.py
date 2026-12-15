import json
from pathlib import Path

import pandas as pd
import torch
import yaml


def sample_from_csv_by_group(
    csv_path: Path, sample_nr: int, group_key: str, output_key: str, seed: int = 0
) -> list[str]:
    """Sample output key from csv file by group key

    Args:
        csv_path (Path): path to csv file to load as pandas dataframe
        sample_nr (int): number of samples to take from each group
        group_key (str): key to group by
        output_key (str): key to output
        seed (int, optional): seed for random sampling. Defaults to 0.

    Returns:
        list[str]: sorted list of outputs
    """
    df = pd.read_csv(csv_path, index_col=0, dtype={group_key: str, output_key: str})
    return sorted(
        df.groupby(group_key, group_keys=False, dropna=False).apply(
            lambda x: x.sample(sample_nr, random_state=seed)
        )[output_key]
    )


def print_dict(d: dict, prepend: str = "", max_len: int = 256) -> None:
    """Recursively print dictionary with formatting.

    Args:
        d (dict): dictionary to print
        prepend (str, optional): string to prepend to each line. Defaults to "".
        max_len (int, optional): maximum length of each line. Defaults to 256.
    """
    key_max_len = min(max([len(key) for key in d]) + len(prepend) + 2, max_len)
    value_max_len = min(max([len(str(d[key])) for key in d]) + 2, max_len)
    for key in d:
        if isinstance(d[key], torch.Tensor) and torch.numel(d[key]) >= 10:
            # print tensor properties for large tensors
            print(f"{prepend + key + ' - tensor properties:'}")
            properties_dict = {
                "shape": d[key].shape,
                "min": torch.min(d[key].float()).item(),
                "max": torch.max(d[key].float()).item(),
                "mean": torch.mean(d[key].float()).item(),
                "std": torch.std(d[key].float()).item(),
            }
            print_dict(properties_dict, prepend=prepend + "  ", max_len=max_len)
        elif isinstance(d[key], dict):
            # recursively print sub-dictionaries
            print(f"{prepend}dict: {key}")
            print_dict(d[key], prepend=prepend + "  ", max_len=max_len)
        else:
            print(
                f"{prepend + key + ':':{key_max_len}}"
                + f"{d[key]!s:{value_max_len}}{type(d[key])}"
            )


def dict_to_subject_list(dataset_dict: dict) -> list[str]:
    """Convert dictionary of datasets with lists of subjects to list of subjects

    Inverse of `subject_list_to_dict` function.

    Args:
        dataset_dict (dict): dictionary of datasets with lists of subjects

    Returns:
        list[str]: list of subjects in the format `dataset-subject`
    """
    subject_list = []
    for dataset in dataset_dict:
        subject_list.extend(
            [f"{dataset}-{subject}" for subject in dataset_dict[dataset]]
        )
    return sorted(subject_list)


def subject_list_to_dict(subject_list: list[str]) -> dict:
    """Convert list of subjects to dictionary of datasets with lists of subjects

    Inverse of `dict_to_subject_list` function.

    Args:
        subject_list (list[str]): list of subjects in the format `dataset-subject`

    Returns:
        dict: dictionary of datasets with lists of subjects
    """
    subject_dict = {}
    for subject in subject_list:
        split_list = subject.split("-")
        dataset_name = split_list[0]
        if dataset_name not in subject_dict:
            subject_dict[dataset_name] = []
        subject_dict[dataset_name].append("-".join(split_list[1:]))
    return subject_dict


def data_to_file(data: dict, file_path: Path | str) -> None:
    """Save data to file in standardized yaml or json format

    Args:
        data (dict): data dictionary to save
        file_path (Path | str): path to save file to, including file extension
    """
    if isinstance(file_path, str):
        file_path = Path(file_path)
    if file_path.suffix == ".yaml":
        with file_path.open("w") as f:
            f.write(yaml.dump(data, default_style='"'))
    elif file_path.suffix == ".json":
        with file_path.open("w") as f:
            f.write(json.dumps(data, indent=4))


def load_file(file_path: Path):
    suffix = file_path.resolve().suffix
    if suffix == ".yaml":
        with open(file_path) as f:
            file_contents = yaml.load(f, Loader=yaml.FullLoader)
        return file_contents
    raise NotImplementedError(f"`{suffix}` not supported")


def read_dataset_csv(csv_path):
    return pd.read_csv(csv_path, index_col=0, dtype={"SubjectID": str})


def evenly_spaced_idxs(nr_available: int, nr_select: int) -> torch.Tensor:
    """Return the indices of a fixed number of approximately evenly spaced items.

    Each available item is a cell of equal width, so the full range goes from the
    start of the first item to the end of the last item. This range is split into
    nr_select equally sized intervals, and the item at the center of each interval is
    selected. For example, with nr_select=5, the items at 10%, 30%, 50%, 70%, and 90%
    of the range are selected, e.g. [1, 3, 5, 7, 9] for 10 available items. This gives
    the same indices as torch.nn.functional.interpolate with mode="nearest-exact".

    When nr_available is equal to or larger than nr_select, all indices are unique.
    When nr_available is smaller than nr_select, the result contains duplicate indices.

    Args:
        nr_available: The number of items to select from.
        nr_select: The number of items to select.

    Returns:
        A long tensor with nr_select indices in ascending order.
    """
    # floor((i + 0.5) * nr_available / nr_select), multiplied by 2 to only use integers
    return (2 * torch.arange(nr_select) + 1) * nr_available // (2 * nr_select)
