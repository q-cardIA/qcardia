from pathlib import Path

import numpy as np
import pandas as pd
import torch

from qcardia_data.pipeline.label_class_map import LabelClassMap
from qcardia_data.utils import dict_to_subject_list, read_dataset_csv


def process_key_pairs(key_pairs, separate_key_pairs=False):
    processed_key_pairs = []

    for key_pair in key_pairs:
        processed_key_pair = []
        for key in key_pair:
            if key.lower() in ["none", ""]:
                key = None
            processed_key_pair.append(key)
        processed_key_pairs.append(processed_key_pair)

    if separate_key_pairs:
        image_keys = [key_pair[0] for key_pair in processed_key_pairs]
        label_keys = [key_pair[1] for key_pair in processed_key_pairs]
        return image_keys, label_keys
    return processed_key_pairs


def build_dataset_paths(
    cached_dataset_path: Path,
    subject_data_split: dict,
    print_summary: str | None = "dev",
) -> dict:
    """Build dictionary of paths to cached data files for each dataset split.

    Args:
        cached_dataset_path (Path): Path of cached dataset
        subject_data_split (dict): Dictionary of subject IDs for each dataset split
        print_summary (str | None, optional): for which of the train/valid/test dataset
            splits to print number of files and subjects. Options: "dev", "test", "all".
            Defaults to "train".

    Raises:
        ValueError: file(s) found for subject, but subject not found in data split

    Returns:
        dict: Dictionary of paths to cached data files for each of the train/valid/test
            dataset splits.
    """
    file_paths = sorted(cached_dataset_path.glob("*.pt"))
    subject_paths_dict = {}
    for file_path in file_paths:
        subject_id = "-".join(file_path.name.split("-")[0:2])
        if subject_id not in subject_paths_dict:
            subject_paths_dict[subject_id] = []
        subject_paths_dict[subject_id].append(file_path)

    # convert lists per datasubset to lists of all subject IDs
    train_subjects = dict_to_subject_list(subject_data_split["train"])
    valid_subjects = dict_to_subject_list(subject_data_split["valid"])
    test_subjects = dict_to_subject_list(subject_data_split["test"])

    # build paths for each dataset split
    subjects = sorted(subject_paths_dict.keys())
    paths = {"train": [], "valid": [], "test": []}
    for subject in subjects:
        if subject in train_subjects:
            paths["train"].extend(subject_paths_dict[subject])
        elif subject in valid_subjects:
            paths["valid"].extend(subject_paths_dict[subject])
        elif subject in test_subjects:
            paths["test"].extend(subject_paths_dict[subject])
        else:  # make sure no subjects are omitted unintentionally
            raise ValueError(f"subject {subject} not in data split")

    # provide number of found files and subjects for cached dataset split(s)
    if print_summary is not None:
        print(f"dataset path: '{cached_dataset_path}'")
        if print_summary == "test":
            print_dataset_summary("test", len(paths["test"]), len(test_subjects))
        else:
            print_dataset_summary("train", len(paths["train"]), len(train_subjects))
            print_dataset_summary("valid", len(paths["valid"]), len(valid_subjects))
            if print_summary == "all":
                print_dataset_summary("test", len(paths["test"]), len(test_subjects))

    return paths


def build_sampler_weights(
    cached_dataset_csv_path: Path,
    data_subset_paths: list[str],
    columns_of_interest: list[str],
    *,
    label_class_maps: dict[str, LabelClassMap] | None = None,
    prevent_negative_value_sampling: bool = False,
    marginal_class_balancing_settings: dict | None = None,
    print_marginal_class_balancing_scores: bool = True,
) -> torch.Tensor:
    """Build a vector of weights for weighted sampling of the dataset.

    Multiple columns of interest can be used to build the weights vector, the method of
    which depends on marginal_class_balancing_settings. If None, each unique
    combination of values in the columns of interest is assigned an equal weight, which
    does not ensure each column of interest is equally weighted when looked at
    separately. If not None, each column is balanced independently with an
    approximating iterative approach.

    Args:
        cached_dataset_csv_path (Path): path to cached datset csv file
        data_subset_paths (List[str]): paths to the cached dataset files
        columns_of_interest (List[str]): list of columns in the cached datset csv file
            to use for weighted sampling
        label_class_maps: The label class map of each column, to change the column of
            interest values before the weights are calculated, like
            MapLabelClassd.label_class_maps. Expects the values to be integers, and
            does not map negative values. Defaults to None.
        prevent_negative_value_sampling: A flag indicating whether to prevent samples
            with a negative value in any of the columns of interest from being sampled,
            which assumes that all values are integers. Defaults to False.
        marginal_class_balancing_settings: The settings of the iterative balancing,
            given as keyword arguments to get_marginal_class_balancing_weights. If
            None, each unique combination of values across all columns of interest is
            balanced equally. This is guaranteed to balance every combination of
            columns of interest, and thus always balances perfectly if there is only
            one column of interest, but can result in heavily skewed class
            distributions for multiple columns of interest. If not None, iterative
            optimization gets as close as possible to the ideal class balance for each
            class in isolation, by minimizing the overall marginal class imbalance
            through a KL divergence optimization. This iterative option is intended to
            find the best possible balance for multiple columns of interest (and is
            thus disabled when only one column of interest is provided), but can still
            result in far from ideal class balancing for some class
            distributions/combinations. Defaults to None.
        print_marginal_class_balancing_scores: A flag indicating whether to print
            details and results of the sampling weight class balancing. Only
            applicable for multiple columns of interest, where an ideal balance cannot
            be guaranteed. Defaults to True.

    Returns:
        A tensor with one weight per data subset path, to equalize the number of
        samples per class. Samples that are prevented from being sampled get a weight
        of 0.0.

    Raises:
        ValueError: If the cached dataset .csv file has duplicate file_id values or
            duplicate column names after lowercasing, or if not all columns of
            interest are in it. Also raised with marginal class balancing if a column
            of interest contains NaN values, or if min_relative_sample_weight is not
            in the range [0.0, 1.0).
    """
    cached_dataset_df = read_dataset_csv(cached_dataset_csv_path)
    if cached_dataset_df["file_id"].duplicated().any():
        msg = (
            "Cached dataset .csv contains duplicate file_id values, indicating an error "
            "being introduced during reformatting or caching."
        )
        raise ValueError(msg)

    # Remove capitalization in columns of interest (can be different in .csv/config
    # files, this ensures compatibility with label_class_mapping fields in the config).
    cached_dataset_df.columns = cached_dataset_df.columns.str.lower()
    columns_of_interest = [col.lower() for col in columns_of_interest]
    if cached_dataset_df.columns.has_duplicates:
        duplicates = cached_dataset_df.columns[cached_dataset_df.columns.duplicated()]
        msg = (
            f"Cached dataset .csv column(s) {list(duplicates)} are duplicates after "
            "lowercasing, this should be avoided for clarity and breaks allowing "
            "different capitalization in the .csv file and dataloader output dicts "
            "(added for flexibility)"
        )
        raise ValueError(msg)

    if not all(column in cached_dataset_df.columns for column in columns_of_interest):
        msg = (
            f"Columns of interest {columns_of_interest} not all in dataframe columns "
            f"{list(cached_dataset_df.columns)}"
        )
        raise ValueError(msg)

    # Build dataframe with columns of interest values in the order of the provided data.
    columns_of_interest_values = []
    for data_subset_path in data_subset_paths:
        columns_of_interest_value = cached_dataset_df[
            cached_dataset_df["file_id"] == Path(data_subset_path).stem
        ][columns_of_interest]
        columns_of_interest_values.append(columns_of_interest_value)

    columns_of_interest_df = pd.concat(columns_of_interest_values, ignore_index=True)

    # Map columns of interest if applicable.
    if label_class_maps is not None:
        for label_name, label_class_map in label_class_maps.items():
            column = label_name.lower()
            if column not in columns_of_interest_df:
                continue  # skip any mapped classes that are not a column of interest
            columns_of_interest_df[column] = columns_of_interest_df[column].map(
                label_class_map.map
            )

    # Remove data if any values in the columns of interest are negative.
    total_nr_samples = len(columns_of_interest_df)
    valid_sampling_mask = None
    if prevent_negative_value_sampling:
        valid_sampling_mask = ~(columns_of_interest_df < 0).any(axis=1)
        columns_of_interest_df = columns_of_interest_df.loc[valid_sampling_mask]

    if marginal_class_balancing_settings is not None and len(columns_of_interest) > 1:
        # Approximate the ideal class balance for each class in isolation.
        weights = get_marginal_class_balancing_weights(
            columns_of_interest_df, **marginal_class_balancing_settings
        ).numpy()

    else:  # balance each unique combination of values across all columns of interest
        weights_df = (
            len(columns_of_interest_df)
            / columns_of_interest_df.groupby(columns_of_interest, dropna=False).size()
        ).reset_index(name="weights")

        # Merge the weights with the dataframe so each subject has its own weight.
        merged_df = columns_of_interest_df.merge(
            weights_df, on=columns_of_interest, how="left"
        )
        weights = merged_df["weights"].to_numpy()

    # Print details and results of the multi-class balancing if relevant.
    if print_marginal_class_balancing_scores and len(columns_of_interest) > 1:
        print(f"Weighted sampling active for classes: {columns_of_interest}", end=", ")
        if marginal_class_balancing_settings is not None:
            print("minimizing overall marginal class imbalance...")
        else:
            print("balancing every possible combination of all classes...")
        print_marginal_balance_scores(weights, columns_of_interest_df)

    # Add previously removed samples back to weights with a value of 0.0.
    if valid_sampling_mask is not None:
        all_weights = np.zeros(total_nr_samples, dtype=np.float64)
        all_weights[valid_sampling_mask.to_numpy()] = weights
        weights = all_weights.copy()

    return torch.from_numpy(weights)


def get_marginal_class_balancing_weights(
    columns_of_interest_df: pd.DataFrame,
    *,
    min_relative_sample_weight: float = 0.1,
    weight_regularization: float = 3e-5,
    learning_rate: float = 0.01,
    max_nr_iterations: int = 100_000,
    early_stopping_patience: int = 100,
) -> torch.Tensor:
    """Optimize sample weights to minimize the marginal class imbalance.

    Each column is targeted independently for a uniform marginal distribution, while all
    columns/labels are optimized simultaneously using a KL divergence loss. These
    targets can be impossible to achieve simultaneously given the dataset (and possibly
    the minimum weight constraint), in which case the optimizer returns the weights
    that minimize the aggregate KL objective. The resulting weights have a mean of 1.0,
    so a weight of 1.0 indicates the average 1/N sampling probability.

    Args:
        columns_of_interest_df: The DataFrame with the columns of interest to balance.
            Unique values are automatically converted to consecutive integer classes.
        min_relative_sample_weight: The minimum weight a sample can get, relative to
            the average sample weight. As the weights are optimized as log weights, the
            actual final weights are likely slightly higher than the minimum values, but
            never lower. Defaults to 0.1.
        weight_regularization: The weight of the loss component of the mean squared
            error (MSE) of the weights compared to 1.0. Set to 0.0 to disable weight
            regularization. Defaults to 3e-5.
        learning_rate: The learning rate of the Adam optimizer. Defaults to 0.01.
        max_nr_iterations: The maximum number of iterations to optimize the weights.
            Early stopping can stop the optimization earlier. Defaults to 100_000.
        early_stopping_patience: The number of iterations without a loss improvement
            for early stopping to trigger. Defaults to 100.

    Returns:
        A tensor with one weight for each row (sample) of columns_of_interest_df, with
        a mean of 1.0.

    Raises:
        ValueError: If columns_of_interest_df contains NaN values, or if
            min_relative_sample_weight is not in the range [0.0, 1.0).
    """
    if columns_of_interest_df.isna().to_numpy().any():
        msg = "NaN values are not supported values to balance weights for."
        raise ValueError(msg)

    if min_relative_sample_weight < 0.0 or min_relative_sample_weight >= 1.0:
        msg = "Requires 0.0 <= min_relative_sample_weight < 1.0"
        raise ValueError(msg)

    dtype = torch.float64
    column_data = []
    for column in columns_of_interest_df.columns:
        codes, uniques = pd.factorize(columns_of_interest_df[column], sort=False)
        column_data.append(
            (  # tuple containing: nr_classes, coded_sample_idxs, target
                len(uniques),  # nr_classes
                torch.as_tensor(codes, dtype=torch.long),  # coded_sample_idxs
                torch.full((len(uniques),), 1.0 / len(uniques), dtype=dtype),  # target
            )
        )

    nr_samples = len(columns_of_interest_df)

    log_weights = torch.zeros(nr_samples, dtype=dtype, requires_grad=True)
    optimizer = torch.optim.Adam([log_weights], lr=learning_rate)

    # Sum over classes to obtain the KL divergence for each marginal distribution.
    kl_loss = torch.nn.KLDivLoss(reduction="sum", log_target=False)

    def log_weights_to_weights(
        log_weights: torch.Tensor, min_relative_weight: float
    ) -> torch.Tensor:
        # Convert log-weights to normalized sample probabilities.
        sample_probabilities = torch.softmax(log_weights, dim=0)

        # Convert sample probabilities to relative weights.
        relative_weights = nr_samples * sample_probabilities

        # Account for the set minimum relative weight, ensure mean = 1.0.
        weights = min_relative_weight + (1.0 - min_relative_weight) * relative_weights

        return weights

    # Set up early stopping.
    nr_iterations_without_improvement = 0
    best_log_weights = log_weights.detach().clone()
    best_loss = float("inf")

    for _ in range(max_nr_iterations):
        optimizer.zero_grad()

        weights = log_weights_to_weights(log_weights, min_relative_sample_weight)

        column_losses = []
        # Calculate loss independently per column/label.
        for nr_classes, coded_sample_idxs, target in column_data:
            # Calculate weighted probabilities for every label class (summing to 1.0).
            class_probabilities = torch.zeros(nr_classes, dtype=dtype)
            class_probabilities.scatter_add_(0, coded_sample_idxs, weights)
            class_probabilities /= class_probabilities.sum()

            # Calculate KL(target || current) for marginal distribution of a single
            # column (order of arguments swapped below to account for default PyTorch
            # loss function input order).
            column_loss = kl_loss(class_probabilities.log(), target)

            column_losses.append(column_loss)

        # Give every column/label equal importance in total loss.
        marginal_loss = torch.stack(column_losses).mean()
        weight_penalty = torch.square(weights - 1.0).mean()  # MSE to 1.0 weights

        total_loss = marginal_loss + weight_penalty * weight_regularization

        # Stop early if the loss does not improve for early_stopping_patience
        # iterations.
        if total_loss < best_loss:
            best_loss = total_loss.item()
            best_log_weights = log_weights.detach().clone()
            nr_iterations_without_improvement = 0
        else:
            nr_iterations_without_improvement += 1
            if nr_iterations_without_improvement >= early_stopping_patience:
                break

        # Update log weights.
        total_loss.backward()
        optimizer.step()

    # Convert best log weights to weights, taking into account min relative weight.
    weights = log_weights_to_weights(best_log_weights, min_relative_sample_weight)

    return weights


def print_marginal_balance_scores(
    weights: np.ndarray,
    columns_of_interest_df: pd.DataFrame,
) -> None:
    """Print the relative marginal sampling score of each class.

    The scores indicate how successful the weighted sampling is for the given dataset.
    The meaning of a score for a class:

    - 0.0: not sampled.
    - Below 1.0: undersampled.
    - 1.0: ideally balanced.
    - Above 1.0: oversampled.

    Args:
        weights: The sample weights, with one weight per row of columns_of_interest_df.
        columns_of_interest_df: The DataFrame with the columns to evaluate the marginal
            sampling probabilities of.

    Raises:
        ValueError: If weights contains values that are not finite or are negative.
    """
    if not np.isfinite(weights).all():
        msg = "weights must contain only finite values."
        raise ValueError(msg)

    if (weights < 0).any():
        msg = "weights must be non-negative."
        raise ValueError(msg)

    sample_probabilities = weights / weights.sum()

    named_scores = {}
    for column in columns_of_interest_df.columns:
        values = columns_of_interest_df[column].to_numpy()

        # Sort the classes for the print, with missing values (NaN) as the last class.
        codes, uniques = pd.factorize(values, sort=True, use_na_sentinel=False)

        # Sum the sampling probabilities belonging to each class.
        class_probabilities = np.bincount(
            codes, weights=sample_probabilities, minlength=len(uniques)
        )
        ideal_probability = 1.0 / len(uniques)  # uniform target probabilities

        # Relative score: 1.0 means exactly ideal.
        relative_scores = class_probabilities / ideal_probability

        named_scores[column] = [
            (class_int, float(score))
            for class_int, score in zip(uniques, relative_scores, strict=True)
        ]

    print("Marginal balance scores per class:")
    for column_of_interest, score_tuples in named_scores.items():
        scores = np.array([score_tuple[1] for score_tuple in score_tuples])
        summary = f"min={np.min(scores):0.2f}, median={np.median(scores):0.2f}, max={np.max(scores):0.2f}"
        score_texts = [
            f"{column_of_interest_class_name}: {score:.2f}"
            for column_of_interest_class_name, score in score_tuples
        ]
        print(f"  {column_of_interest}: {summary}\n    {', '.join(score_texts)}")

    print(
        "These marginal balance scores represent how close each class is to its ideal sampling rate to balance class occurrence:\n"
        "0.0 = not sampled, <1.0 = undersampled, 1.0 = ideally balanced, >1.0 = oversampled"
    )


def print_dataset_summary(name: str, nr_files: int, nr_subjects: int) -> None:
    """Print number of cached files and subjects, if any

    Args:
        name (str): name of the dataset split
        nr_files (int): number of files found in the dataset split
        nr_subjects (int): number of subjects for the dataset split
    """
    if nr_files <= 0:
        print(f"{name}: no cached files found ({nr_subjects} subjects in set)")
    else:
        print(f"{name}: found {nr_files} files from {nr_subjects} subjects")
