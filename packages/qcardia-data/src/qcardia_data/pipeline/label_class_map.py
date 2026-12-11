"""Mapping of the original classes of a label to mapped classes.

The mapping is set by the label_class_mapping config option, and is built from the
config with build_label_class_maps. The MapLabelClassd transform uses it to map the
class labels. Code outside the data pipeline can use DataModule.label_class_maps e.g.
for the number of mapped classes (nr_classes) or the original classes of each mapped
class (groups).

Typical usage example::

  label_class_map = LabelClassMap([1, [3, 4]])
  label_class_map.map(4)  # 1
  label_class_map.nr_classes  # 3, including the "other" class
  label_class_maps = build_label_class_maps(config)
"""

from collections.abc import Sequence


class LabelClassMap:
    """Mapping of the original (integer) classes of one label to mapped classes.

    The mapping is made from a list of original classes as in the label_class_mapping
    config option. Each item of the list gives one mapped class, with the index of the
    item as mapped class index. An item is one original class, or a list of original
    classes that are grouped into one mapped class. All original classes that are not
    in the list are grouped into an "other" class, which is the last mapped class.
    Negative original classes (unlabeled, usually -1) are not mapped.

    For example, for classes_of_interest [1, [3, 4]], the original classes are mapped as
    follows::

      1 -> 0
      3 -> 1
      4 -> 1
      other (0, 2, 5+) -> 2
    """

    def __init__(self, classes_of_interest: Sequence[int | Sequence[int]]) -> None:
        """Initialize the mapping from the original classes of each mapped class.

        Args:
            classes_of_interest: The original classes of interest, to be mapped to new
                consecutive classes, while other classes (not of interest) are grouped
                in a final "other" class.

        Raises:
            TypeError: If classes_of_interest contains a string.
            ValueError: If classes_of_interest contains an original class more than
                once.
        """
        self._groups: list[list[int]] = []
        self._mapped_classes: dict[int, int] = {}
        for idx, label_class in enumerate(classes_of_interest):
            if isinstance(label_class, str):
                # Prevent accidental looping over string datatype label classes. For now
                # it is expected that label classes are converted to unique integers
                # during data reformatting.
                msg = (
                    "label class mapping expects (iterable of) integer(s) classes, "
                    + f"found string `{label_class}` (idx {idx})"
                )
                raise TypeError(msg)

            group = [label_class] if isinstance(label_class, int) else list(label_class)
            for original_class in group:
                if original_class in self._mapped_classes:
                    msg = (
                        f"label class mapping contains class {original_class} more "
                        + "than once"
                    )
                    raise ValueError(msg)
                self._mapped_classes[original_class] = idx
            self._groups.append(group)

    @property
    def other_class_idx(self) -> int:
        """Mapped class index of the "other" class (the last mapped class)."""
        return len(self._groups)

    @property
    def nr_classes(self) -> int:
        """Number of mapped classes, including the "other" class."""
        return len(self._groups) + 1

    @property
    def groups(self) -> list[list[int]]:
        """Original classes of each mapped class, except the "other" class."""
        return [list(group) for group in self._groups]

    def map(self, original_class: int) -> int:
        """Return the mapped class of an original class, or a negative class as is."""
        if original_class < 0:  # special unlabeled case: stay unlabeled (usually -1)
            return original_class
        return self._mapped_classes.get(original_class, self.other_class_idx)

    def to_dict(self) -> dict[int | str, int]:
        """Return a dict from each original class and "other" to its mapped class."""
        return {**self._mapped_classes, "other": self.other_class_idx}

    def __str__(self) -> str:
        """Return the mapping as text, e.g. "1 -> 0, 3 -> 1, 4 -> 1, other -> 2"."""
        mappings = [f"{k} -> {v}" for k, v in self.to_dict().items()]
        return ", ".join(mappings)


def build_label_class_maps(config: dict) -> dict[str, LabelClassMap] | None:
    """Build the label class map of each label from the label_class_mapping option.

    Args:
        config: The configuration dictionary.

    Returns:
        A dict with the label class map of each label, with the label names as keys, or
        None if the label_class_mapping option is not in config["data"], is empty or is
        None (or "None" in any case).

    Raises:
        TypeError: If a label in the label_class_mapping option contains a string.
        ValueError: If a label in the label_class_mapping option contains an original
            class more than once.
    """
    mapping_config = config["data"].get("label_class_mapping")
    if not mapping_config or str(mapping_config).lower() == "none":
        return None
    return {
        label_name: LabelClassMap(config_classes)
        for label_name, config_classes in mapping_config.items()
    }
