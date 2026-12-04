"""Prepare training, validation, and test file lists."""

import csv
import json
from pathlib import Path

import numpy as np


def find_traces(folder):
    return sorted(
        list(folder.glob("*.txt"))
        + list(folder.glob("*_bins.csv"))
    )


def prepare_data(cfg):
    settings = cfg["data"]
    root = Path(settings["root"])

    long_traces = find_traces(
        root / settings["training_folder"]
    )
    test_traces = find_traces(
        root / settings["test_folder"]
    )

    if len(long_traces) < 2 or not test_traces:
        raise ValueError("Check the training and test folders.")

    fraction = settings["validation_fraction"]
    if not 0 < fraction < 1:
        raise ValueError("validation_fraction must be between 0 and 1.")

    rng = np.random.default_rng(settings["split_seed"])
    order = rng.permutation(len(long_traces))

    validation_count = max(
        1, round(len(long_traces) * fraction)
    )

    if validation_count >= len(long_traces):
        raise ValueError("No training traces would remain.")

    validation = sorted(
        long_traces[index]
        for index in order[:validation_count]
    )
    training = sorted(
        long_traces[index]
        for index in order[validation_count:]
    )

    def relative_names(paths):
        return [
            str(path.relative_to(root))
            for path in paths
        ]

    split = {
        "train": relative_names(training),
        "validation": relative_names(validation),
        "comparison": relative_names(test_traces),
    }

    split_directory = root / "splits"
    split_directory.mkdir(exist_ok=True)

    split_path = split_directory / (
        f"long_val{fraction:g}_seed{settings['split_seed']}.json"
    )
    split_path.write_text(json.dumps(split, indent=2))

    settings["trace_directory"] = str(root)
    settings["split_file"] = str(split_path)
    settings["validation_names"] = split["validation"]
    settings.setdefault(
        "validation_frame_seeds", [9100, 9101, 9102]
    )

    print("Training traces:", len(training))
    print("Validation traces:", len(validation))
    print("Test traces:", len(test_traces))

    return split
