"""Shared paths and experiment metadata."""
import json
import re
from pathlib import Path


def experiment_path(cfg, kind):
    name = cfg["experiment_name"]
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", name):
        raise ValueError("Use letters, numbers, underscores, or hyphens in experiment_name")
    return Path(cfg["paths"][kind]) / name


def weights_path(cfg, seed):
    return experiment_path(cfg, "weights") / f"seed_{seed}"


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # A replaced temporary file avoids half-written settings after interruption.
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False))
    temporary.replace(path)


def trace_path(cfg, name):
    path = Path(name)

    if path.suffix.lower() not in (".txt", ".csv"):
        path = Path(f"{name}_bins.csv")

    return Path(cfg["data"]["trace_directory"]) / path


def read_split(cfg):
    return json.loads(Path(cfg["data"]["split_file"]).read_text())
