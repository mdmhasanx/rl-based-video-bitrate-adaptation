"""Evaluate all controllers across the complete test folder."""

import hashlib
from pathlib import Path

import pandas as pd
import torch
from tqdm.auto import tqdm

from data import find_traces
from rollout import run_episode
from utils import experiment_path, load_trace, save_json


def find_test_traces(cfg):
    root = Path(cfg["data"]["root"])
    folder = root / cfg["data"]["test_folder"]

    paths = find_traces(folder)

    if not paths:
        raise FileNotFoundError(
            f"No TXT or capacity CSV traces found in {folder}"
        )

    return root, paths


def summarize_episode(result, trace, controller, cfg):
    metrics = result["metrics"]

    decisions = round(
        trace.duration / cfg["environment"]["decision_seconds"]
    )
    duration = decisions * cfg["environment"]["decision_seconds"]

    return {
        "controller": controller,
        "trace": trace.name,
        "total_reward": result["total_reward"],
        "reward_per_decision": result["total_reward"] / decisions,
        "miss_percent": (
            100 * metrics["expired"] / metrics["frames"]
        ),
        "late_radio_percent": (
            100 * metrics["late_radio_delay"] / metrics["frames"]
        ),
        "lost_radio_percent": (
            100 * metrics["lost_radio"] / metrics["frames"]
        ),
        "dropped_frames": metrics["expired"],
        "mean_bitrate_mbps": metrics["mean_selected_bitrate_mbps"],
        "switches_per_second": metrics["bitrate_switches"] / duration,
    }


def make_summary(details, controllers):
    metrics = [
        "reward_per_decision",
        "miss_percent",
        "late_radio_percent",
        "lost_radio_percent",
        "dropped_frames",
        "mean_bitrate_mbps",
        "switches_per_second",
    ]

    # Average repeats within each trace, then weight traces equally.
    per_trace = (
        details.groupby(["controller", "trace"])[metrics]
        .mean()
    )

    summary = (
        per_trace.groupby("controller")[metrics]
        .mean()
        .reindex(controllers)
    )

    summary.index.name = "Controller"
    summary = summary.rename(
        index={
            "2 Mbps": "Fixed 2 Mbps",
            "16 Mbps": "Fixed 16 Mbps",
            "Current-capacity planning oracle": "Capacity-aware oracle",
        },
        columns={
            "reward_per_decision": "Reward/decision",
            "miss_percent": "Deadline misses (%)",
            "late_radio_percent": "Late, radio delay (%)",
            "lost_radio_percent": "Lost, radio loss (%)",
            "dropped_frames": "Dropped frames/trace",
            "mean_bitrate_mbps": "Mean bitrate (Mbps)",
            "switches_per_second": "Switches/s",
        },
    )

    return summary


def evaluate(model, cfg):
    torch.set_num_threads(cfg["torch_threads"])

    root, paths = find_test_traces(cfg)

    # Also supplies the root expected by existing plotting helpers.
    cfg["data"]["trace_directory"] = str(root)

    controllers = cfg["evaluation"]["controllers"]
    frame_seeds = cfg["evaluation"]["frame_seeds"]

    if not frame_seeds:
        raise ValueError("At least one evaluation frame seed is required.")

    output = (
        experiment_path(cfg, "results")
        / f"seed_{model.project_seed}"
    )
    output.mkdir(parents=True, exist_ok=True)

    print(
        f"Evaluating {len(paths)} test traces × "
        f"{len(controllers)} controllers × "
        f"{len(frame_seeds)} frame seed(s)"
    )
    print("Results are replaced on rerun:", output.resolve())

    save_json(output / "settings.json", cfg)

    checkpoint = Path(model.project_checkpoint)
    save_json(
        output / "checkpoint.json",
        {
            "path": str(checkpoint),
            "sha256": hashlib.sha256(
                checkpoint.read_bytes()
            ).hexdigest(),
        },
    )

    rows = []
    episodes = []

    total = len(paths) * len(controllers) * len(frame_seeds)

    with tqdm(total=total, desc="Evaluating episodes") as progress:
        for path in paths:
            trace = load_trace(cfg, path)
            relative_name = str(path.relative_to(root))

            for frame_seed in frame_seeds:
                for controller in controllers:
                    result = run_episode(
                        trace,
                        controller,
                        cfg,
                        frame_seed,
                        model if controller == "DQN" else None,
                    )

                    row = summarize_episode(
                        result, trace, controller, cfg
                    )
                    row["trace"] = relative_name
                    row["frame_seed"] = frame_seed
                    rows.append(row)

                    episodes.append(
                        {
                            "trace": relative_name,
                            "frame_seed": frame_seed,
                            "controller": controller,
                            "result": result,
                        }
                    )

                    progress.update(1)

    details = pd.DataFrame(rows)
    summary = make_summary(details, controllers)

    details.to_csv(output / "per_trace_results.csv", index=False)
    summary.to_csv(output / "summary.csv")
    save_json(output / "episodes.json", episodes)

    return {
        "summary": summary,
        "details": details,
        "episodes": episodes,
        "output": output,
    }