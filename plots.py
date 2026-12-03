"""Training curves, all-test overview, and selected-trace diagnostics."""

import json
import zipfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from simulator import CapacityTrace
from utils import experiment_path, trace_path, weights_path


CONTROLLERS = [
    "2 Mbps",
    "16 Mbps",
    "DQN",
    "Current-capacity planning oracle",
]

NAMES = {
    "2 Mbps": "Fixed 2 Mbps",
    "16 Mbps": "Fixed 16 Mbps",
    "DQN": "DQN",
    "Current-capacity planning oracle": "Capacity aware Oracle",
}

COLORS = {
    "2 Mbps": "#64748b",
    "16 Mbps": "#dc2626",
    "DQN": "#2563eb",
    "Current-capacity planning oracle": "#059669",
}

COLUMNS = [
    "seconds",
    "boundary_backlog_mbit",
    "cumulative_drops",
    "cumulative_reward",
    "peak_backlog_mbit",
    "max_oldest_age_ms",
    "interval_drops",
    "bitrate_mbps",
    "boundary_oldest_age_ms",
    "mean_backlog_mbit",
    "miss_fraction",
]


def figure_directory(cfg, seed=None):
    seed = cfg["seed"] if seed is None else seed
    folder = (
        experiment_path(cfg, "results")
        / f"seed_{seed}"
        / "figures"
    )
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def save_figure(fig, path, cfg):
    fig.savefig(
        path,
        dpi=cfg["plots"]["dpi"],
        bbox_inches="tight",
    )
    plt.show()


def style_axes(axes):
    for ax in np.asarray(axes).ravel():
        ax.grid(alpha=0.2)


def plot_training(cfg, seed=None, window=20):
    """Plot training reward per decision when episode lengths exist."""

    if window < 1:
        raise ValueError("window must be positive")

    seed = cfg["seed"] if seed is None else seed
    folder = weights_path(cfg, seed)

    normalized_file = folder / "training_episode_history.json"
    episode_csv = folder / "training_episodes.csv"
    totals_file = folder / "training_rewards.json"

    if normalized_file.exists():
        frame = pd.DataFrame(
            json.loads(normalized_file.read_text())
        )
    elif episode_csv.exists():
        frame = pd.read_csv(episode_csv)
    elif totals_file.exists():
        rewards = json.loads(totals_file.read_text())
        frame = pd.DataFrame({
            "episode": range(1, len(rewards) + 1),
            "total_reward": rewards,
        })
    else:
        rewards = []
        for name in ("last.zip", "best.zip"):
            checkpoint = folder / name
            if checkpoint.exists():
                with zipfile.ZipFile(checkpoint) as archive:
                    saved = json.loads(archive.read("data"))
                rewards = saved.get("finalized_episode_rewards", [])
                if rewards:
                    break

        frame = pd.DataFrame({
            "episode": range(1, len(rewards) + 1),
            "total_reward": rewards,
        })

    if frame.empty:
        print("No completed training episodes recorded.")
        return

    has_normalized = (
        "reward_per_decision" in frame
        and frame["reward_per_decision"].notna().all()
    )

    column = (
        "reward_per_decision"
        if has_normalized
        else "total_reward"
    )
    ylabel = (
        "Training reward per decision"
        if has_normalized
        else "Total training episode reward"
    )

    if not has_normalized:
        print(
            "This history lacks episode lengths. "
            "Displaying total episode rewards."
        )

    average = frame[column].rolling(
        window, min_periods=1
    ).mean()

    fig, ax = plt.subplots(
        figsize=(11, 4),
        constrained_layout=True,
    )
    ax.plot(
        frame["episode"],
        frame[column],
        alpha=0.3,
        linewidth=0.8,
        label="Episode reward",
    )
    ax.plot(
        frame["episode"],
        average,
        linewidth=2,
        label=f"Trailing {window}-episode mean",
    )
    ax.set(
        xlabel="Completed training episode",
        ylabel=ylabel,
        title=f"Training · {cfg['experiment_name']} · seed {seed}",
    )
    ax.legend()
    style_axes([ax])

    save_figure(
        fig,
        figure_directory(cfg, seed) / "training_reward.png",
        cfg,
    )
    return frame


def plot_validation(cfg, seed=None):
    seed = cfg["seed"] if seed is None else seed
    path = weights_path(cfg, seed) / "validation.json"

    if not path.exists():
        print(f"No validation history found: {path}")
        return

    frame = pd.DataFrame(json.loads(path.read_text()))

    if frame.empty:
        print("No validation evaluations recorded.")
        return

    column = (
        "reward_per_decision"
        if "reward_per_decision" in frame
        else "mean_reward_per_decision"
    )

    fig, ax = plt.subplots(
        figsize=(10, 4),
        constrained_layout=True,
    )
    ax.plot(frame["steps"], frame[column], marker="o")
    ax.set(
        xlabel="Training decisions",
        ylabel="Validation reward per decision",
        title=f"Validation · {cfg['experiment_name']} · seed {seed}",
    )
    style_axes([ax])

    save_figure(
        fig,
        figure_directory(cfg, seed) / "validation_reward.png",
        cfg,
    )
    return frame


def plot_capacity(cfg):
    """Optional inspection of explicitly selected traces."""

    names = cfg["evaluation"].get("trace_names", [])

    if not names:
        print("Set evaluation.trace_names to inspect particular traces.")
        return

    fig, ax = plt.subplots(
        figsize=(12, 3),
        constrained_layout=True,
    )

    for name in names:
        trace = CapacityTrace.from_csv(trace_path(cfg, name))
        times = (
            np.arange(len(trace.rates_bps) + 1)
            * trace.bin_seconds
        )
        rates = np.r_[trace.rates_bps, trace.rates_bps[-1]] / 1e6
        ax.step(times, rates, where="post", label=name)

    ax.set(xlabel="Time (s)", ylabel="Capacity (Mbps)")
    ax.legend()
    style_axes([ax])
    plt.show()


def plot_overview(results, cfg):
    """Equal-trace averages with individual trace results shown as points."""

    details = results["details"]

    metrics = [
        ("reward_per_decision", "Reward per decision ↑"),
        ("miss_percent", "Deadline misses (%) ↓"),
        ("dropped_frames", "Dropped frames per trace ↓"),
        ("mean_bitrate_mbps", "Mean bitrate (Mbps) ↑"),
        ("switches_per_second", "Switches per second ↓"),
    ]

    # Average any repeated frame seeds within each trace first.
    per_trace = details.groupby(
        ["controller", "trace"]
    )[[column for column, _ in metrics]].mean()

    controllers = [
        name
        for name in CONTROLLERS
        if name in details["controller"].unique()
    ]

    fig, axes = plt.subplots(
        2, 3,
        figsize=(15, 8),
        constrained_layout=True,
    )

    labels = [
        NAMES[name].replace(" ", "\n", 1)
        for name in controllers
    ]
    rng = np.random.default_rng(0)

    for ax, (column, title) in zip(axes.ravel(), metrics):
        for index, controller in enumerate(controllers):
            values = per_trace.loc[controller, column].to_numpy()

            ax.bar(
                index,
                values.mean(),
                color=COLORS[controller],
                alpha=0.55,
                width=0.65,
            )
            jitter = rng.uniform(-0.15, 0.15, len(values))
            ax.scatter(
                index + jitter,
                values,
                color=COLORS[controller],
                s=15,
                alpha=0.45,
            )

        ax.set_xticks(range(len(controllers)), labels)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)

    axes.ravel()[-1].set_visible(False)
    fig.suptitle(
        "All test traces · bars show means, points show individual traces"
    )

    output = Path(results["output"]) / "figures"
    output.mkdir(parents=True, exist_ok=True)
    save_figure(fig, output / "test_overview.png", cfg)


def select_trace(results, trace_name, frame_seed):
    episodes = [
        episode
        for episode in results["episodes"]
        if episode["trace"] == trace_name
        and episode["frame_seed"] == frame_seed
    ]

    if not episodes:
        available = sorted({
            episode["trace"]
            for episode in results["episodes"]
        })
        raise ValueError(
            f"No results for {trace_name}, seed {frame_seed}. "
            f"Available traces: {available}"
        )

    return {
        episode["controller"]: episode["result"]
        for episode in episodes
    }


def set_time_window(axes, time_window):
    if time_window is None:
        return

    start, end = time_window
    if start >= end:
        raise ValueError("Time-window start must be smaller than end.")

    for ax in np.asarray(axes).ravel():
        ax.set_xlim(start, end)


def plot_adaptation(selected, trace, time_window):
    controllers = [
        name for name in CONTROLLERS if name in selected
    ]
    fig, axes = plt.subplots(
        len(controllers), 1,
        figsize=(12, 2.5 * len(controllers)),
        sharex=True,
        squeeze=False,
        constrained_layout=True,
    )

    capacity_times = (
        np.arange(len(trace.rates_bps) + 1)
        * trace.bin_seconds
    )
    capacity = np.r_[trace.rates_bps, trace.rates_bps[-1]] / 1e6

    for ax, controller in zip(axes.ravel(), controllers):
        frame = pd.DataFrame(
            selected[controller]["rows"],
            columns=COLUMNS,
        )
        actions = frame[frame["bitrate_mbps"].notna()]

        # Interval diagnostics store the interval-ending timestamp.
        action_times = np.r_[
            actions["seconds"].to_numpy() - selected["_dt"],
            actions["seconds"].iloc[-1],
        ]
        rates = np.r_[
            actions["bitrate_mbps"],
            actions["bitrate_mbps"].iloc[-1],
        ]

        ax.step(
            capacity_times, capacity,
            where="post", color="gray",
            linestyle="--", label="Capacity",
        )
        ax.step(
            action_times, rates,
            where="post", color=COLORS[controller],
            label="Selected bitrate",
        )
        ax.set_title(NAMES[controller], loc="left")
        ax.set_ylabel("Mbps")

    axes.ravel()[0].legend(loc="upper right")
    axes.ravel()[-1].set_xlabel("Time (s)")
    style_axes(axes)
    set_time_window(axes, time_window)
    fig.suptitle("Bitrate adaptation")
    return fig


def plot_delivery(selected, time_window):
    fig, axes = plt.subplots(
        4, 1,
        figsize=(12, 10),
        sharex=True,
        constrained_layout=True,
    )

    columns = [
        "peak_backlog_mbit",
        "boundary_backlog_mbit",
        "miss_fraction",
        "cumulative_drops",
    ]
    labels = [
        "Peak backlog (Mbit)",
        "Interval-end backlog (Mbit)",
        "Deadline misses (%)",
        "Cumulative dropped frames",
    ]

    for controller in CONTROLLERS:
        if controller not in selected:
            continue

        frame = pd.DataFrame(
            selected[controller]["rows"],
            columns=COLUMNS,
        )

        for ax, column in zip(axes, columns):
            values = frame[column]
            if column == "miss_fraction":
                values = values * 100

            ax.plot(
                frame["seconds"],
                values,
                color=COLORS[controller],
                label=NAMES[controller],
                linewidth=1,
            )

    for ax, label in zip(axes, labels):
        ax.set_ylabel(label)

    axes[0].legend(ncol=2)
    axes[-1].set_xlabel("Time (s)")
    style_axes(axes)
    set_time_window(axes, time_window)
    fig.suptitle("Queue and delivery")
    return fig


def plot_reward_switching(selected, time_window):
    fig, axes = plt.subplots(
        3, 1,
        figsize=(12, 9),
        sharex=True,
        constrained_layout=True,
    )

    for controller in CONTROLLERS:
        if controller not in selected:
            continue

        result = selected[controller]
        records = result.get("action_rewards")

        if records is None:
            raise ValueError(
                "Action rewards are missing. Update rollout.py "
                "and rerun evaluation. Retraining is unnecessary."
            )

        rewards = pd.DataFrame(records).sort_values("decision_id")
        color = COLORS[controller]
        label = NAMES[controller]

        axes[0].plot(
            rewards["decision_time"],
            rewards["reward"],
            color=color,
            label=label,
            linewidth=0.9,
        )
        axes[1].plot(
            rewards["decision_time"],
            rewards["reward"].cumsum(),
            color=color,
            label=label,
        )

        frame = pd.DataFrame(result["rows"], columns=COLUMNS)
        actions = frame[frame["bitrate_mbps"].notna()]
        switches = np.r_[
            0,
            np.cumsum(
                np.diff(actions["bitrate_mbps"].to_numpy()) != 0
            ),
        ]

        axes[2].step(
            actions["seconds"] - selected["_dt"],
            switches,
            where="post",
            color=color,
            label=label,
        )

    axes[0].set_ylabel("Action reward")
    axes[1].set_ylabel("Cumulative action reward")
    axes[2].set_ylabel("Cumulative switches")
    axes[2].set_xlabel("Decision time (s)")
    axes[0].legend(ncol=2)

    style_axes(axes)
    set_time_window(axes, time_window)
    fig.suptitle("Reward and switching")
    return fig


def plot_trace(
    results,
    cfg,
    trace_name,
    frame_seed=5280,
    time_window=None,
):
    """Plot one evaluated trace without rerunning the simulation."""

    selected = select_trace(results, trace_name, frame_seed)

    root = Path(
        cfg["data"].get("root")
        or cfg["data"]["trace_directory"]
    )
    trace = CapacityTrace.from_csv(root / trace_name)

    selected["_dt"] = cfg["environment"]["decision_seconds"]

    # Check before creating figures.
    if any(
        "action_rewards" not in selected[name]
        for name in CONTROLLERS
        if name in selected
    ):
        raise ValueError(
            "Update rollout.py and rerun evaluation "
            "to collect action-attributed rewards."
        )

    suffix = (
        "full"
        if time_window is None
        else f"{time_window[0]:g}-{time_window[1]:g}s"
    )
    folder = (
        Path(results["output"])
        / "figures"
        / f"{Path(trace_name).stem}-frames{frame_seed}"
    )
    folder.mkdir(parents=True, exist_ok=True)

    fig = plot_adaptation(selected, trace, time_window)
    save_figure(fig, folder / f"adaptation_{suffix}.png", cfg)

    fig = plot_delivery(selected, time_window)
    save_figure(fig, folder / f"delivery_{suffix}.png", cfg)

    fig = plot_reward_switching(selected, time_window)
    save_figure(fig, folder / f"reward_switching_{suffix}.png", cfg)


def plot_results(
    results,
    cfg,
    trace_name=None,
    frame_seed=5280,
    time_window=None,
):
    """Compatibility wrapper. Default to the all-test overview."""

    if trace_name is None:
        return plot_overview(results, cfg)

    return plot_trace(
        results,
        cfg,
        trace_name,
        frame_seed,
        time_window,
    )