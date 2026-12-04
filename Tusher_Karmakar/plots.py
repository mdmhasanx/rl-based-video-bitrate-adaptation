"""Training curves, test summaries, and selected-trace diagnostics."""

import json
import zipfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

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
    "2 Mbps": "#64748B",
    "16 Mbps": "#D55E00",
    "DQN": "#0072B2",
    "Current-capacity planning oracle": "#009E73",
}

LINESTYLES = {
    "2 Mbps": "-",
    "16 Mbps": "-",
    "DQN": "-",
    "Current-capacity planning oracle": "--",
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


def apply_plot_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "axes.titlesize": 12,
        "axes.titleweight": "semibold",
        "axes.labelsize": 11,
        "axes.labelcolor": "#334155",
        "axes.edgecolor": "#CBD5E1",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "text.color": "#172033",
        "xtick.color": "#475569",
        "ytick.color": "#475569",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "legend.fontsize": 9,
        "legend.framealpha": 0.95,
        "legend.edgecolor": "#E2E8F0",
        "legend.fancybox": True,
        "savefig.facecolor": "white",
    })


apply_plot_style()


def style_axes(axes):
    """Apply consistent styling and a legend to each subplot."""

    for ax in np.asarray(axes, dtype=object).ravel():
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#CBD5E1")
        ax.spines["bottom"].set_color("#CBD5E1")

        ax.set_axisbelow(True)
        ax.grid(False)
        ax.grid(
            axis="y",
            color="#E2E8F0",
            linewidth=0.7,
        )
        ax.tick_params(axis="both", length=0, pad=6)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.margins(x=0.015)

        handles, labels = ax.get_legend_handles_labels()

        if handles:
            unique = dict(zip(labels, handles))

            ax.legend(
                unique.values(),
                unique.keys(),
                loc="upper left",
                ncol=2,
                handlelength=2.8,
                columnspacing=1.2,
                borderpad=0.7,
            )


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
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    fig.savefig(
        path,
        dpi=cfg["plots"]["dpi"],
        bbox_inches="tight",
    )
    plt.show()


def controller_style(controller):
    return {
        "color": COLORS[controller],
        "linestyle": LINESTYLES[controller],
        "linewidth": 1.8,
        "label": NAMES[controller],
    }


def result_frame(result):
    """Accept current rows and older rows with additional diagnostics."""

    rows = result["rows"]

    return pd.DataFrame(
        [row[:len(COLUMNS)] for row in rows],
        columns=COLUMNS,
    )


def set_time_window(axes, time_window):
    if time_window is None:
        return

    start, end = time_window

    if start >= end:
        raise ValueError(
            "Time-window start must be smaller than its end."
        )

    for ax in np.asarray(axes, dtype=object).ravel():
        ax.set_xlim(start, end)


def read_training_history(folder):
    normalized_file = folder / "training_episode_history.json"
    episode_csv = folder / "training_episodes.csv"
    totals_file = folder / "training_rewards.json"

    if normalized_file.exists():
        return pd.DataFrame(
            json.loads(normalized_file.read_text())
        )

    if episode_csv.exists():
        return pd.read_csv(episode_csv)

    if totals_file.exists():
        rewards = json.loads(totals_file.read_text())
    else:
        rewards = []

        for name in ("last.zip", "best.zip"):
            checkpoint = folder / name

            if not checkpoint.exists():
                continue

            with zipfile.ZipFile(checkpoint) as archive:
                saved = json.loads(archive.read("data"))

            rewards = saved.get(
                "finalized_episode_rewards", []
            )

            if rewards:
                break

    return pd.DataFrame({
        "episode": range(1, len(rewards) + 1),
        "total_reward": rewards,
    })


def plot_training(cfg, seed=None, window=20):
    """Plot episode reward per decision when that history is available."""

    if window < 1:
        raise ValueError("window must be positive.")

    seed = cfg["seed"] if seed is None else seed
    frame = read_training_history(weights_path(cfg, seed))

    if frame.empty:
        print("No completed training episodes recorded.")
        return

    normalized = (
        "reward_per_decision" in frame.columns
        and frame["reward_per_decision"].notna().all()
    )

    column = (
        "reward_per_decision"
        if normalized
        else "total_reward"
    )

    ylabel = (
        "Training reward per decision"
        if normalized
        else "Total training episode reward"
    )

    if not normalized:
        print(
            "Episode lengths are unavailable for this history. "
            "Showing total episode rewards."
        )

    average = (
        frame[column]
        .rolling(window, min_periods=1)
        .mean()
    )

    fig, ax = plt.subplots(
        figsize=(11, 4),
        constrained_layout=True,
    )

    ax.plot(
        frame["episode"],
        frame[column],
        color=COLORS["DQN"],
        alpha=0.25,
        linewidth=0.9,
        label="Episode reward",
    )

    ax.plot(
        frame["episode"],
        average,
        color=COLORS["DQN"],
        linewidth=2.3,
        label=f"Trailing {window}-episode mean",
    )

    ax.set(
        xlabel="Completed training episode",
        ylabel=ylabel,
        title=f"Training · {cfg['experiment_name']} · seed {seed}",
    )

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
        if "reward_per_decision" in frame.columns
        else "mean_reward_per_decision"
    )

    fig, ax = plt.subplots(
        figsize=(10, 4),
        constrained_layout=True,
    )

    ax.plot(
        frame["steps"],
        frame[column],
        color=COLORS["DQN"],
        linewidth=2,
        marker="o",
        markersize=5,
        label="Greedy validation",
    )

    best_index = frame[column].idxmax()

    ax.scatter(
        [frame.loc[best_index, "steps"]],
        [frame.loc[best_index, column]],
        color="#D55E00",
        marker="*",
        s=140,
        zorder=5,
        label="Best validation checkpoint",
    )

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
    """Inspect the traces explicitly listed in evaluation.trace_names."""

    names = cfg["evaluation"].get("trace_names", [])

    if not names:
        print(
            "Set cfg['evaluation']['trace_names'] "
            "to inspect particular traces."
        )
        return

    fig, ax = plt.subplots(
        figsize=(12, 3.5),
        constrained_layout=True,
    )

    for name in names:
        trace = CapacityTrace.from_csv(
            trace_path(cfg, name)
        )

        times = (
            np.arange(len(trace.rates_bps) + 1)
            * trace.bin_seconds
        )
        rates = (
            np.r_[trace.rates_bps, trace.rates_bps[-1]]
            / 1e6
        )

        ax.step(
            times,
            rates,
            where="post",
            linewidth=1.5,
            label=Path(name).stem,
        )

    ax.set(
        xlabel="Time (s)",
        ylabel="Capacity (Mbps)",
        title="Capacity traces",
    )

    style_axes([ax])
    plt.show()


def plot_overview(results, cfg):
    """Compare all controllers using equal-weight test-trace averages."""

    details = results["details"].copy()

    # Support both versions of the evaluation table.
    if "miss_percent" not in details.columns:
        details["miss_percent"] = (
            details["miss_fraction"] * 100
        )

    metrics = [
        ("reward_per_decision", "Reward per decision ↑"),
        ("miss_percent", "Deadline misses (%) ↓"),
        ("dropped_frames", "Dropped frames per trace ↓"),
        ("mean_bitrate_mbps", "Mean bitrate (Mbps) ↑"),
        ("switches_per_second", "Switches per second ↓"),
    ]

    per_trace = details.groupby(
        ["controller", "trace"]
    )[[column for column, _ in metrics]].mean()

    controllers = [
        name
        for name in CONTROLLERS
        if name in details["controller"].unique()
    ]

    fig, axes = plt.subplots(
        2,
        3,
        figsize=(15, 8),
        constrained_layout=True,
    )

    rng = np.random.default_rng(0)

    for ax, (column, title) in zip(
        axes.ravel(), metrics
    ):
        for index, controller in enumerate(controllers):
            values = (
                per_trace.loc[controller, column]
                .to_numpy()
            )

            ax.bar(
                index,
                values.mean(),
                color=COLORS[controller],
                alpha=0.6,
                width=0.65,
            )

            jitter = rng.uniform(
                -0.15, 0.15, len(values)
            )

            ax.scatter(
                index + jitter,
                values,
                color=COLORS[controller],
                s=18,
                alpha=0.5,
                zorder=3,
            )

        ax.set_xticks(
            range(len(controllers)),
            [
                NAMES[name].replace(" ", "\n", 1)
                for name in controllers
            ],
        )
        ax.set_title(title, loc="left")

    axes.ravel()[-1].set_visible(False)
    style_axes(axes.ravel()[:5])

    # Every overview panel explains its bars and points.
    legend_handles = [
        Line2D(
            [0], [0],
            color="#64748B",
            linewidth=7,
            alpha=0.6,
            label="Mean across test traces",
        ),
        Line2D(
            [0], [0],
            color="#64748B",
            marker="o",
            linestyle="None",
            markersize=5,
            label="Individual trace",
        ),
    ]

    for ax in axes.ravel()[:5]:
        ax.legend(
            handles=legend_handles,
            loc="best",
            fontsize=8,
        )

    fig.suptitle("Performance across all test traces")

    output = Path(results["output"]) / "figures"

    save_figure(
        fig,
        output / "test_overview.png",
        cfg,
    )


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


def plot_adaptation(
    selected,
    trace,
    dt,
    bitrate_levels,
    time_window,
):
    controllers = [
        name for name in CONTROLLERS
        if name in selected
    ]

    fig, axes = plt.subplots(
        len(controllers),
        1,
        figsize=(12, 2.5 * len(controllers)),
        sharex=True,
        squeeze=False,
        constrained_layout=True,
    )

    times = (
        np.arange(len(trace.rates_bps) + 1)
        * trace.bin_seconds
    )
    capacity = (
        np.r_[trace.rates_bps, trace.rates_bps[-1]]
        / 1e6
    )

    maximum = max(
        float(capacity.max()),
        max(bitrate_levels),
    )

    for ax, controller in zip(
        axes.ravel(), controllers
    ):
        frame = result_frame(selected[controller])
        actions = frame[frame["bitrate_mbps"].notna()]

        action_times = np.r_[
            actions["seconds"].to_numpy() - dt,
            actions["seconds"].iloc[-1],
        ]
        action_rates = np.r_[
            actions["bitrate_mbps"].to_numpy(),
            actions["bitrate_mbps"].iloc[-1],
        ]

        ax.step(
            times,
            capacity,
            where="post",
            color="#94A3B8",
            linewidth=1.2,
            linestyle="--",
            label="Capacity",
        )

        ax.step(
            action_times,
            action_rates,
            where="post",
            color=COLORS[controller],
            linestyle=LINESTYLES[controller],
            linewidth=2,
            label="Selected bitrate",
        )

        ax.set_title(
            NAMES[controller],
            loc="left",
        )
        ax.set_ylabel("Mbps")
        ax.set_ylim(0, maximum * 1.18)

    axes.ravel()[-1].set_xlabel("Time (s)")

    style_axes(axes)
    set_time_window(axes, time_window)

    fig.suptitle(
        f"Bitrate adaptation · {trace.name}"
    )

    return fig


def plot_delivery(selected, time_window):
    fig, axes = plt.subplots(
        4,
        1,
        figsize=(12, 10),
        sharex=True,
        constrained_layout=True,
    )

    metrics = [
        (
            "peak_backlog_mbit",
            "Peak backlog (Mbit)",
            "Peak queue within each decision interval",
        ),
        (
            "boundary_backlog_mbit",
            "End backlog (Mbit)",
            "Queue at the end of each decision interval",
        ),
        (
            "miss_fraction",
            "Deadline misses (%)",
            "Deadline-miss percentage",
        ),
        (
            "cumulative_drops",
            "Dropped frames",
            "Cumulative expired frames",
        ),
    ]

    for controller in CONTROLLERS:
        if controller not in selected:
            continue

        frame = result_frame(selected[controller])

        for ax, (column, _, _) in zip(
            axes, metrics
        ):
            values = frame[column]

            if column == "miss_fraction":
                values = values * 100

            ax.plot(
                frame["seconds"],
                values,
                **controller_style(controller),
            )

    for ax, (_, ylabel, title) in zip(
        axes, metrics
    ):
        ax.set_ylabel(ylabel)
        ax.set_title(title, loc="left")

        # Leave headroom for the legend.
        ax.set_ylim(bottom=0)
        ax.margins(y=0.15)

    axes[-1].set_xlabel("Time (s)")

    style_axes(axes)
    set_time_window(axes, time_window)

    fig.suptitle("Queue and delivery")

    return fig


def plot_reward_switching(
    selected,
    dt,
    time_window,
):
    fig, axes = plt.subplots(
        3,
        1,
        figsize=(12, 9),
        sharex=True,
        constrained_layout=True,
    )

    controllers = [
        name for name in CONTROLLERS
        if name in selected
    ]

    has_action_rewards = all(
        bool(selected[name].get("action_rewards"))
        for name in controllers
    )

    for controller in controllers:
        result = selected[controller]
        frame = result_frame(result)
        style = controller_style(controller)

        if has_action_rewards:
            rewards = pd.DataFrame(
                result["action_rewards"]
            ).sort_values("decision_id")

            if "decision_time" not in rewards.columns:
                rewards["decision_time"] = (
                    rewards["decision_id"] * dt
                )

            axes[0].plot(
                rewards["decision_time"],
                rewards["reward"],
                **style,
            )

            axes[1].plot(
                rewards["decision_time"],
                rewards["reward"].cumsum(),
                **style,
            )

        else:
            # Older evaluation files only store reward-finalization totals.
            increments = (
                frame["cumulative_reward"]
                .diff()
                .fillna(frame["cumulative_reward"].iloc[0])
            )

            axes[0].plot(
                frame["seconds"],
                increments,
                **style,
            )

            axes[1].plot(
                frame["seconds"],
                frame["cumulative_reward"],
                **style,
            )

        actions = frame[frame["bitrate_mbps"].notna()]

        switches = np.r_[
            0,
            np.cumsum(
                np.diff(
                    actions["bitrate_mbps"].to_numpy()
                ) != 0
            ),
        ]

        axes[2].step(
            actions["seconds"].to_numpy() - dt,
            switches,
            where="post",
            **style,
        )

    if has_action_rewards:
        axes[0].set_title(
            "Reward attributed to each bitrate decision",
            loc="left",
        )
        axes[0].set_ylabel("Action reward")

        axes[1].set_title(
            "Cumulative reward ordered by decision time",
            loc="left",
        )
        axes[1].set_ylabel("Cumulative reward")

    else:
        axes[0].set_title(
            "Reward finalized between consecutive observations",
            loc="left",
        )
        axes[0].set_ylabel("Finalized reward")

        axes[1].set_title(
            "Cumulative reward available to the sender",
            loc="left",
        )
        axes[1].set_ylabel("Cumulative reward")

        print(
            "Using reward-finalization times because these saved "
            "results do not contain action-attributed rewards."
        )

    axes[2].set_title(
        "Cumulative bitrate changes",
        loc="left",
    )
    axes[2].set_ylabel("Switches")
    axes[2].set_ylim(bottom=0)
    axes[2].set_xlabel("Time (s)")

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
    """Draw three figures using saved evaluation results."""

    selected = select_trace(
        results,
        trace_name,
        frame_seed,
    )

    root = Path(
        cfg["data"].get("root")
        or cfg["data"]["trace_directory"]
    )

    trace = CapacityTrace.from_csv(
        root / trace_name
    )

    dt = cfg["environment"]["decision_seconds"]
    bitrate_levels = cfg["environment"]["bitrates_mbps"]

    suffix = (
        "full"
        if time_window is None
        else f"{time_window[0]:g}-{time_window[1]:g}s"
    )

    output = (
        Path(results["output"])
        / "figures"
        / f"{Path(trace_name).stem}-frames{frame_seed}"
    )
    output.mkdir(parents=True, exist_ok=True)

    fig = plot_adaptation(
        selected,
        trace,
        dt,
        bitrate_levels,
        time_window,
    )
    save_figure(
        fig,
        output / f"adaptation_{suffix}.png",
        cfg,
    )

    fig = plot_delivery(
        selected,
        time_window,
    )
    save_figure(
        fig,
        output / f"delivery_{suffix}.png",
        cfg,
    )

    fig = plot_reward_switching(
        selected,
        dt,
        time_window,
    )
    save_figure(
        fig,
        output / f"reward_switching_{suffix}.png",
        cfg,
    )


def plot_results(
    results,
    cfg,
    trace_name=None,
    frame_seed=5280,
    time_window=None,
):
    """Show the overview or detailed plots for one trace."""

    if trace_name is None:
        return plot_overview(results, cfg)

    return plot_trace(
        results,
        cfg,
        trace_name=trace_name,
        frame_seed=frame_seed,
        time_window=time_window,
    )