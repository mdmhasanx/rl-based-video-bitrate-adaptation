"""Replay one real-video trace with fixed 2 Mbps, fixed 16 Mbps, and DQN."""

import argparse
import csv
import json
import os
from pathlib import Path
from statistics import mean
import subprocess
import sys
import tempfile

from testbed.link_emulator import load_capacity


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "traces_sampled_capacity_every_100ms"
VIDEO = ROOT / "capture4k_30fps_Aug_07_2026.mkv"
CHECKPOINT = ROOT / "weights" / "tusher" / "sensitivity_v1_switching_03" / "seed_1" / "best.zip"
CONTROLLERS = (("fixed2000", "Fixed 2 Mbps"), ("fixed16000", "Fixed 16 Mbps"), ("dqn", "DQN"))
METRICS = ("Controller", "Luma SSIM", "Frame deadline misses (%)", "Reward/decision")


def comparison_row(folder, tag, label, duration, bin_seconds):
    with (folder / f"emu_{tag}.csv").open(newline="") as file:
        intervals = list(csv.DictReader(file))
    if not intervals:
        raise ValueError(f"{label} produced no link data.")
    start = float(intervals[0]["wall_time"])
    elapsed = float(intervals[-1]["wall_time"]) - start
    if elapsed + bin_seconds + 0.002 < duration:
        raise ValueError(f"{label} ended after {elapsed:.2f} s of the {duration:g} s replay.")
    tx = folder / f"tx_{tag}"
    with tx.with_suffix(".quality.csv").open(newline="") as file:
        scores = [
            float(row["ssim"]) for row in csv.DictReader(file)
            if 0 <= float(row["wall_time"]) - start < duration
        ]
    if not scores:
        raise ValueError(f"{label} produced no luma SSIM samples.")
    summary = json.loads(tx.with_suffix(".summary.json").read_text())
    return (
        label,
        mean(scores),
        summary["Deadline misses (%)"],
        summary["Reward/decision"],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", default="lg100_01", help="Trace name, without .txt")
    parser.add_argument("--video", type=Path, default=VIDEO, help="Path to the source clip")
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT, help="DQN checkpoint ZIP")
    parser.add_argument("--duration", type=float, help="Shorten the replay for a quick check")
    args = parser.parse_args()
    if Path(args.trace).name != args.trace:
        parser.error("--trace must be a trace name without a directory")

    trace = DATA / "demo" / f"{args.trace}.txt"
    if not trace.is_file():
        trace = DATA / "test" / f"{args.trace}.txt"
    checkpoint = args.checkpoint.resolve()
    for path in (trace, args.video, checkpoint, checkpoint.with_name("settings.json")):
        if not path.is_file():
            parser.error(f"Missing required file: {path}")

    _, bin_seconds, capacity = load_capacity(trace, 1.0)
    full_duration = round(len(capacity) * bin_seconds, 6)
    duration = full_duration if args.duration is None else args.duration
    if not 0 < duration <= full_duration:
        parser.error(f"--duration must be positive and at most {full_duration:g} seconds")

    output_root = ROOT / "testbed_runs"
    output_root.mkdir(exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix=f"comparison_{args.trace}.", dir=output_root))
    launcher = ROOT / "run_testbed.sh"
    env = {
        **os.environ,
        "PYTHON": sys.executable,
        "MODEL": str(checkpoint),
        "DURATION": str(duration),
        "DISPLAY_VIDEO": "0",
        "MONITOR": "0",
        "RADIO_DELAY_LOSS": "0",
        "FULL_TRACE_REPLAY": "1",
        "OUT": str(folder),
    }
    print(f"Replaying {args.trace} for {duration:g} s per controller. Logs: {folder}", flush=True)
    rows = []
    for mode, label in CONTROLLERS:
        print(f"Running {label}...", flush=True)
        subprocess.run(
            ["bash", str(launcher), args.trace, mode, str(args.video.resolve())],
            env=env,
            check=True,
        )
        rows.append(comparison_row(folder, f"{mode}_{args.trace}", label, duration, bin_seconds))

    with (folder / "comparison.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(METRICS)
        writer.writerows(rows)
    print()
    print("| " + " | ".join(METRICS) + " |")
    print("| --- | ---: | ---: | ---: |")
    for label, ssim, misses, reward in rows:
        print(f"| {label} | {ssim:.3f} | {misses:.2f}% | {reward:.3f} |")


if __name__ == "__main__":
    main()
