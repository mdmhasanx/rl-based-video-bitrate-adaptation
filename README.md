# RL Based Video Bitrate Adaptation

A Deep Q-Network (DQN) selects the encoder bitrate for live video over a time-varying wireless link. Every 100 ms it uses sender queue measurements and receiver feedback to balance video bitrate, on-time delivery, and switching. Link capacity is visible to the dashboard and the capacity-aware oracle.

This repository includes a trace-driven simulator, saved checkpoints, and a local GStreamer demo that plays the source and received video side by side.

## Quick start

Open a Bash terminal in the repository root on macOS or Linux. On Windows, use WSL 2 and open the folder in a VS Code WSL window. Install Conda or Miniforge, then run:

```bash
conda env create --prefix ./.venv -f environment.yml
```

**Evaluate a saved model.** Open [main.ipynb](main.ipynb) in VS Code and select `.venv/bin/python` as the kernel. Run the notebook with `TRAIN_FROM_SCRATCH = False`. It loads the seven-action checkpoint by default and evaluates it on all 34 held-out traces. The notebook also includes the saved four-action sensitivity and state-ablation results.

**Run the live demo.** Download `capture4k_30fps_Aug_07_2026.mkv` from [Google Drive](https://drive.google.com/file/d/13SlQmWVXipQy3nNZE1hTsbCKM48uxqLQ/view?usp=sharing) and place it in the repository root. The notebook can run without the clip.

```bash
bash start_monitor.sh
```

Open [localhost:8050](http://localhost:8050/). In VS Code, **Tasks: Run Task → Start V4 video monitor** starts the same server. Stop the server with **Ctrl+C**. If port 8050 is already in use, stop the earlier monitor before starting this one.

## What to try in the demo

Choose **20 s comparison baseline** and run **Fixed 2 Mbps**, **Fixed 16 Mbps**, and a **DQN** on the same trace. The trace starts high, drops after 5 seconds, partially recovers after 10 seconds, and rises again after 15 seconds. The [trace notes](data/traces_sampled_capacity_every_100ms/demo/README.md) list the measured source excerpts.

Use **Raw values** to see the DQN’s bitrate steps or **1 s mean** to see the trend. The replay controls move the video and charts together. The dashboard reports:

| Metric | Meaning |
| --- | --- |
| Encoder target | Bitrate requested from x264. Compressed frame sizes vary, so measured received bitrate can differ. |
| On-time FPS | Complete frames that arrived within 100 ms of their first RTP packet send. The decoder can still display late frames. |
| SSIM | Luminance similarity between matched sender and receiver frames. A value of 1 means identical luminance. The video overlay shows a trailing 1-second mean. |

The live testbed encodes 720p video at 30 fps and replays link capacity by default. For traces with matching probe files, `RADIO_DELAY_LOSS=1` adds probe-derived delay and loss. Live run logs are written to `testbed_runs/`.

## Saved models

The dashboard offers fixed targets of 2, 4, 9, and 16 Mbps and the following DQN checkpoints:

| Experiment | Actions (Mbps) | Switching weight |
| --- | --- | ---: |
| `dqn_100ms_long` | 2, 4, 9, 16 | 0.1 |
| `sensitivity_v1_switching_03` | 2, 4, 9, 16 | 0.3 |
| `dqn_100ms_7actions_switching_06` | 2, 4, 6, 9, 12, 16, 20 | 0.6 |

Each checkpoint has a `best.zip` and its matching `settings.json` under `weights/<experiment>/seed_<n>/`. To train a fresh model, set `TRAIN_FROM_SCRATCH = True` in the notebook and use a new experiment name.

## Repository guide

| Path | Purpose |
| --- | --- |
| [main.ipynb](main.ipynb) | Inspect traces, load or train a model, evaluate, and reproduce study figures. |
| [simulator.py](simulator.py), [dqn.py](dqn.py), [oracle.py](oracle.py) | Frame queue and deadlines, DQN training with delayed rewards, and the capacity-aware planning comparator. |
| [train.py](train.py), [evaluate.py](evaluate.py), [plots.py](plots.py) | Training, held-out evaluation, and plotting. |
| [testbed/](testbed/) | GStreamer sender and receiver, link emulator, and browser dashboard. |
| [data/](data/), [weights/](weights/), [results/](results/) | Capacity traces and data splits, checkpoints, and saved experiment outputs. |

The 20-second trace is for demonstrations. Notebook results use the separate held-out test set. The notebook and live launcher were verified on macOS. Linux and WSL setup steps are included and have yet to be tested.
