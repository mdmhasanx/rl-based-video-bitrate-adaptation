# RL Based Video Bitrate Adaptation

An EE 5280 project on live video over a time-varying wireless link. A DQN selects an encoder bitrate every 100 ms using sender queue measurements and receiver feedback. The project includes a trace-driven simulator, trained checkpoints, and a GStreamer testbed.

## Demo

https://github.com/user-attachments/assets/92f449e6-ac72-4734-8820-62c2face2162

It compares the received video at fixed 2 Mbps, fixed 16 Mbps, and with DQN on the same 20-second capacity trace.

## Quick start

Run from the repository root in Bash on macOS, Linux, or Windows with WSL 2. Install Conda or Miniforge first.

```bash
conda env create --prefix ./.venv -f environment.yml
```

- **Evaluate saved models.** Open [main.ipynb](main.ipynb), select `.venv/bin/python` as the kernel, and run with `TRAIN_FROM_SCRATCH = False`. The default loads the seven-action DQN and compares it with fixed bitrates and the capacity-aware oracle on 34 held-out traces. The notebook also includes sensitivity and state-ablation results.
- **Run the live testbed.** Download the [source clip](https://drive.google.com/file/d/1bRtfWfwv1_iYVefFPNzFnV_EJuNdsdMV/view?usp=sharing) as `capture4k_30fps_Aug_07_2026.mkv` and place it in the repository root. Run `bash start_monitor.sh`, then open [localhost:8050](http://localhost:8050/). Choose a controller and the **20 s comparison baseline**. The dashboard shows the encoder target, deadline misses, and SSIM for matched sender and receiver frames.

## Example result

![On held-out trace lg50_04, the DQN and oracle lower the selected bitrate when link capacity drops, while the fixed encoders keep their targets.](results/dqn_100ms_long/seed_0/figures/lg50_04-frames5280/adaptation_full.png)

On the held-out trace `lg50_04`, the four-action DQN reduces its target when capacity drops near 52 seconds. The capacity-aware oracle is a comparator that observes current link capacity.

## Four-action comparison study

Open [run_all.ipynb](run_all.ipynb) from the repository root with the same Python kernel used for the main notebook. Leave `RUN_STUDY = False` to view the saved tables and plots without running an evaluation. You can also read the [saved report](results/tusher/study/report/report.md), [results CSV](results/tusher/study/report/all_results.csv), and [LaTeX tables](results/tusher/study/report/tables.tex) directly on GitHub.

The study compares DQN with validation-tuned rate and delay rules, fixed bitrates, and the current-capacity oracle. Tusher’s additional checkpoints are under [weights/tusher/](weights/tusher/), alongside the shared checkpoints in [weights/](weights/). His saved outputs are under [results/tusher/](results/tusher/). The study code uses shared checkpoints where available. The [original study snapshot](https://github.com/mdmhasanx/rl-based-video-bitrate-adaptation/tree/9ff9f96fb/Tusher_Karmakar) preserves the original notebook and simulator version.

## Repository guide

| Path | Contents |
| --- | --- |
| [main.ipynb](main.ipynb) | Training, evaluation, and study plots |
| [report/](report/) | Evaluation, rule baselines, study runner, and report generation |
| [testbed/](testbed/) | GStreamer sender, receiver, link emulator, and dashboard |
| [data/](data/) | Capacity traces, train/test splits, and the [20-second demo trace](data/traces_sampled_capacity_every_100ms/demo/README.md) |
| [weights/](weights/) | Saved checkpoints and matching settings |
| [results/](results/) | Saved evaluation outputs and figures |
