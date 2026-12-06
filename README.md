# RL Based Video Bitrate Adaptation

An EE 5280 project on live video over a time-varying wireless link. A DQN selects an encoder bitrate every 100 ms using sender queue measurements and receiver feedback. The project includes a trace-driven simulator, trained checkpoints, and a GStreamer testbed.

## Demo

https://github.com/user-attachments/assets/066c9463-471d-4d05-a15c-35d3237d858e

Fixed 2 Mbps, fixed 16 Mbps, and DQN replay the same 20-second window of `lg100_01` (24–44 s). The video shows one-second Luma SSIM the percentage of frames that missed their deadline so far, and raw link capacity in 100 ms steps.

![Capacity during the 20-second lg100_01 demo window](data/traces_sampled_capacity_every_100ms/demo/lg100_01_24_44.svg)

## Reproduce the Real-Video Demo

Activate the environment from `environment.yml` and download the
[source clip](https://drive.google.com/file/d/1bRtfWfwv1_iYVefFPNzFnV_EJuNdsdMV/view?usp=sharing).
From the repository root, run:

```bash
python demo.py --trace lg100_01_24_44 --video /path/to/capture4k_30fps_Aug_07_2026.mkv
```

[demo.py](demo.py) replays fixed 2 Mbps, fixed 16 Mbps, and the
[best saved four-action DQN checkpoint](weights/tusher/sensitivity_v1_switching_03/seed_1/best.zip)
with a 0.3 switching penalty. It prints Luma SSIM, frame deadline misses, and
reward per decision, and saves a `comparison.csv` and raw logs under
`testbed_runs/`. Omit `--trace` to run the full 110.5-second `lg100_01`
trace used in the report.

## Quick start

Run from the repository root in Bash on macOS, Linux, or Windows with WSL 2. Install Conda or Miniforge first.

```bash
conda env create --prefix ./.venv -f environment.yml
```

- **Evaluate saved models.** Open [main.ipynb](main.ipynb), select `.venv/bin/python` as the kernel, and run with `TRAIN_FROM_SCRATCH = False`. The default loads the seven-action DQN and compares it with fixed bitrates and the capacity-aware oracle on 34 held-out traces. The notebook also includes sensitivity and state-ablation results.
- **Run the live testbed.** Download the [source clip](https://drive.google.com/file/d/1bRtfWfwv1_iYVefFPNzFnV_EJuNdsdMV/view?usp=sharing) as `capture4k_30fps_Aug_07_2026.mkv` and place it in the repository root. Run `bash start_monitor.sh`, then open [localhost:8050](http://localhost:8050/). Choose a controller and the **20 s comparison baseline**. The dashboard shows the encoder target, deadline misses, and SSIM for matched sender and receiver frames.

## Results on varying-capacity traces

Mean results on five held-out traces with varying capacity and a 100 ms frame deadline.

![Mean reward per decision for all six controllers on varying-capacity traces](results/tusher/study/report/fig_main_varying.svg)

| Controller | Reward/decision | Misses (%) | Drops/trace | Target (Mbps) | Switches/s |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Fixed 2 Mbps | 0.315 | 0.00 | 0.00 | 2.00 | 0.00 |
| Fixed 16 Mbps | −0.125 | 37.49 | 1005.80 | 16.00 | 0.00 |
| Rate rule | 0.796 | 0.93 | 24.40 | 11.81 | 1.05 |
| Delay rule | 0.844 | 0.22 | 6.20 | 12.25 | 0.95 |
| DQN | 0.867 | 0.24 | 6.60 | 12.75 | 1.39 |
| Capacity-aware oracle | 0.873 | 0.21 | 5.60 | 12.87 | 1.52 |

*DQN is averaged over three training seeds. Its reward standard deviation is 0.001.*

DQN earned higher reward than both feedback rules. The delay rule switched less often and had slightly fewer deadline misses than DQN. The oracle observes current link capacity.

## Reproduce Comparison Study

Use `main.ipynb` for one checkpoint and `run_all.ipynb` for the full four-action study. The notebooks are entry points. `report/evaluate.py` runs held-out comparisons for one configuration, `report/study.py` coordinates the multi-seed study, and `report/plots.py` and `report/build.py` render the results.

Open [run_all.ipynb](run_all.ipynb) from the repository root with the same Python kernel used for the main notebook. Leave `RUN_STUDY = False` to view the saved tables and plots without running an evaluation. You can also read the [saved report](results/tusher/study/report/report.md), [results CSV](results/tusher/study/report/all_results.csv), and [LaTeX tables](results/tusher/study/report/tables.tex) directly on GitHub.

The study compares DQN with validation-tuned rate and delay rules, fixed bitrates, and the current-capacity oracle. Additional checkpoints are under [weights/tusher/](weights/tusher/), alongside the shared checkpoints in [weights/](weights/). Saved outputs are under [results/tusher/](results/tusher/). 

## Repository guide

| Path | Contents |
| --- | --- |
| [main.ipynb](main.ipynb) | Training, evaluation, and study plots |
| [report/](report/) | Evaluation, plotting, rule baselines, study runner, and report generation |
| [testbed/](testbed/) | GStreamer sender, receiver, link emulator, and dashboard |
| [data/](data/) | Capacity traces, train/test splits, and the [20-second demo trace](data/traces_sampled_capacity_every_100ms/demo/README.md) |
| [weights/](weights/) | Saved checkpoints and matching settings |
| [results/](results/) | Saved evaluation outputs and figures |
