# EE 5280 study report

Generated automatically by `report/build.py`. Every number comes from the files in `results/tusher/study/`. Rerun `run_all()` to refresh.

## Status

36 of 36 training runs finished.

| Run | Seeds finished |
|---|---:|
| Full state (k=4) (`dqn_100ms_long`) | 3 / 3 |
| No delay feedback (`ablation_v1_no_delay_feedback`) | 3 / 3 |
| k=1 (`ablation_v1_latest_interval_only`) | 3 / 3 |
| k=2 (`study_k2`) | 3 / 3 |
| k=8 (`study_k8`) | 3 / 3 |
| 2x128 network (`study_arch_128x128`) | 3 / 3 |
| D=50 ms (`sensitivity_v1_deadline_50ms`) | 3 / 3 |
| D=200 ms (`sensitivity_v1_deadline_200ms`) | 3 / 3 |
| beta=1 (`sensitivity_v1_beta_1`) | 3 / 3 |
| beta=4 (`sensitivity_v1_beta_4`) | 3 / 3 |
| lambda_s=0 (`sensitivity_v1_switching_0`) | 3 / 3 |
| lambda_s=0.3 (`sensitivity_v1_switching_03`) | 3 / 3 |

Test set: 34 measured runs, evaluated one by one (frame seed 5280). The varying group is the 4 varying runs plus res_cf_db26.

## Key numbers

- DQN vs Rate rule (varying): 0.867 vs 0.796 (+8.9%)
- DQN vs Delay rule (varying): 0.867 vs 0.844 (+2.7%)
- DQN vs Oracle (varying): 0.867 vs 0.873 (-0.7%)
- DQN seed-to-seed std on varying runs: 0.001 (3 seeds)
- Effect of removing delay feedback on varying-run reward: -0.019 (full state 0.867, variant 0.848; seed std 0.007 / 0.001)
- Effect of k=1 on varying-run reward: -0.002 (full state 0.867, variant 0.865; seed std 0.001 / 0.001)
- Effect of the 2x128 network on varying-run reward: -0.001 (full state 0.867, variant 0.866; seed std 0.003 / 0.001)
- Without delay feedback, misses (%): 0.24 -> 0.64 (2.7x)
- Without delay feedback, drops per run: 6.60 -> 17.20 (2.6x)

## Training time

Median 15.7 min per run of 300,000 decisions on this machine's CPU (range 15.2–16.7 min, 27 runs timed). No GPU is needed.

## Main comparison

![](fig_main_varying.png)

**All controllers on the varying test runs (D = 100 ms, beta = 2, lambda_s = 0.1)**

| Controller | Reward/decision | Misses (%) | Drops/run | Bitrate (Mbps) | Switches/s |
|---|---:|---:|---:|---:|---:|
| Fixed 2 Mbps | 0.315 (1) | 0.00 (1) | 0.0 (1) | 2.00 (1) | 0.00 (1) |
| Fixed 16 Mbps | -0.125 (1) | 37.49 (1) | 1005.8 (1) | 16.00 (1) | 0.00 (1) |
| Rate rule | 0.796 (1) | 0.93 (1) | 24.4 (1) | 11.81 (1) | 1.05 (1) |
| Delay rule | 0.844 (1) | 0.22 (1) | 6.2 (1) | 12.25 (1) | 0.95 (1) |
| DQN | 0.867 ± 0.001 | 0.24 ± 0.07 | 6.6 ± 1.7 | 12.75 ± 0.04 | 1.39 ± 0.07 |
| Oracle | 0.873 (1) | 0.21 (1) | 5.6 (1) | 12.87 (1) | 1.52 (1) |

_DQN: mean ± std over training seeds. Baselines are deterministic for a fixed frame seed, so they have no spread._

**All controllers on the static-high test runs (D = 100 ms, beta = 2, lambda_s = 0.1)**

| Controller | Reward/decision | Misses (%) | Drops/run | Bitrate (Mbps) | Switches/s |
|---|---:|---:|---:|---:|---:|
| Fixed 2 Mbps | 0.315 (1) | 0.00 (1) | 0.0 (1) | 2.00 (1) | 0.00 (1) |
| Fixed 16 Mbps | 0.998 (1) | 0.07 (1) | 2.5 (1) | 16.00 (1) | 0.00 (1) |
| Rate rule | 0.992 (1) | 0.00 (1) | 0.0 (1) | 15.81 (1) | 0.03 (1) |
| Delay rule | 0.997 (1) | 0.00 (1) | 0.0 (1) | 15.93 (1) | 0.03 (1) |
| DQN | 0.999 ± 0.000 | 0.00 ± 0.00 | 0.0 ± 0.1 | 15.99 ± 0.01 | 0.01 ± 0.00 |
| Oracle | 1.000 (1) | 0.00 (1) | 0.0 (1) | 16.00 (1) | 0.00 (1) |

_DQN: mean ± std over training seeds. Baselines are deterministic for a fixed frame seed, so they have no spread._

**All controllers on the static-low test runs (D = 100 ms, beta = 2, lambda_s = 0.1)**

| Controller | Reward/decision | Misses (%) | Drops/run | Bitrate (Mbps) | Switches/s |
|---|---:|---:|---:|---:|---:|
| Fixed 2 Mbps | 0.315 (1) | 0.00 (1) | 0.0 (1) | 2.00 (1) | 0.00 (1) |
| Fixed 16 Mbps | -2.000 (1) | 99.99 (1) | 3172.2 (1) | 16.00 (1) | 0.00 (1) |
| Rate rule | 0.395 (1) | 2.45 (1) | 79.8 (1) | 3.92 (1) | 2.71 (1) |
| Delay rule | 0.514 (1) | 0.26 (1) | 4.2 (1) | 4.46 (1) | 0.93 (1) |
| DQN | 0.535 ± 0.002 | 0.13 ± 0.07 | 2.6 ± 1.6 | 4.78 ± 0.03 | 1.37 ± 0.05 |
| Oracle | 0.538 (1) | 0.12 (1) | 4.2 (1) | 4.83 (1) | 1.36 (1) |

_DQN: mean ± std over training seeds. Baselines are deterministic for a fixed frame seed, so they have no spread._

## State ablation

![](fig_ablation.png)

**State ablation on the varying test runs**

| Variant | Reward/decision | Misses (%) | Drops/run | Bitrate (Mbps) | Switches/s |
|---|---:|---:|---:|---:|---:|
| Full state (k=4) | 0.867 ± 0.001 | 0.24 ± 0.07 | 6.6 ± 1.7 | 12.75 ± 0.04 | 1.39 ± 0.07 |
| No delay feedback | 0.848 ± 0.007 | 0.64 ± 0.01 | 17.2 ± 0.2 | 12.63 ± 0.15 | 1.86 ± 0.41 |
| k=1 | 0.865 ± 0.001 | 0.18 ± 0.05 | 5.1 ± 1.4 | 12.65 ± 0.07 | 1.37 ± 0.26 |

_Varying test runs. Mean ± std over training seeds; a number in brackets is the seed count when fewer than three have finished._

## History length k

![](fig_ksweep.png)

**History length k on the varying test runs**

| Variant | Reward/decision | Misses (%) | Drops/run | Bitrate (Mbps) | Switches/s | Seed agreement |
|---|---:|---:|---:|---:|---:|---:|
| k=1 | 0.865 ± 0.001 | 0.18 ± 0.05 | 5.1 ± 1.4 | 12.65 ± 0.07 | 1.37 ± 0.26 | 0.92 |
| k=2 | 0.865 ± 0.003 | 0.18 ± 0.12 | 4.7 ± 3.2 | 12.69 ± 0.08 | 1.62 ± 0.17 | 0.90 |
| Full state (k=4) | 0.867 ± 0.001 | 0.24 ± 0.07 | 6.6 ± 1.7 | 12.75 ± 0.04 | 1.39 ± 0.07 | 0.93 |
| k=8 | 0.867 ± 0.002 | 0.23 ± 0.04 | 6.6 ± 1.1 | 12.75 ± 0.03 | 1.50 ± 0.13 | 0.91 |

_Varying test runs. Mean ± std over training seeds; a number in brackets is the seed count when fewer than three have finished. Seed agreement: fraction of decisions where two training seeds pick the same bitrate at the same time, averaged over seed pairs._

## What the policies do

Window of test run lg50_04: capacity (gray) with the bitrate each controller picks.

![](fig_timeseries.png)

## Sensitivity

**Sensitivity on the varying test runs**

| Variant | DQN reward | Oracle | Rate rule | Delay rule | DQN misses (%) | Oracle misses (%) | DQN switches/s | Oracle switches/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Reference | 0.867 ± 0.001 | 0.873 (1) | 0.796 (1) | 0.844 (1) | 0.24 ± 0.07 | 0.21 (1) | 1.39 ± 0.07 | 1.52 (1) |
| D=50 ms | 0.815 ± 0.004 | 0.837 (1) | 0.726 (1) | 0.674 (1) | 0.71 ± 0.26 | 0.26 (1) | 1.00 ± 0.37 | 1.02 (1) |
| D=200 ms | 0.882 ± 0.002 | 0.882 (1) | 0.807 (1) | 0.805 (1) | 0.07 ± 0.07 | 0.12 (1) | 1.81 ± 0.13 | 1.38 (1) |
| beta=1 | 0.869 ± 0.002 | 0.875 (1) | 0.806 (1) | 0.847 (1) | 0.31 ± 0.10 | 0.32 (1) | 1.46 ± 0.03 | 1.60 (1) |
| beta=4 | 0.862 ± 0.003 | 0.874 (1) | 0.778 (1) | 0.840 (1) | 0.21 ± 0.04 | 0.07 (1) | 1.40 ± 0.09 | 1.31 (1) |
| lambda_s=0 | 0.870 ± 0.001 | 0.878 (1) | 0.799 (1) | 0.847 (1) | 0.27 ± 0.08 | 0.19 (1) | 1.53 ± 0.10 | 1.58 (1) |
| lambda_s=0.3 | 0.860 ± 0.002 | 0.867 (1) | 0.791 (1) | 0.840 (1) | 0.22 ± 0.10 | 0.08 (1) | 1.29 ± 0.10 | 1.19 (1) |

_Each row changes one setting from the reference and retrains DQN. Rewards are comparable within a row, not across rows, because the reward itself changes with D, beta and lambda_s._

## Network size

**Network size: 2x64 against 2x128 hidden units**

| Network | Varying | Static-high | Static-low |
|---|---:|---:|---:|
| 2x64 (used) | 0.867 ± 0.001 | 0.999 ± 0.000 | 0.535 ± 0.002 |
| 2x128 | 0.866 ± 0.003 | 0.999 ± 0.000 | 0.537 ± 0.001 |

_Reward per decision, mean ± std over training seeds._

## Rule baselines

Rate rule: probes up one level after a hold time; on a miss or an old queue it drops to the highest bitrate under safety × (harmonic mean of the last 4 received rates). Delay rule (GCC-style): drops one level when delay passes high × D or a frame misses, holds while delay rises, and steps up after a hold time when delay is below low × D. Both use only what DQN observes and were tuned on the 5 validation traces.

**Rule baselines: thresholds selected on the validation traces**

| Rule | Selected parameters | Validation reward | Settings tried |
|---|---:|---:|---:|
| Rate rule | safety=1.1, hold=5, age_fraction=0.5 | 0.745 | 18 |
| Delay rule | low=0.2, high=0.6, hold=1 | 0.790 | 27 |
