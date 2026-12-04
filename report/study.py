"""One-click study: train every missing run, evaluate everything, write the report.

    from report.study import run_all
    run_all()

Everything is resumable. Finished training runs and finished evaluations are
skipped, so after a Colab disconnect just run the same cell again.

Nothing in the teammates' files is modified. New outputs go to
    weights/<experiment>/seed_<s>/          (new seeds or new experiments only)
    results/tusher/study/                          (all evaluations, tuning, report)
"""
import copy
import hashlib
import itertools
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from simulator import CapacityTrace

SEEDS = [0, 1, 2]
FRAME_SEED = 5280            # same evaluation frame seed as the team's runs
STUDY = Path("results/tusher/study")
REFERENCE = "dqn_100ms_long"
SHARED_WEIGHTS = Path("weights")
STUDY_WEIGHTS = SHARED_WEIGHTS / "tusher"


def checkpoint_folder(experiment, seed):
    relative = Path(experiment) / f"seed_{seed}"
    shared = SHARED_WEIGHTS / relative
    if (shared / "best.zip").is_file():
        return shared
    return STUDY_WEIGHTS / relative

# key -> (experiment folder, label, environment changes, dqn changes)
# Seed-0 weights for most of these already exist from the team's Nov 21 runs.
RUNS = {
    "reference":     (REFERENCE, "Full state (k=4)", {}, {}),
    "no_delay":      ("ablation_v1_no_delay_feedback", "No delay feedback", {"delay_feedback": False}, {}),
    "k1":            ("ablation_v1_latest_interval_only", "k=1", {"history": 1}, {}),
    "k2":            ("study_k2", "k=2", {"history": 2}, {}),
    "k8":            ("study_k8", "k=8", {"history": 8}, {}),
    "deadline_50":   ("sensitivity_v1_deadline_50ms", "D=50 ms", {"deadline_seconds": 0.05}, {}),
    "deadline_200":  ("sensitivity_v1_deadline_200ms", "D=200 ms", {"deadline_seconds": 0.2}, {}),
    "beta_1":        ("sensitivity_v1_beta_1", "beta=1", {"beta": 1.0}, {}),
    "beta_4":        ("sensitivity_v1_beta_4", "beta=4", {"beta": 4.0}, {}),
    "switch_0":      ("sensitivity_v1_switching_0", "lambda_s=0", {"switching_weight": 0.0}, {}),
    "switch_03":     ("sensitivity_v1_switching_03", "lambda_s=0.3", {"switching_weight": 0.3}, {}),
    "arch_128":      ("study_arch_128x128", "2x128 network", {}, {"policy_kwargs": {"net_arch": [128, 128]}}),
}

# Training order: the runs the report needs most come first, so a partial
# run still gives a useful report.
PRIORITY = ["reference", "no_delay", "k1", "k2", "k8", "arch_128",
            "deadline_50", "deadline_200", "beta_1", "beta_4", "switch_0", "switch_03"]

BASELINES = ["2 Mbps", "16 Mbps", "Rate rule", "Delay rule",
             "Current-capacity planning oracle"]

RATE_GRID = {"safety": [0.9, 1.0, 1.1], "hold": [2, 5, 10], "age_fraction": [0.5, 0.7]}
DELAY_GRID = {"low": [0.1, 0.2, 0.3], "high": [0.4, 0.6, 0.8], "hold": [1, 2, 5]}


# ----------------------------------------------------------------- settings

def base_cfg():
    """The exact settings the team used for dqn_100ms_long."""
    saved = checkpoint_folder(REFERENCE, 0) / "settings.json"
    if saved.is_file():
        cfg = json.loads(saved.read_text())
    else:  # fall back to the notebook's settings
        from config import cfg as default
        from data import prepare_data
        cfg = copy.deepcopy(default)
        cfg["data"] = {"root": "data/traces_sampled_capacity_every_100ms",
                       "training_folder": "train_long", "test_folder": "test",
                       "validation_fraction": 0.1, "split_seed": 42}
        prepare_data(cfg)
        cfg["data"]["validation_frame_seeds"] = [9100]
        cfg["training"].update(steps=300_000, validate_every=25_000,
                               save_every=25_000, progress_bar=False)
    cfg["evaluation"]["frame_seeds"] = [FRAME_SEED]
    cfg["training"]["progress_bar"] = False
    return cfg


def run_cfg(key, seed=0, steps=None):
    experiment, _, env_changes, dqn_changes = RUNS[key]
    cfg = base_cfg()
    cfg["experiment_name"] = experiment
    cfg["seed"] = seed
    cfg["paths"]["weights"] = checkpoint_folder(experiment, seed).parents[1].as_posix()
    cfg["environment"].update(env_changes)
    cfg["dqn"].update(copy.deepcopy(dqn_changes))
    if steps is not None:  # only for quick tests
        cfg["training"].update(steps=steps, validate_every=max(steps // 2, 1),
                               save_every=max(steps // 2, 1))
        cfg["dqn"]["learning_starts"] = min(cfg["dqn"]["learning_starts"], steps // 4)
    return cfg


def dynamics_key(cfg):
    """Baselines depend on the simulator and reward, not on the DQN state."""
    env = cfg["environment"]
    return (f"D{env['deadline_seconds'] * 1000:g}ms_beta{env['beta']:g}"
            f"_sw{env['switching_weight']:g}").replace(".", "p")


# ----------------------------------------------------------------- helpers

def _save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2))
    tmp.replace(path)


def _save_csv(path, frame):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    frame.to_csv(tmp, index=False)
    tmp.replace(path)


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


def test_groups(cfg):
    """Test run -> group. res_cf_db26 joins the varying group, as in the proposal."""
    root = Path(cfg["data"]["root"])
    split = pd.read_csv(root / "split.csv")
    split = split[split["split"] == "test"]
    groups = dict(zip(split["run"], split["kind"]))
    groups["res_cf_db26"] = "varying"
    return groups


def test_traces(cfg):
    root = Path(cfg["data"]["root"])
    paths = sorted((root / cfg["data"]["test_folder"]).glob("*.txt"))
    return [(p.stem, CapacityTrace.from_csv(p)) for p in paths]


def _row(name, controller, trace, total, metrics, cfg):
    decisions = round(trace.duration / cfg["environment"]["decision_seconds"])
    duration = decisions * cfg["environment"]["decision_seconds"]
    return {"controller": controller, "trace": name,
            "reward_per_decision": total / decisions,
            "miss_percent": 100 * metrics["expired"] / metrics["frames"],
            "dropped_frames": metrics["expired"],
            "mean_bitrate_mbps": metrics["mean_selected_bitrate_mbps"],
            "timely_utility": metrics["mean_timely_utility"],
            "switches_per_second": metrics["bitrate_switches"] / duration}


def _episode(trace, controller, cfg, model=None, rule=None):
    """Returns (total reward, metrics, bitrate sequence)."""
    if rule is not None:
        from .rules import run_rule_episode
        out = run_rule_episode(trace, rule, cfg, FRAME_SEED)
        return out["total_reward"], out["metrics"], out["bitrates_mbps"]
    from rollout import run_episode
    out = run_episode(trace, controller, cfg, FRAME_SEED, model)
    rates = [r[7] for r in out["rows"][1:] if r[7] is not None]
    return out["total_reward"], out["metrics"], rates


# ----------------------------------------------------------------- rule tuning

def tune_rules(verbose=True):
    """Grid-search both rules on the validation traces (never the test set)."""
    path = STUDY / "rule_tuning.json"
    if path.is_file():
        return json.loads(path.read_text())
    from .rules import RateRule, DelayRule, run_rule_episode
    from utils import trace_path
    cfg = base_cfg()
    traces = [CapacityTrace.from_csv(trace_path(cfg, n)) for n in cfg["data"]["validation_names"]]
    seeds = cfg["data"]["validation_frame_seeds"]
    out = {}
    for name, cls, grid in [("Rate rule", RateRule, RATE_GRID), ("Delay rule", DelayRule, DELAY_GRID)]:
        keys = list(grid)
        trials = []
        for values in itertools.product(*grid.values()):
            params = dict(zip(keys, values))
            rule = cls(**params)
            scores = []
            for trace in traces:
                decisions = int(np.floor(trace.duration / cfg["environment"]["decision_seconds"] + 1e-8))
                for s in seeds:
                    scores.append(run_rule_episode(trace, rule, cfg, s)["total_reward"] / decisions)
            trials.append({"params": params, "validation_reward": float(np.mean(scores))})
        best = max(trials, key=lambda t: t["validation_reward"])
        out[name] = {"best": best["params"], "best_validation_reward": best["validation_reward"],
                     "trials": trials}
        if verbose:
            print(f"{name}: best {best['params']}  validation reward {best['validation_reward']:.4f}")
    _save_json(path, out)
    return out


def make_rules():
    from .rules import RateRule, DelayRule
    tuned = tune_rules(verbose=False)
    return {"Rate rule": RateRule(**tuned["Rate rule"]["best"]),
            "Delay rule": DelayRule(**tuned["Delay rule"]["best"])}


# ----------------------------------------------------------------- training

def is_trained(key, seed):
    folder = checkpoint_folder(RUNS[key][0], seed)
    return (folder / "best.zip").is_file() and (folder / "settings.json").is_file()


def train_one(key, seed, steps=None):
    from train import train
    cfg = run_cfg(key, seed, steps)
    folder = checkpoint_folder(cfg["experiment_name"], seed)
    print(f"\n=== Training {key} ({cfg['experiment_name']}), seed {seed} ===", flush=True)
    start = time.perf_counter()
    train(cfg, seed=seed, overwrite=True)   # overwrite only removes an unfinished run
    seconds = time.perf_counter() - start
    _save_json(folder / "study_runtime.json",
               {"training_seconds": seconds, "steps": cfg["training"]["steps"]})
    print(f"Finished in {seconds / 60:.1f} min", flush=True)


# ----------------------------------------------------------------- evaluation

def evaluate_dqn(key, seed, force=False):
    from train import load_model
    cfg = run_cfg(key, seed)
    ckpt = checkpoint_folder(cfg["experiment_name"], seed) / "best.zip"
    out_csv = STUDY / "dqn" / key / f"seed_{seed}.csv"
    out_meta = out_csv.with_suffix(".json")
    sha = _sha(ckpt)
    if not force and out_csv.is_file() and out_meta.is_file():
        if json.loads(out_meta.read_text()).get("checkpoint_sha") == sha:
            return
    saved = json.loads((ckpt.parent / "settings.json").read_text())
    cfg["environment"] = saved["environment"]   # use exactly what it was trained with
    model = load_model(cfg, seed=seed, checkpoint="best")
    rows, actions = [], {}
    for name, trace in test_traces(cfg):
        total, metrics, rates = _episode(trace, "DQN", cfg, model=model)
        rows.append(_row(name, "DQN", trace, total, metrics, cfg))
        actions[name] = rates
    _save_csv(out_csv, pd.DataFrame(rows))
    _save_json(out_csv.with_name(f"seed_{seed}_actions.json"), actions)
    _save_json(out_meta, {"checkpoint_sha": sha, "experiment": cfg["experiment_name"]})
    print(f"Evaluated DQN {key} seed {seed}", flush=True)


def evaluate_baselines(key):
    cfg = run_cfg(key)
    dkey = dynamics_key(cfg)
    out_csv = STUDY / "baselines" / f"{dkey}.csv"
    if out_csv.is_file():
        return dkey
    print(f"Evaluating baselines for {dkey} (the oracle takes a minute or two)...", flush=True)
    rules = make_rules()
    rows, actions = [], {}
    for name, trace in test_traces(cfg):
        for controller in BASELINES:
            total, metrics, rates = _episode(trace, controller, cfg, rule=rules.get(controller))
            rows.append(_row(name, controller, trace, total, metrics, cfg))
            actions[f"{controller}|{name}"] = rates
    _save_csv(out_csv, pd.DataFrame(rows))
    _save_json(out_csv.with_name(f"{dkey}_actions.json"), actions)
    return dkey


# ----------------------------------------------------------------- main entry

def jobs():
    return [(key, seed) for key in PRIORITY for seed in SEEDS]


def status():
    rows = [{"run": key, "experiment": RUNS[key][0], "seed": seed,
             "trained": is_trained(key, seed)} for key, seed in jobs()]
    frame = pd.DataFrame(rows)
    done, total = int(frame["trained"].sum()), len(frame)
    print(f"{done} of {total} training runs finished; {total - done} to go "
          f"(about {15 * (total - done) / 60:.1f} h at ~15 min each).")
    return frame


def run_all(workers=1, worker=0, train_missing=True, steps=None):
    """Train what is missing, evaluate everything, then write the report.

    To finish faster, open the notebook in several Colab tabs and set
    workers=N, worker=0..N-1 (each tab trains a different share of the runs).
    """
    STUDY.mkdir(parents=True, exist_ok=True)
    print("Step 1/4: tuning rule baselines on validation traces", flush=True)
    tune_rules()

    if train_missing:
        print("\nStep 2/4: training missing DQN runs", flush=True)
        todo = [j for i, j in enumerate(jobs()) if i % workers == worker and not is_trained(*j)]
        print(f"This worker trains {len(todo)} run(s).", flush=True)
        for n, (key, seed) in enumerate(todo, 1):
            print(f"[{n}/{len(todo)}]", end=" ")
            if is_trained(key, seed):   # another tab may have finished it
                continue
            train_one(key, seed, steps)

    print("\nStep 3/4: evaluating on the 34 test runs", flush=True)
    for key in PRIORITY:
        evaluate_baselines(key)
        for seed in SEEDS:
            if is_trained(key, seed):
                evaluate_dqn(key, seed)

    print("\nStep 4/4: writing the report", flush=True)
    from .build import build_report
    return build_report()
