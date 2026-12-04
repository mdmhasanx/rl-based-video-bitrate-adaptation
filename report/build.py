"""Build the study report from results/tusher/study/.

Writes results/tusher/study/report/:
    report.md        every table and figure, readable on its own
    tables.tex       the same tables in LaTeX (booktabs), ready for the paper
    all_results.csv  one row per (experiment, seed or baseline, test run)
    fig_*.png        figures

Works with whatever has finished so far: each cell says how many seeds it uses.
"""
import json
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import study
from simulator import CapacityTrace

OUT = study.STUDY / "report"
GROUPS = ["varying", "static_high", "static_low"]
GROUP_LABEL = {"varying": "Varying", "static_high": "Static-high", "static_low": "Static-low"}
NAMES = {"2 Mbps": "Fixed 2 Mbps", "16 Mbps": "Fixed 16 Mbps", "Rate rule": "Rate rule",
         "Delay rule": "Delay rule", "DQN": "DQN",
         "Current-capacity planning oracle": "Oracle"}
ORDER = ["Fixed 2 Mbps", "Fixed 16 Mbps", "Rate rule", "Delay rule", "DQN", "Oracle"]
METRICS = [("reward_per_decision", "Reward/decision", 3),
           ("miss_percent", "Misses (%)", 2),
           ("dropped_frames", "Drops/run", 1),
           ("mean_bitrate_mbps", "Bitrate (Mbps)", 2),
           ("switches_per_second", "Switches/s", 2)]

# Reference categorical palette (fixed order, one colour per controller).
COLOR = {"DQN": "#257de0", "Oracle": "#f47230", "Rate rule": "#00b894",
         "Delay rule": "#f2a600", "Fixed 2 Mbps": "#ee7fac", "Fixed 16 Mbps": "#008a17"}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT,
                     "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.titlesize": 11,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID,
                     "grid.linewidth": 0.8, "axes.axisbelow": True})


# ----------------------------------------------------------------- loading

def load():
    cfg = study.base_cfg()
    groups = study.test_groups(cfg)
    frames = []
    for path in sorted((study.STUDY / "baselines").glob("*.csv")):
        d = pd.read_csv(path)
        d["dynamics"], d["run_key"], d["seed"] = path.stem, None, -1
        frames.append(d)
    for key in study.RUNS:
        dkey = study.dynamics_key(study.run_cfg(key))
        for path in sorted((study.STUDY / "dqn" / key).glob("seed_*.csv")):
            d = pd.read_csv(path)
            d["dynamics"], d["run_key"] = dkey, key
            d["seed"] = int(path.stem.split("_")[1])
            frames.append(d)
    data = pd.concat(frames, ignore_index=True)
    data["controller"] = data["controller"].map(NAMES)
    data["group"] = data["trace"].map(groups)
    return cfg, data


def per_seed(data, group):
    """Average over the test runs in a group, separately for each seed."""
    d = data[data["group"] == group]
    cols = [m for m, _, _ in METRICS] + ["timely_utility"]
    return d.groupby(["dynamics", "run_key", "controller", "seed"], dropna=False)[cols].mean().reset_index()


def stat(frame, metric):
    values = frame[metric].to_numpy()
    if len(values) == 0:
        return np.nan, np.nan, 0
    sd = values.std(ddof=1) if len(values) > 1 else np.nan
    return values.mean(), sd, len(values)


def fmt(mean, sd, n, digits, show_n=True):
    if n == 0 or np.isnan(mean):
        return "–"
    text = f"{mean:.{digits}f}"
    if n > 1 and not np.isnan(sd):
        text += f" ± {sd:.{digits}f}"
    if show_n and n > 0:
        text += f" ({n})" if n != len(study.SEEDS) else ""
    return text


# ----------------------------------------------------------------- tables

class Table:
    def __init__(self, title, label, columns, note=""):
        self.title, self.label, self.columns, self.note = title, label, columns, note
        self.rows, self.rules = [], []

    def add(self, row):
        self.rows.append(row)

    def rule(self):
        self.rules.append(len(self.rows))

    def markdown(self):
        lines = [f"**{self.title}**", "",
                 "| " + " | ".join(self.columns) + " |",
                 "|" + "|".join(["---"] + ["---:"] * (len(self.columns) - 1)) + "|"]
        lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in self.rows]
        if self.note:
            lines += ["", f"_{self.note}_"]
        return "\n".join(lines)

    def latex(self):
        esc = lambda s: (str(s).replace("±", r"$\pm$").replace("%", r"\%")
                         .replace("_", r"\_").replace("–", "--")
                         .replace("lambda\\_s", r"$\lambda_s$").replace("beta", r"$\beta$"))
        out = [r"\begin{table}[t]", r"\centering", r"\small",
               rf"\caption{{{esc(self.title)}}}", rf"\label{{tab:{self.label}}}",
               r"\begin{tabular}{l" + "r" * (len(self.columns) - 1) + "}", r"\toprule",
               " & ".join(esc(c) for c in self.columns) + r" \\", r"\midrule"]
        for i, r in enumerate(self.rows):
            if i in self.rules and i > 0:
                out.append(r"\midrule")
            out.append(" & ".join(esc(c) for c in r) + r" \\")
        out += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
        return "\n".join(out)


def controller_rows(table, ps, dynamics, run_key="reference", controllers=ORDER):
    for c in controllers:
        if c == "DQN":
            f = ps[(ps["controller"] == "DQN") & (ps["run_key"] == run_key)]
        else:
            f = ps[(ps["controller"] == c) & (ps["dynamics"] == dynamics) & ps["run_key"].isna()]
        if len(f) == 0:
            continue
        table.add([c] + [fmt(*stat(f, m), d) for m, _, d in METRICS])


def main_tables(data, ref_dyn):
    tables = []
    for group in GROUPS:
        t = Table(f"All controllers on the {GROUP_LABEL[group].lower()} test runs "
                  f"(D = 100 ms, beta = 2, lambda_s = 0.1)", f"main_{group}",
                  ["Controller"] + [label for _, label, _ in METRICS],
                  "DQN: mean ± std over training seeds. Baselines are deterministic "
                  "for a fixed frame seed, so they have no spread.")
        controller_rows(t, per_seed(data, group), ref_dyn)
        tables.append(t)
    return tables


def variant_table(data, keys, title, label, extra=None):
    ps = per_seed(data, "varying")
    cols = ["Variant"] + [lbl for _, lbl, _ in METRICS]
    if extra:
        cols += [extra[0]]
    t = Table(title, label, cols, "Varying test runs. Mean ± std over training seeds; "
              "a number in brackets is the seed count when fewer than three have finished.")
    for key in keys:
        f = ps[(ps["controller"] == "DQN") & (ps["run_key"] == key)]
        if len(f) == 0:
            continue
        row = [study.RUNS[key][1]] + [fmt(*stat(f, m), d) for m, _, d in METRICS]
        if extra:
            row.append(extra[1](key))
        t.add(row)
    return t


def agreement(key):
    """Mean fraction of decisions where two seeds pick the same bitrate (varying runs)."""
    cfg = study.base_cfg()
    groups = study.test_groups(cfg)
    seqs = {}
    for seed in study.SEEDS:
        p = study.STUDY / "dqn" / key / f"seed_{seed}_actions.json"
        if p.is_file():
            seqs[seed] = json.loads(p.read_text())
    if len(seqs) < 2:
        return np.nan
    scores = []
    for a, b in combinations(seqs, 2):
        for run, kind in groups.items():
            if kind != "varying" or run not in seqs[a]:
                continue
            x, y = np.array(seqs[a][run]), np.array(seqs[b][run])
            n = min(len(x), len(y))
            scores.append(np.mean(x[:n] == y[:n]))
    return float(np.mean(scores))


def sensitivity_table(data):
    ps = per_seed(data, "varying")
    t = Table("Sensitivity on the varying test runs", "sensitivity",
              ["Variant", "DQN reward", "Oracle", "Rate rule", "Delay rule",
               "DQN misses (%)", "Oracle misses (%)", "DQN switches/s", "Oracle switches/s"],
              "Each row changes one setting from the reference and retrains DQN. "
              "Rewards are comparable within a row, not across rows, because the reward "
              "itself changes with D, beta and lambda_s.")
    for key in ["reference", "deadline_50", "deadline_200", "beta_1", "beta_4", "switch_0", "switch_03"]:
        dyn = study.dynamics_key(study.run_cfg(key))
        dqn = ps[(ps["controller"] == "DQN") & (ps["run_key"] == key)]
        if len(dqn) == 0:
            continue
        base = lambda c: ps[(ps["controller"] == c) & (ps["dynamics"] == dyn) & ps["run_key"].isna()]
        label = "Reference" if key == "reference" else study.RUNS[key][1]
        t.add([label, fmt(*stat(dqn, "reward_per_decision"), 3),
               fmt(*stat(base("Oracle"), "reward_per_decision"), 3),
               fmt(*stat(base("Rate rule"), "reward_per_decision"), 3),
               fmt(*stat(base("Delay rule"), "reward_per_decision"), 3),
               fmt(*stat(dqn, "miss_percent"), 2), fmt(*stat(base("Oracle"), "miss_percent"), 2),
               fmt(*stat(dqn, "switches_per_second"), 2),
               fmt(*stat(base("Oracle"), "switches_per_second"), 2)])
    return t


def architecture_table(data):
    t = Table("Network size: 2x64 against 2x128 hidden units", "architecture",
              ["Network", "Varying", "Static-high", "Static-low"],
              "Reward per decision, mean ± std over training seeds.")
    for key in ["reference", "arch_128"]:
        row = ["2x64 (used)" if key == "reference" else "2x128"]
        for g in GROUPS:
            ps = per_seed(data, g)
            f = ps[(ps["controller"] == "DQN") & (ps["run_key"] == key)]
            row.append(fmt(*stat(f, "reward_per_decision"), 3))
        t.add(row)
    return t


def runtime_table():
    rows = []
    for key in study.RUNS:
        for seed in study.SEEDS:
            p = study.checkpoint_folder(study.RUNS[key][0], seed) / "study_runtime.json"
            if p.is_file():
                r = json.loads(p.read_text())
                rows.append({"key": key, "minutes": r["training_seconds"] / 60, "steps": r["steps"]})
    return pd.DataFrame(rows)


def rule_table():
    tuned = json.loads((study.STUDY / "rule_tuning.json").read_text())
    t = Table("Rule baselines: thresholds selected on the validation traces", "rules",
              ["Rule", "Selected parameters", "Validation reward", "Settings tried"])
    for name, r in tuned.items():
        params = ", ".join(f"{k}={v}" for k, v in r["best"].items())
        t.add([name, params, f"{r['best_validation_reward']:.3f}", len(r["trials"])])
    return t


# ----------------------------------------------------------------- figures

def _bar_with_err(ax, labels, means, sds, colors):
    x = np.arange(len(labels))
    bars = ax.bar(x, means, width=0.62, color=colors, edgecolor="white", linewidth=2)
    ax.errorbar(x, means, yerr=np.nan_to_num(sds), fmt="none", ecolor=TEXT, elinewidth=1.2, capsize=3)
    ax.set_xticks(x, labels)
    for xi, m in zip(x, means):
        if not np.isnan(m):
            ax.annotate(f"{m:.3f}", (xi, m), xytext=(0, 4), textcoords="offset points",
                        ha="center", va="bottom", fontsize=9, color=TEXT)
    return bars


def fig_main(data, ref_dyn):
    ps = per_seed(data, "varying")
    labels, means, spreads, colors = [], [], [], []
    for controller in ORDER:
        if controller == "DQN":
            rows = ps[(ps["controller"] == controller) & (ps["run_key"] == "reference")]
        else:
            rows = ps[(ps["controller"] == controller) & (ps["dynamics"] == ref_dyn)
                      & ps["run_key"].isna()]
        if rows.empty:
            continue
        mean, spread, count = stat(rows, "reward_per_decision")
        labels.append("Capacity-aware oracle" if controller == "Oracle" else controller)
        means.append(mean)
        spreads.append(spread if count > 1 else 0)
        colors.append({"DQN": "#0F4D92", "Oracle": "#767676"}.get(controller, "#BFC6CD"))

    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.linewidth": 0.8, "svg.fonttype": "none"}):
        fig, ax = plt.subplots(figsize=(7.2, 3.25), layout="constrained")
        positions = np.arange(len(labels))
        ax.barh(positions, means, height=0.58, color=colors, edgecolor="#41464C",
                linewidth=0.5)
        for row, (mean, spread) in enumerate(zip(means, spreads)):
            if spread > 0:
                ax.errorbar(mean, row, xerr=spread, fmt="none", ecolor="#222222",
                            capsize=3, linewidth=1)
            ax.annotate(f"{mean:.3f}".replace("-", "−"), (mean + spread, row),
                        xytext=(5 if mean >= 0 else -5, 0), textcoords="offset points",
                        ha="left" if mean >= 0 else "right", va="center")
        ax.set_yticks(positions, labels)
        ax.invert_yaxis()
        ax.set_xlim(-0.26, 1.02)
        ax.set_xticks([-0.2, 0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.tick_params(axis="y", length=0)
        ax.set_axisbelow(True)
        ax.grid(False)
        ax.grid(axis="x", color="#E1E4E7", linewidth=0.6)
        ax.axvline(0, color="#41464C", linewidth=0.8)
        ax.spines[["left", "right", "top"]].set_visible(False)
        ax.set_xlabel("Mean reward per decision")
        fig.savefig(OUT / "fig_main_varying.png", dpi=300, facecolor="white")
        fig.savefig(OUT / "fig_main_varying.svg", facecolor="white")
        plt.close(fig)


def fig_variants(data, keys, name, title):
    ps = per_seed(data, "varying")
    present = [k for k in keys if len(ps[(ps["controller"] == "DQN") & (ps["run_key"] == k)])]
    if not present:
        return
    panels = [("reward_per_decision", "Reward per decision"), ("miss_percent", "Deadline misses (%)"),
              ("switches_per_second", "Switches per second")]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
    for ax, (metric, ylabel) in zip(axes, panels):
        means, sds = [], []
        for k in present:
            m, s, _ = stat(ps[(ps["controller"] == "DQN") & (ps["run_key"] == k)], metric)
            means.append(m); sds.append(s)
        x = np.arange(len(present))
        ax.bar(x, means, width=0.6, color=COLOR["DQN"], edgecolor="white", linewidth=2)
        ax.errorbar(x, means, yerr=np.nan_to_num(sds), fmt="none", ecolor=TEXT, elinewidth=1.2, capsize=3)
        ax.set_xticks(x, [study.RUNS[k][1].replace(" (k=4)", "\n(k=4)").replace("No delay feedback", "No delay\nfeedback") for k in present])
        ax.set_title(ylabel, loc="left")
        if metric == "reward_per_decision":
            lo = min(m - (s if not np.isnan(s) else 0) for m, s in zip(means, sds))
            ax.set_ylim(max(0, lo - 0.03), None)
    fig.suptitle(title, x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=200)
    plt.close(fig)


def fig_timeseries(cfg, trace_name="lg50_04", window=(20, 60)):
    """Capacity with the bitrate chosen by DQN, DQN without delay feedback, and the oracle."""
    root = Path(cfg["data"]["root"]) / cfg["data"]["test_folder"]
    trace = CapacityTrace.from_csv(root / f"{trace_name}.txt")
    ref_dyn = study.dynamics_key(study.run_cfg("reference"))
    series = []
    p = study.STUDY / "dqn" / "reference" / "seed_0_actions.json"
    if p.is_file():
        series.append(("DQN (full state)", json.loads(p.read_text())[trace_name], COLOR["DQN"]))
    p = study.STUDY / "dqn" / "no_delay" / "seed_0_actions.json"
    if p.is_file():
        series.append(("DQN (no delay feedback)", json.loads(p.read_text())[trace_name], "#6a4ce2"))
    p = study.STUDY / "baselines" / f"{ref_dyn}_actions.json"
    if p.is_file():
        series.append(("Oracle", json.loads(p.read_text())[f"Current-capacity planning oracle|{trace_name}"], COLOR["Oracle"]))
    if not series:
        return None
    fig, axes = plt.subplots(len(series), 1, figsize=(9, 1.9 * len(series) + 0.4), sharex=True)
    axes = np.atleast_1d(axes)
    dt = cfg["environment"]["decision_seconds"]
    t_cap = np.arange(0, trace.duration, dt)
    cap = np.array([trace.rate(t) for t in t_cap]) / 1e6
    for ax, (label, rates, color) in zip(axes, series):
        t = np.arange(len(rates)) * dt
        ax.plot(t_cap, cap, color="#9c9c9c", linewidth=1.2, label="Capacity")
        ax.step(t, rates, where="post", color=color, linewidth=2, label=label)
        ax.set_ylabel("Mbps")
        ax.set_xlim(*window)
        ax.set_yticks([2, 4, 9, 16, 24])
        ax.legend(loc="upper right", fontsize=8, frameon=False, ncols=2)
    axes[-1].set_xlabel("Time (s)")
    fig.suptitle(f"Test run {trace_name}: selected bitrate against capacity", x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "fig_timeseries.png", dpi=200)
    plt.close(fig)
    return trace_name


# ----------------------------------------------------------------- facts

def key_numbers(data, ref_dyn):
    ps = per_seed(data, "varying")
    def get(c, key="reference", dyn=ref_dyn, metric="reward_per_decision"):
        if c == "DQN":
            f = ps[(ps["controller"] == "DQN") & (ps["run_key"] == key)]
        else:
            f = ps[(ps["controller"] == c) & (ps["dynamics"] == dyn) & ps["run_key"].isna()]
        return stat(f, metric)
    lines = []
    dqn, dsd, n = get("DQN")
    if n:
        for c in ["Rate rule", "Delay rule", "Oracle"]:
            m, _, k = get(c)
            if k:
                lines.append(f"DQN vs {c} (varying): {dqn:.3f} vs {m:.3f} "
                             f"({100 * (dqn - m) / abs(m):+.1f}%)")
        if not np.isnan(dsd):
            lines.append(f"DQN seed-to-seed std on varying runs: {dsd:.3f} ({n} seeds)")
        for key, what in [("no_delay", "removing delay feedback"), ("k1", "k=1"), ("arch_128", "the 2x128 network")]:
            m, s, k = get("DQN", key)
            if k:
                lines.append(f"Effect of {what} on varying-run reward: {m - dqn:+.3f} "
                             f"(full state {dqn:.3f}, variant {m:.3f}; seed std {s:.3f} / {dsd:.3f})"
                             .replace("nan", "n/a"))
        for metric, label in [("miss_percent", "misses (%)"), ("dropped_frames", "drops per run")]:
            a, _, _ = get("DQN", metric=metric)
            b, _, k = get("DQN", "no_delay", metric=metric)
            if k:
                lines.append(f"Without delay feedback, {label}: {a:.2f} -> {b:.2f} ({b / a:.1f}x)" if a else "")
    return [l for l in lines if l]


# ----------------------------------------------------------------- main

def build_report():
    OUT.mkdir(parents=True, exist_ok=True)
    cfg, data = load()
    data.to_csv(OUT / "all_results.csv", index=False)
    ref_dyn = study.dynamics_key(study.run_cfg("reference"))

    tables = main_tables(data, ref_dyn)
    ablation = variant_table(data, ["reference", "no_delay", "k1"],
                             "State ablation on the varying test runs", "ablation")
    ksweep = variant_table(data, ["k1", "k2", "reference", "k8"],
                           "History length k on the varying test runs", "ksweep",
                           extra=("Seed agreement", lambda k: (f"{agreement(k):.2f}"
                                  if not np.isnan(agreement(k)) else "–")))
    ksweep.note += (" Seed agreement: fraction of decisions where two training seeds pick "
                    "the same bitrate at the same time, averaged over seed pairs.")
    sens = sensitivity_table(data)
    arch = architecture_table(data)
    rules = rule_table()
    tables += [ablation, ksweep, sens, arch, rules]

    fig_main(data, ref_dyn)
    fig_variants(data, ["reference", "no_delay", "k1"], "fig_ablation.png",
                 "State ablation, varying test runs (error bar = std over seeds)")
    fig_variants(data, ["k1", "k2", "reference", "k8"], "fig_ksweep.png",
                 "History length k, varying test runs (error bar = std over seeds)")
    ts = fig_timeseries(cfg)

    status = study.status()
    runtime = runtime_table()
    seeds_done = status.groupby("run")["trained"].sum().reindex(study.PRIORITY)

    md = ["# EE 5280 study report", "",
          "Generated automatically by `report.py`. Every number comes from the files in "
          "`results/tusher/study/`. Rerun `run_all()` to refresh.", "",
          "## Status", "",
          f"{int(status['trained'].sum())} of {len(status)} training runs finished.", "",
          "| Run | Seeds finished |", "|---|---:|"]
    md += [f"| {study.RUNS[k][1]} (`{study.RUNS[k][0]}`) | {int(v)} / {len(study.SEEDS)} |"
           for k, v in seeds_done.items()]
    md += ["", "Test set: 34 measured runs, evaluated one by one (frame seed "
           f"{study.FRAME_SEED}). The varying group is the 4 varying runs plus res_cf_db26.", ""]
    facts = key_numbers(data, ref_dyn)
    if facts:
        md += ["## Key numbers", ""] + [f"- {f}" for f in facts] + [""]
    if len(runtime):
        ref_rt = runtime[runtime["key"] != "arch_128"]["minutes"]
        md += ["## Training time", "",
               f"Median {runtime['minutes'].median():.1f} min per run of "
               f"{int(runtime['steps'].iloc[0]):,} decisions on this machine's CPU "
               f"(range {runtime['minutes'].min():.1f}–{runtime['minutes'].max():.1f} min, "
               f"{len(runtime)} runs timed). No GPU is needed.", ""]
    md += ["## Main comparison", "", "![](fig_main_varying.png)", ""]
    md += [t.markdown() + "\n" for t in tables[:3]]
    md += ["## State ablation", "", "![](fig_ablation.png)", "", ablation.markdown(), ""]
    md += ["## History length k", "", "![](fig_ksweep.png)", "", ksweep.markdown(), ""]
    if ts:
        md += ["## What the policies do", "",
               f"Window of test run {ts}: capacity (gray) with the bitrate each controller picks.",
               "", "![](fig_timeseries.png)", ""]
    md += ["## Sensitivity", "", sens.markdown(), "",
           "## Network size", "", arch.markdown(), "",
           "## Rule baselines", "",
           "Rate rule: probes up one level after a hold time; on a miss or an old queue it drops "
           "to the highest bitrate under safety × (harmonic mean of the last 4 received rates). "
           "Delay rule (GCC-style): drops one level when delay passes high × D or a frame misses, "
           "holds while delay rises, and steps up after a hold time when delay is below low × D. "
           "Both use only what DQN observes and were tuned on the 5 validation traces.", "",
           rules.markdown(), ""]
    (OUT / "report.md").write_text("\n".join(md))
    (OUT / "tables.tex").write_text(
        "% Auto-generated by report.py. Needs \\usepackage{booktabs}.\n\n"
        + "\n\n".join(t.latex() for t in tables) + "\n")
    print("Report written to", OUT.resolve())
    return OUT / "report.md"
