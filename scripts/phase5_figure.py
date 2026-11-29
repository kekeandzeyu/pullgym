#!/usr/bin/env python3
"""Phase 5 figures: training dynamics of the 6 GRPO runs and the task-paired deltas.

Reads `runs/phase5/train/<run>/steps.jsonl` (one JSON line per training step)
and `runs/phase5/eval/` (scored episodes), and writes

  <out>/phase5_training.{png,pdf}  valid rate, zero-spread groups, KL per step
  <out>/phase5_deltas.{png,pdf}    log_score - binary and log_score - base,
                                   task-paired means with bootstrap 95% CIs

The paired numbers are computed exactly as in `scripts/phase5_analysis.py`
(mean over training seeds x draws per task, bootstrap over tasks).

    python scripts/phase5_figure.py [--train runs/phase5/train] [--eval runs/phase5/eval] \\
        [--out docs/assets]
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase5_analysis import GROUPS, arm_of, rl_reward  # noqa: E402

from pullgym.report import load_episodes  # noqa: E402
from pullgym.stats import paired_difference  # noqa: E402

# Light-mode reference palette (dataviz skill), validated all-pairs for 3 slots.
# Colour follows the entity: blue = log_score, orange = binary, aqua = base.
COLOR = {"log_score": "#2a78d6", "binary": "#eb6834", "base": "#1baf7a"}
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
LABEL = {"log_score": "log_score", "binary": "binary", "base": "base"}
SMOOTH = 10  # trailing window (steps) for the per-step curves


def _style() -> None:
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": GRID, "axes.labelcolor": INK2, "axes.titlecolor": INK,
        "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False,
        "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold",
        "legend.frameon": False,
    })


def load_runs(train_root: Path) -> dict[str, list[dict]]:
    """{run_name: [step dicts]} for every run directory with a steps.jsonl."""
    runs = {}
    for d in sorted(train_root.iterdir()):
        f = d / "steps.jsonl"
        if f.is_file():
            runs[d.name] = [json.loads(line) for line in f.read_text().splitlines() if line.strip()]
    return runs


def smooth(y: np.ndarray, k: int = SMOOTH) -> np.ndarray:
    """Trailing moving average (the first k-1 points average what exists so far)."""
    c = np.cumsum(np.insert(np.asarray(y, dtype=float), 0, 0.0))
    idx = np.arange(1, len(y) + 1)
    lo = np.maximum(idx - k, 0)
    return (c[idx] - c[lo]) / (idx - lo)


def rolling_median(y: np.ndarray, k: int = SMOOTH) -> np.ndarray:
    """Trailing moving median: robust to single-step spikes (used for the KL curve)."""
    y = np.asarray(y, dtype=float)
    out = np.full(len(y), np.nan)
    for i in range(len(y)):
        w = y[max(0, i - k + 1):i + 1]
        if np.isfinite(w).any():
            out[i] = np.nanmedian(w)
    return out


def kl_spikes(runs: dict[str, list[dict]], threshold: float = 1.0) -> list[tuple[str, int, float]]:
    """(run, step, kl_mean) for steps whose mean k3 KL exceeds `threshold` (typical: 0.02-0.1)."""
    return [(name, s["step"], s["kl_mean"]) for name, steps in runs.items() for s in steps
            if s.get("kl_mean", 0.0) > threshold]


def training_series(runs: dict[str, list[dict]], groups_per_step: int = 4) -> dict:
    """{metric: {arm: [(seed, steps, values)]}} for the plotted training metrics."""
    out: dict = {"valid": defaultdict(list), "zero": defaultdict(list), "kl": defaultdict(list)}
    for name, steps in runs.items():
        arm, seed = arm_of(name)
        x = np.array([s["step"] for s in steps])
        out["valid"][arm].append((seed, x, np.array([s["valid_rate"] for s in steps])))
        out["zero"][arm].append((seed, x, np.array([s["zero_std_groups"] for s in steps]) / groups_per_step))
        # A step with no gradient segments (every group had zero spread) logs KL 0: missing, not zero.
        out["kl"][arm].append((seed, x, np.array([s.get("kl_mean", 0.0) if s.get("segments", 1) else np.nan
                                                  for s in steps])))
    return out


def plot_training(series: dict, path_stem: Path, n_spikes: int = 0, n_steps: int = 0) -> None:
    panels = [
        ("valid", "Valid answers (rollouts)", "fraction of rollouts", (0, 1.02)),
        ("zero", "Groups with zero reward spread", "fraction of groups", (0, 1.02)),
        ("kl", "KL to the base model", "mean per-token k3 KL (log scale)", None),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.0), constrained_layout=True)
    for ax, (key, title, ylabel, ylim) in zip(axes, panels):
        for arm in ("binary", "log_score"):
            curves = sorted(series[key].get(arm, []))
            if not curves:
                continue
            sm = rolling_median if key == "kl" else smooth
            for _, x, y in curves:
                ax.plot(x, sm(y), color=COLOR[arm], lw=0.9, alpha=0.35, solid_capstyle="round")
            n = min(len(y) for _, _, y in curves)
            mean = np.nanmean([sm(y[:n]) for _, _, y in curves], axis=0)
            ax.plot(curves[0][1][:n], mean, color=COLOR[arm], lw=2.0, solid_capstyle="round",
                    label=f"{LABEL[arm]} (mean of {len(curves)} seeds)")
        if key == "kl":
            ax.set_yscale("log")
        ax.set_title(title, loc="left")
        ax.set_xlabel("training step")
        ax.set_ylabel(ylabel)
        if ylim:
            ax.set_ylim(*ylim)
        ax.margins(x=0.02)
    axes[0].legend(loc="lower right", fontsize=8)
    note = (f"Thin lines: individual training seeds. Valid and zero-spread curves are {SMOOTH}-step trailing "
            f"means, KL a {SMOOTH}-step trailing median. 4 tasks x 8 rollouts per step.")
    if n_spikes:
        note += (f"\nThe median hides {n_spikes} single-step KL spikes (mean KL > 1) among the {n_steps} "
                 "logged steps; see the text.")
    fig.text(0.0, -0.1 if n_spikes else -0.06, note, fontsize=7.5, color=INK2)
    for ext in ("png", "pdf"):
        fig.savefig(path_stem.with_suffix(f".{ext}"), dpi=200, bbox_inches="tight")
    plt.close(fig)


ROWS = [  # (set directory, group name, row label)
    ("id_calibrated", "ID (8 training families)", "ID, 8 training families"),
    ("ood_calibrated", "OOD v0.1 (4 families)", "Held-out v0.1"),
    ("ood_calibrated", "OOD v0.2 Tier 5 (4 families)", "Held-out Tier 5"),
    ("ood_neutral", "OOD v0.1 (4 families)", "Held-out v0.1, neutral prompt"),
    ("ood_neutral", "OOD v0.2 Tier 5 (4 families)", "Held-out Tier 5, neutral prompt"),
]
# (comparator arm, metric name, per-episode metric, filled marker?)
COMPARISONS = [
    ("binary", "rew_all", lambda r: r["reward"], True),
    ("base", "rew_all", lambda r: r["reward"], True),
    ("base", "rl_reward", rl_reward, False),
]


def paired_deltas(eval_root: Path) -> list[dict]:
    """One dict per (row, comparison): log_score - comparator, paired by task."""
    cache: dict[str, list[dict]] = {}
    out = []
    for set_name, group, label in ROWS:
        if set_name not in cache:
            rows, _ = load_episodes(eval_root / set_name)
            for r in rows:
                r["arm"], r["train_seed"] = arm_of(r["model"])
            cache[set_name] = rows
        g = [r for r in cache[set_name] if r["family"] in GROUPS[group]]
        per_task = defaultdict(lambda: defaultdict(list))
        for r in g:
            per_task[(r["family"], r["task"])][r["arm"]].append(r)
        for comp, metric, fn, filled in COMPARISONS:
            keys = [k for k, v in per_task.items() if "log_score" in v and comp in v]
            if len(keys) < 2:
                continue
            d = paired_difference([np.mean([fn(r) for r in per_task[k]["log_score"]]) for k in keys],
                                  [np.mean([fn(r) for r in per_task[k][comp]]) for k in keys])
            out.append({"row": label, "comparator": comp, "metric": metric, "filled": filled, **d})
    return out


def plot_deltas(deltas: list[dict], path_stem: Path) -> None:
    labels = list(dict.fromkeys(d["row"] for d in deltas))
    combos = list(dict.fromkeys((d["comparator"], d["metric"], d["filled"]) for d in deltas))
    offsets = np.linspace(-0.24, 0.24, len(combos)) if len(combos) > 1 else [0.0]
    fig, ax = plt.subplots(figsize=(7.2, 0.62 * len(labels) + 1.1), constrained_layout=True)
    ax.axvline(0.0, color=INK2, lw=1.0, zorder=1)
    for (comp, metric, filled), off in zip(combos, offsets):
        pts = [d for d in deltas if (d["comparator"], d["metric"]) == (comp, metric)]
        ys = [labels.index(d["row"]) + off for d in pts]
        xs = [d["mean"] for d in pts]
        ax.hlines(ys, [d["ci_lo"] for d in pts], [d["ci_hi"] for d in pts], color=COLOR[comp], lw=2.0, zorder=2)
        ax.scatter(xs, ys, s=42, zorder=3, color=COLOR[comp] if filled else SURFACE,
                   edgecolor=COLOR[comp], linewidth=1.6,
                   label=f"vs {comp}, {metric}")
        for d, y in zip(pts, ys):
            ax.annotate(f"{d['mean']:+.1f}", (d["ci_hi"], y), xytext=(4, 0), textcoords="offset points",
                        va="center", fontsize=7.5, color=INK2, zorder=4,
                        bbox={"boxstyle": "square,pad=0.1", "fc": SURFACE, "ec": "none"})
    ax.set_yticks(range(len(labels)), labels)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("log_score minus comparator, task-paired mean (95% bootstrap CI)")
    ax.set_title("log_score-trained Qwen3-8B vs binary-trained and untrained", loc="left")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=len(combos), fontsize=8)
    lo = min(d["ci_lo"] for d in deltas)
    hi = max(d["ci_hi"] for d in deltas)
    ax.set_xlim(min(lo, 0) - 0.5, hi + 1.6)
    for ext in ("png", "pdf"):
        fig.savefig(path_stem.with_suffix(f".{ext}"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--train", default="runs/phase5/train")
    ap.add_argument("--eval", default="runs/phase5/eval")
    ap.add_argument("--out", default="docs/assets")
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    _style()
    runs = load_runs(Path(args.train))
    if runs:
        spikes = kl_spikes(runs)
        plot_training(training_series(runs), out / "phase5_training", n_spikes=len(spikes),
                      n_steps=sum(len(v) for v in runs.values()))
        print(f"wrote {out / 'phase5_training'}.png/.pdf from {len(runs)} runs")
        for name, step, kl in spikes:
            print(f"  KL spike: {name} step {step}: mean k3 KL {kl:.3g}")
    if Path(args.eval).is_dir():
        deltas = paired_deltas(Path(args.eval))
        if deltas:
            plot_deltas(deltas, out / "phase5_deltas")
            print(f"wrote {out / 'phase5_deltas'}.png/.pdf ({len(deltas)} comparisons)")
            for d in deltas:
                print(f"  {d['row']:<34} log_score - {d['comparator']:<7} {d['metric']:<9} "
                      f"{d['mean']:+.2f} [{d['ci_lo']:+.2f}, {d['ci_hi']:+.2f}]  n={d['n']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
