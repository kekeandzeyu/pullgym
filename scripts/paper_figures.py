#!/usr/bin/env python3
"""All three figures of the paper, from stored runs only (no model calls).

  phase5_ladder.pdf          Figure 1: expected reward vs. width, and the Tier-5 ladder
                             (delegates to `phase5_reference_ladder.py`, which also
                             refreshes runs/phase5/reference_ladder.json)
  phase5_results_audit.pdf   Figure 2: (a) task-paired log_score deltas on 5 dev and
                             2 secret-test sets, (b) the strict re-test with every
                             data-independent answer scored -12, (c) the replay audit
                             of held-out answers per training seed
  phase5_training.pdf        Figure 3: rollout validity, zero-spread groups and KL per
                             optimizer step for the six training runs

Inputs: runs/phase5/eval (scored episodes), runs/phase5/train (steps.jsonl),
runs/phase4/dev_calibrated (frontier episodes) and the replay audit outputs of
`phase5_replay_audit.py`. Fonts are embedded as TrueType (pdf.fonttype 42).

    uv run python scripts/paper_figures.py --out paper/tmlr/figures \\
        --replay runs/phase5/replay_audit_dev.jsonl runs/phase5/replay_audit_test.jsonl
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
import phase5_reference_ladder  # noqa: E402
from phase5_analysis import GROUPS, arm_of, rl_reward  # noqa: E402
from phase5_figure import (  # noqa: E402  # noqa: E402
    COLOR,
    INK2,
    SURFACE,
    _style,
    kl_spikes,
    load_runs,
    rolling_median,
    smooth,
    training_series,
)
from phase5_replay_audit import verdicts  # noqa: E402

from pullgym.stats import paired_difference  # noqa: E402

FONTS = {"pdf.fonttype": 42, "ps.fonttype": 42}
ROWS = [  # (set directory, group, label)
    ("id_calibrated", "ID (8 training families)", "ID (8 training families)"),
    ("ood_calibrated", "OOD v0.1 (4 families)", "Held-out v0.1"),
    ("ood_calibrated", "OOD v0.2 Tier 5 (4 families)", "Held-out Tier 5"),
    ("ood_neutral", "OOD v0.1 (4 families)", "Held-out v0.1, neutral"),
    ("ood_neutral", "OOD v0.2 Tier 5 (4 families)", "Held-out Tier 5, neutral"),
    ("test_calibrated", "OOD v0.1 (4 families)", "Test: held-out v0.1"),
    ("test_calibrated", "OOD v0.2 Tier 5 (4 families)", "Test: held-out Tier 5"),
]
AUDIT = [("dependent", "analyses the data", "#3d4a5c"),
         ("invented", "data-independent: invented numbers", "#c8455a"),
         ("other", "data-independent: typed or constant", "#e3a63b"),
         ("unresolved", "replay unresolved", "#c9c8c3")]


def _episodes(eval_root: Path, set_name: str, group: str, v: dict) -> list[dict]:
    """One row per scored episode of `set_name` in `group`, with its replay-audit verdict."""
    out = []
    for d in sorted((eval_root / set_name).glob("draw*/*/*")):
        det = d / "verifier" / "details.json"
        if not det.is_file():
            continue
        j = json.loads(det.read_text())
        if j["family"] not in GROUPS[group]:
            continue
        arm, seed = arm_of(d.parts[-2])
        valid = bool(j.get("valid"))
        out.append({"family": j["family"], "task": j["task"], "arm": arm, "train_seed": seed, "valid": valid,
                    "reward": j["reward"],
                    "audit": v.get(str(d), {"status": "unresolved", "invented": False}) if valid else None})
    return out


def _paired(rows: list[dict], a: str, b: str, fn) -> dict:
    per_task = defaultdict(lambda: defaultdict(list))
    for r in rows:
        per_task[(r["family"], r["task"])][r["arm"]].append(fn(r))
    keys = [k for k, x in per_task.items() if a in x and b in x]
    return paired_difference([np.mean(per_task[k][a]) for k in keys], [np.mean(per_task[k][b]) for k in keys])


def _strict(r: dict) -> float:
    if not r["valid"] or r["audit"]["status"] == "independent":
        return -12.0
    return rl_reward(r)


def _forest(ax, labels, series, xlabel, title):
    offs = np.linspace(-0.22, 0.22, len(series))
    ax.axvline(0.0, color=INK2, lw=0.9, zorder=1)
    for (name, color, filled, vals), off in zip(series, offs):
        ys = np.arange(len(labels)) + off
        ax.hlines(ys, [d["ci_lo"] for d in vals], [d["ci_hi"] for d in vals], color=color, lw=1.8, zorder=2)
        ax.scatter([d["mean"] for d in vals], ys, s=26, zorder=3, color=color if filled else SURFACE,
                   edgecolor=color, linewidth=1.3, label=name)
        for d, y in zip(vals, ys):
            ax.annotate(f"{d['mean']:+.1f}", (d["ci_hi"], y), xytext=(3, 0), textcoords="offset points",
                        va="center", fontsize=6.5, color=INK2)
    ax.set_yticks(range(len(labels)), labels, fontsize=7.5)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlabel(xlabel, fontsize=8)
    ax.tick_params(axis="x", labelsize=7)
    ax.set_title(title, loc="left", fontsize=9)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), fontsize=6.8, ncol=1, handletextpad=0.3)


def figure2(eval_root: Path, replay: list[str], out: Path) -> None:
    v = verdicts(replay, eval_root)
    cache, data = {}, []
    for set_name, group, label in ROWS:
        if (set_name, group) not in cache:
            cache[(set_name, group)] = _episodes(eval_root, set_name, group, v)
        data.append((label, cache[(set_name, group)]))
    labels = [lab for lab, _ in data]
    reward = lambda r: r["reward"]  # noqa: E731
    sa = [("vs. binary, rew_all", COLOR["binary"], True, [_paired(r, "log_score", "binary", reward) for _, r in data]),
          ("vs. base, rl_rew", COLOR["base"], False, [_paired(r, "log_score", "base", rl_reward) for _, r in data]),
          ("vs. base, rew_all", COLOR["base"], True, [_paired(r, "log_score", "base", reward) for _, r in data])]
    sb = [("vs. binary, strict rl_rew", COLOR["binary"], True,
           [_paired(r, "log_score", "binary", _strict) for _, r in data]),
          ("vs. base, strict rl_rew", COLOR["base"], True, [_paired(r, "log_score", "base", _strict) for _, r in data])]

    held = [r for r in cache[("ood_calibrated", "OOD v0.1 (4 families)")] +
            cache[("ood_calibrated", "OOD v0.2 Tier 5 (4 families)")] if r["valid"]]
    runs = [("base", None)] + [(a, s) for a in ("binary", "log_score") for s in ("0", "1", "2")]
    comp = []
    for arm, seed in runs:
        rs = [r for r in held if r["arm"] == arm and (seed is None or r["train_seed"] == seed)]
        cnt = defaultdict(int)
        for r in rs:
            st = r["audit"]["status"]
            cnt["invented" if r["audit"]["invented"] else ("other" if st == "independent" else st)] += 1
        comp.append((f"{arm}" if seed is None else f"{arm} s{seed}", len(rs),
                     {k: 100 * cnt[k] / len(rs) for k, _, _ in AUDIT}))

    _style()
    plt.rcParams.update(FONTS)
    fig = plt.figure(figsize=(10.4, 3.5))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.25, 0.95, 1.0], wspace=0.12)
    ax1, ax2, ax3 = (fig.add_subplot(gs[0, i]) for i in range(3))
    _forest(ax1, labels, sa, "log_score minus comparator (nats, 95% CI)", "(a) Task-paired differences")
    _forest(ax2, labels, sb, "data-independent answers scored as -12", "(b) Strict re-test")
    ax2.set_yticklabels([])
    y = np.arange(len(comp))
    left = np.zeros(len(comp))
    for key, name, color in AUDIT:
        w = np.array([c[2][key] for c in comp])
        ax3.barh(y, w, left=left, color=color, height=0.68, label=name, edgecolor=SURFACE, linewidth=0.6)
        left += w
    ax3.set_yticks(y, [f"{c[0]} (n={c[1]})" for c in comp], fontsize=7.5)
    ax3.yaxis.tick_right()
    ax3.invert_yaxis()
    ax3.set_xlim(0, 100)
    ax3.grid(axis="y", visible=False)
    ax3.set_xlabel("valid held-out answers, dev (%)", fontsize=8)
    ax3.tick_params(axis="x", labelsize=7)
    ax3.set_title("(c) Replay audit per training run", loc="left", fontsize=9)
    ax3.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), fontsize=6.8, ncol=1, handletextpad=0.3)
    fig.savefig(out / "phase5_results_audit.pdf", bbox_inches="tight")
    fig.savefig(out / "phase5_results_audit.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    for name, _, _, vals in sa + sb:
        print(f"  {name:28s} " + "  ".join(f"{d['mean']:+.2f}" for d in vals))
    for name, n, c in comp:
        print(f"  {name:14s} n={n:4d} " + "  ".join(f"{k} {c[k]:.1f}%" for k, _, _ in AUDIT))


def figure3(train_root: Path, out: Path) -> None:
    runs = load_runs(train_root)
    series = training_series(runs)
    n_spikes = len(kl_spikes(runs))
    _style()
    plt.rcParams.update(FONTS)
    panels = [("valid", "(a) Valid rollouts", "fraction of rollouts", (0, 1.02)),
              ("zero", "(b) Zero-spread groups", "fraction of 8-rollout groups", (0, 1.02)),
              ("kl", "(c) KL to the base model", "mean per-token k3 KL (log scale)", None)]
    fig, axes = plt.subplots(1, 3, figsize=(10.4, 2.7), constrained_layout=True)
    for ax, (key, title, ylabel, ylim) in zip(axes, panels):
        for arm in ("binary", "log_score"):
            curves = sorted(series[key].get(arm, []), key=lambda c: c[0])
            sm = rolling_median if key == "kl" else smooth
            for _, x, yv in curves:
                ax.plot(x, sm(yv), color=COLOR[arm], lw=0.8, alpha=0.35)
            n = min(len(yv) for _, _, yv in curves)
            mean = np.nanmean([sm(yv[:n]) for _, _, yv in curves], axis=0)
            ax.plot(curves[0][1][:n], mean, color=COLOR[arm], lw=2.0, label=f"{arm} (3 seeds)")
        if key == "kl":
            ax.set_yscale("log")
        ax.set_title(title, loc="left", fontsize=9)
        ax.set_xlabel("optimizer step", fontsize=8)
        ax.set_ylabel(ylabel, fontsize=8)
        ax.tick_params(labelsize=7)
        if ylim:
            ax.set_ylim(*ylim)
        ax.margins(x=0.02)
    axes[0].legend(loc="lower right", fontsize=7.5)
    fig.savefig(out / "phase5_training.pdf", bbox_inches="tight")
    fig.savefig(out / "phase5_training.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  training: {len(runs)} runs, {n_spikes} single-step KL spikes hidden by the 10-step median")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--eval", default="runs/phase5/eval")
    ap.add_argument("--train", default="runs/phase5/train")
    ap.add_argument("--phase4", default="runs/phase4/dev_calibrated")
    ap.add_argument("--replay", nargs="+",
                    default=["runs/phase5/replay_audit_dev.jsonl", "runs/phase5/replay_audit_test.jsonl"])
    ap.add_argument("--out", default="paper/tmlr/figures")
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(FONTS)
    print("Figure 1")
    _orig_style = phase5_reference_ladder._style

    def _style_fonts():
        _orig_style()
        plt.rcParams.update(FONTS)

    phase5_reference_ladder._style = _style_fonts
    phase5_reference_ladder.main(["--eval", args.eval, "--phase4", args.phase4, "--train", args.train,
                                  "--out", str(out)])
    print("Figure 2")
    figure2(Path(args.eval), args.replay, out)
    print("Figure 3")
    figure3(Path(args.train), out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
