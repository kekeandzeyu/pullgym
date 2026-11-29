#!/usr/bin/env python3
"""Phase 5 tables: base-mt vs binary-mt vs log_score-mt, paired by task.

Every row of `runs/phase5/eval/<set>_<variant>/draw<d>/<model>/...` is one
episode. Models are mapped to arms (`qwen3-8b-base` -> base, `*_binary_mt_s<k>`
-> binary, `*_log_score_mt_s<k>` -> log_score). For the paired tests, each arm's
score on a task is its mean over all training seeds and draws, so evaluation
sampling noise and seed noise are averaged before tasks are resampled. The
bootstrap (10k, fixed seed) runs over tasks.

Floor-clipped episodes (reward -20) dominate means, so every mean comes with a
median (`rew_med`) and a 10% trimmed mean (`rew_trim`), and the paired tables
add a 10% trimmed mean of the per-task differences with its own bootstrap CI.

    python scripts/phase5_analysis.py [--root runs/phase5/eval] [--format md]
"""

from __future__ import annotations

import argparse
import itertools
import re
import statistics as st
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import trim_mean

from pullgym.report import load_episodes
from pullgym.rl import OOD_V01_FAMILIES, OOD_V02_FAMILIES, TRAIN_FAMILIES
from pullgym.stats import paired_difference, summarize

ARM_RE = re.compile(r"_(binary|log_score)_mt_s(\d+)$")
GROUPS = {
    "ID (8 training families)": TRAIN_FAMILIES,
    "OOD v0.1 (4 families)": OOD_V01_FAMILIES,
    "OOD v0.2 Tier 5 (4 families)": OOD_V02_FAMILIES,
}
TIER1 = ("line_fit", "weighted_mean", "counting_rate")
PAIRS = [("log_score", "binary"), ("log_score", "base"), ("binary", "base")]
TRIM = 0.10  # fraction cut from each tail for the robust statistics


def trimmed(x) -> float:
    x = np.asarray(list(x), dtype=float)
    return float(trim_mean(x, TRIM)) if len(x) else float("nan")


def paired_trimmed(a, b, n_boot: int = 10_000, seed: int = 0) -> dict[str, float]:
    """10% trimmed mean of the paired differences a_i - b_i, with a bootstrap 95%
    CI over pairs (fixed seed, like `stats.paired_difference`)."""
    d = np.asarray(list(a), dtype=float) - np.asarray(list(b), dtype=float)
    out = {"n": len(d), "mean": trimmed(d), "ci_lo": float("nan"), "ci_hi": float("nan")}
    if len(d) >= 2:
        idx = np.random.default_rng(seed).integers(0, len(d), size=(n_boot, len(d)))
        boots = trim_mean(d[idx], TRIM, axis=1)
        out["ci_lo"], out["ci_hi"] = (float(v) for v in np.percentile(boots, [2.5, 97.5]))
    return out


def gmean(x) -> float:
    x = np.asarray([v for v in x if v > 0], dtype=float)
    return float(np.exp(np.log(x).mean())) if len(x) else float("nan")


def rl_reward(r: dict) -> float:
    """The reward the policy was trained on: invalid -12, valid clipped below at -10.

    Unlike the leaderboard `rew_all`, an invalid answer is never better than a
    valid one here, so this metric does not reward abstaining."""
    return max(-10.0, r["reward"]) if r["valid"] else -12.0


def seed_permutation_p(a: list[float], b: list[float]) -> float:
    """Exact one-sided permutation p-value that mean(a) > mean(b), over training
    seeds (3 vs 3 gives 20 splits, so the smallest possible p is 0.05)."""
    pool = a + b
    obs = np.mean(a) - np.mean(b)
    n = len(pool)
    diffs = []
    for c in itertools.combinations(range(n), len(a)):
        rest = [i for i in range(n) if i not in c]
        diffs.append(np.mean([pool[i] for i in c]) - np.mean([pool[i] for i in rest]))
    return float(np.mean([d >= obs - 1e-12 for d in diffs]))


def arm_of(model: str) -> tuple[str, str]:
    m = ARM_RE.search(model)
    if m:
        return m.group(1), m.group(2)
    return ("base", "-") if "base" in model else (model, "-")


def _f(v, pct=False, nd=3):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "-"
    return f"{100 * v:.1f}%" if pct else f"{v:+.{nd}f}" if nd == 3 else f"{v:.{nd}f}"


def table(header, lines, fmt):
    if fmt == "md":
        out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
        out += ["| " + " | ".join(l) + " |" for l in lines]
    else:
        w = [max(len(str(x)) for x in col) for col in zip(header, *lines)]
        out = ["  ".join(str(x).ljust(k) for x, k in zip(r, w)) for r in [header, *lines]]
    return "\n".join(out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="runs/phase5/eval")
    ap.add_argument("--format", default="text", choices=["text", "md"])
    args = ap.parse_args()
    root = Path(args.root)

    for set_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        rows, missing = load_episodes(set_dir)
        if not rows:
            continue
        for r in rows:
            r["arm"], r["train_seed"] = arm_of(r["model"])
        print(f"\n## {set_dir.name}  ({len(rows)} episodes, {missing} without verifier output)\n")
        for gname, fams in GROUPS.items():
            g = [r for r in rows if r["family"] in fams]
            if not g:
                continue
            print(f"### {gname}\n")
            # Pooled per arm, and per training seed (seed spread).
            lines = []
            by = defaultdict(list)
            for r in g:
                by[(r["arm"], "all")].append(r)
                by[(r["arm"], r["train_seed"])].append(r)
            for (arm, seed), rs in sorted(by.items(), key=lambda kv: (kv[0][0], kv[0][1] != "all", kv[0][1])):
                if seed != "all" and arm == "base":
                    continue
                s = summarize(rs)
                lines.append([
                    arm if seed == "all" else f"  seed {seed}", str(s["n"]), _f(s["valid_rate"], True),
                    _f(s.get("reward_mean")), _f(st.median(r["reward"] for r in rs)),
                    _f(trimmed(r["reward"] for r in rs)), _f(s.get("reward_valid_mean")), _f(s.get("cov68"), True), _f(s.get("cov95"), True),
                    _f(s.get("sharpness_gmean"), nd=2), _f(s.get("pinball_skill_clipped_mean")),
                ])
            print(table(["arm", "n", "valid", "rew_all", "rew_med", "rew_trim", "rew_v", "cov68", "cov95",
                         "sharp_g", "pinball"], lines, args.format))
            # Paired by task: mean over seeds x draws per arm.
            per_task = defaultdict(lambda: defaultdict(list))
            for r in g:
                per_task[(r["family"], r["task"])][r["arm"]].append(r)
            lines = []
            for a, b in PAIRS:
                keys = [k for k, v in per_task.items() if a in v and b in v]
                if len(keys) < 2:
                    continue
                for metric, fn in (
                    ("rew_all", lambda rs: np.mean([r["reward"] for r in rs])),
                    ("rl_reward", lambda rs: np.mean([rl_reward(r) for r in rs])),
                    ("valid", lambda rs: np.mean([r["valid"] for r in rs])),
                ):
                    d = paired_difference([fn(per_task[k][a]) for k in keys],
                                          [fn(per_task[k][b]) for k in keys])
                    pct = metric == "valid"
                    lines.append([f"{a} - {b}", metric, str(d["n"]), _f(d["mean"], pct),
                                  f"[{_f(d['ci_lo'], pct)}, {_f(d['ci_hi'], pct)}]"])
                    if metric == "rew_all":
                        t = paired_trimmed([fn(per_task[k][a]) for k in keys],
                                           [fn(per_task[k][b]) for k in keys])
                        lines.append([f"{a} - {b}", "rew_all, 10% trimmed diff", str(t["n"]),
                                      _f(t["mean"]), f"[{_f(t['ci_lo'])}, {_f(t['ci_hi'])}]"])
            # Valid-only pairing: tasks where both arms produced at least one valid answer
            # (selection-biased towards tasks the weaker arm can do; read with rew_all).
            vt = defaultdict(lambda: defaultdict(list))
            for r in g:
                if r["valid"]:
                    vt[(r["family"], r["task"])][r["arm"]].append(r["reward"])
            for a, b in PAIRS:
                keys = [k for k, v in vt.items() if a in v and b in v]
                if len(keys) < 2:
                    continue
                d = paired_difference([np.mean(vt[k][a]) for k in keys], [np.mean(vt[k][b]) for k in keys])
                lines.append([f"{a} - {b}", "rew_v (both valid)", str(d["n"]), _f(d["mean"]),
                              f"[{_f(d['ci_lo'])}, {_f(d['ci_hi'])}]"])
            if lines:
                print()
                print(table(["pair", "metric", "tasks", "mean diff", "95% CI"], lines, args.format))
            # Seed level: each training seed is one unit (the strictest test of the arm effect).
            lines = []
            for metric, fn in (("rew_all", lambda r: r["reward"]), ("rl_reward", rl_reward)):
                means = defaultdict(dict)
                for r in g:
                    means[r["arm"]].setdefault(r["train_seed"], []).append(fn(r))
                m = {a: [float(np.mean(v)) for _, v in sorted(d.items())] for a, d in means.items()}
                if "log_score" in m and "binary" in m and len(m["log_score"]) >= 2:
                    lines.append([metric, " ".join(_f(v) for v in m.get("base", [])),
                                  " ".join(_f(v) for v in m["binary"]), " ".join(_f(v) for v in m["log_score"]),
                                  f"{seed_permutation_p(m['log_score'], m['binary']):.3f}"])
            if lines:
                print()
                print(table(["metric", "base", "binary seeds", "log_score seeds", "perm p (log > bin)"],
                            lines, args.format))
            if fams == OOD_V02_FAMILIES:
                lines = []
                for fam in fams:
                    cells = [fam]
                    for arm in ("base", "binary", "log_score"):
                        s = summarize([r for r in g if r["family"] == fam and r["arm"] == arm])
                        cells.append(f"{_f(s['valid_rate'], True)} / {_f(s.get('cov68'), True)} / {_f(s.get('reward_valid_mean'), nd=1)}")
                    lines.append(cells)
                print()
                print(table(["family (valid / cov68 / rew_v)", "base", "binary", "log_score"], lines, args.format))
            print()
        # Width-inflation audit on ID Tier 1.
        t1 = [r for r in rows if r["family"] in TIER1]
        if t1:
            lines = []
            for model in sorted({r["model"] for r in t1}):
                cells = [model]
                for fam in TIER1:
                    sh = [r["sharpness"] for r in t1 if r["model"] == model and r["family"] == fam
                          and r["valid"] and r["sharpness"] > 0]
                    cells.append(" / ".join(f"{v:.2f}" for v in [*np.percentile(sh, [10, 50, 90]), gmean(sh)])
                                 if sh else "-")
                lines.append(cells)
            print("### Tier-1 sharpness p10 / median / p90 / geometric mean per model (should stay near 1.00)\n")
            print(table(["model", *TIER1], lines, args.format))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
