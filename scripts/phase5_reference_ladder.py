#!/usr/bin/env python3
"""Reference ladder for the Phase 5 paper: where the trained 8B agents sit.

Computes, from stored episodes only (no new model calls):

  1. The generator-prior reference: the answer `Family.prior_quantiles()` gives
     (the leaderboard's fallback before its -1 penalty), scored on every
     evaluation task. It ignores the data but knows the generator's prior,
     which no agent is shown, so it is a reference point and not a baseline
     an agent could reproduce.
  2. Task-paired differences of each Phase 5 arm (and seed) against it.
  3. A post-hoc widening diagnostic: every valid answer is scaled about its
     median by k and rescored. If widening closes the gap, the answers are
     informative but overconfident; if not, their medians are wrong.
  4. The Tier-5 ladder on dev seeds 0-24: references, frontier agents
     (Phase 4, `tools` harness, 20 turns) and the 8B arms (`code` harness,
     4 turns). The harnesses differ, so the ladder places agents on one
     scale; it is not a head-to-head comparison.
  5. Figure 1: (a) expected reward against reported width for a Gaussian
     belief under the three rewards; (b) the Tier-5 ladder.

    python scripts/phase5_reference_ladder.py [--out docs/assets] [--json runs/phase5/reference_ladder.json]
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
from scipy import stats as st  # noqa: E402

from pullgym import scoring  # noqa: E402
from pullgym.families import get_family  # noqa: E402
from pullgym.rl import OOD_V01_FAMILIES, OOD_V02_FAMILIES, TRAIN_FAMILIES  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase5_figure import COLOR, GRID, INK, INK2, _style  # noqa: E402

SLICES = {
    "id": ("id_calibrated", set(TRAIN_FAMILIES)),
    "v01": ("ood_calibrated", set(OOD_V01_FAMILIES)),
    "t5": ("ood_calibrated", set(OOD_V02_FAMILIES)),
    "neutral_v01": ("ood_neutral", set(OOD_V01_FAMILIES)),
    "neutral_t5": ("ood_neutral", set(OOD_V02_FAMILIES)),
    "test_v01": ("test_calibrated", set(OOD_V01_FAMILIES)),
    "test_t5": ("test_calibrated", set(OOD_V02_FAMILIES)),
}
KS = [1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 10.0]
FRONTIER = {  # Phase 4 directory -> display name (the nine models of the paper)
    "claude-sonnet-5.5": "Claude Sonnet 5.5", "claude-haiku-5.5": "Claude Haiku 5.5",
    "gpt-6.2-sol": "GPT-6.2 Sol", "gpt-6-luna": "GPT-6 Luna", "kimi-k3.1-pro": "Kimi-K3.1-Pro",
    "gemini-3.8-flash": "Gemini 3.8 Flash", "deepseek-v4.1-flash-eco": "DeepSeek-V4.1-Flash",
    "deepseek-v4-pro": "DeepSeek-V4-Pro", "glm-5.3-flash": "GLM-5.3-Flash",
}
B = 10_000


def arm_of(model: str) -> str:
    return "base" if model.endswith("base") else ("log_score" if "log_score" in model else "binary")


def boot(x: list[float], seed: int = 0) -> tuple[float, float, float]:
    """Mean and percentile-bootstrap 95% CI over tasks."""
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    ms = x[rng.integers(0, len(x), (B, len(x)))].mean(1)
    return float(x.mean()), float(np.quantile(ms, 0.025)), float(np.quantile(ms, 0.975))


def load_phase5(eval_root: Path, evaldir: str, fams: set[str]) -> list[dict]:
    rows = []
    for f in sorted((eval_root / evaldir).glob("draw*/*/*/verifier/details.json")):
        d = json.loads(f.read_text())
        if d["family"] not in fams:
            continue
        (q,) = d["quantities"].values()
        rows.append({"task": d["task"], "family": d["family"], "model": f.parts[-4],
                     "valid": bool(d["valid"]), "reward": float(d["reward"]),
                     "answer": q.get("answer"), "truth": q["truth"], "ref_sigma": q["ref_sigma"]})
    return rows


_PRIOR: dict[str, list[float]] = {}


def prior_reward(family: str, truth: float, ref_sigma: float) -> float:
    if family not in _PRIOR:
        fam = get_family(family)
        (_PRIOR[family],) = fam.prior_quantiles().values()
    return scoring.log_score_reward(_PRIOR[family], truth, ref_sigma)


def widened(row: dict, k: float) -> float:
    if not row["valid"] or row["answer"] is None:
        return row["reward"]  # invalid answers keep their fallback score
    a = row["answer"]
    m = a[2]
    return scoring.log_score_reward([m + k * (x - m) for x in a], row["truth"], row["ref_sigma"])


def per_task(rows: list[dict], key, value) -> dict[str, float]:
    acc = defaultdict(list)
    for r in rows:
        if key(r):
            acc[r["task"]].append(value(r))
    return {t: float(np.mean(v)) for t, v in acc.items()}


def frontier_tier5(phase4_root: Path) -> dict[str, dict[str, float]]:
    """{model_dir: {task: rew_all}} on Tier-5 dev seeds 0-24 (calibrated prompt)."""
    out: dict[str, dict[str, float]] = defaultdict(dict)
    for f in sorted(phase4_root.glob("*/*/verifier/details.json")):
        d = json.loads(f.read_text())
        if d["family"] in OOD_V02_FAMILIES and d["seed"] < 25:
            out[f.parts[-4]][d["task"]] = float(d["reward"])
    return out


def expected_rewards(ks: np.ndarray) -> dict[str, np.ndarray]:
    """Expected reward for a N(0,1) belief reporting a centred Gaussian of width k
    (sigma_ref = 1), by Gauss-Hermite quadrature: clipped log score, binary median
    tolerance, and 68%-coverage indicator."""
    z, w = np.polynomial.hermite_e.hermegauss(201)
    w = w / w.sum()
    log_score = []
    for k in ks:
        r = -0.5 * (z / k) ** 2 - np.log(k) + 0.5  # log N(z; 0, k) + log 1 + 1/2 log 2pi + 1/2
        log_score.append(float(np.sum(w * np.clip(r, scoring.REWARD_FLOOR, scoring.REWARD_CAP))))
    p_hit = 2 * st.norm.cdf(1.0) - 1  # |q50 - truth| <= sigma_ref: independent of k
    return {"log_score": np.array(log_score), "binary": np.full_like(ks, p_hit),
            "coverage": 2 * st.norm.cdf(ks) - 1}


def figure1(out: Path, ladder: list[tuple[str, str, float, float, float]]) -> None:
    _style()
    fig = plt.figure(figsize=(7.0, 2.75))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.0, 1.2], height_ratios=[1.0, 1.0],
                          hspace=0.14, wspace=0.95)
    ks = np.geomspace(0.1, 10, 241)
    er = expected_rewards(ks)

    ax1 = fig.add_subplot(gs[0, 0])
    ax1.plot(ks, er["log_score"], color=COLOR["log_score"], lw=1.8)
    ax1.axvline(1.0, color=INK2, lw=0.8, ls=":")
    ax1.set_xscale("log")
    ax1.set_ylim(-8, 0.8)
    ax1.set_ylabel("nats", fontsize=8)
    ax1.tick_params(labelbottom=False, labelsize=7)
    ax1.set_title("(a) Expected reward vs. width", loc="left", fontsize=9)
    ax1.text(1.25, -5.2, "log score:\nbest at the\nhonest width", fontsize=7, color=COLOR["log_score"])

    ax2 = fig.add_subplot(gs[1, 0], sharex=ax1)
    ax2.plot(ks, er["binary"], color=COLOR["binary"], lw=1.8, label="binary: flat")
    ax2.plot(ks, er["coverage"], color=INK2, lw=1.4, ls="--", label="coverage: wider wins")
    ax2.axvline(1.0, color=INK2, lw=0.8, ls=":")
    ax2.set_ylim(0, 1.08)
    ax2.set_ylabel("prob.", fontsize=8)
    ax2.tick_params(labelsize=7)
    ax2.set_xlabel("reported / honest width (log scale)", fontsize=8)
    ax2.legend(loc="lower right", fontsize=6.5, handlelength=1.6, borderaxespad=0.2)

    ax3 = fig.add_subplot(gs[:, 1])
    group_color = {"ref": INK2, "frontier": "#6b6a66", "base": COLOR["base"],
                   "binary": COLOR["binary"], "log_score": COLOR["log_score"]}
    ys = np.arange(len(ladder))[::-1]
    for y, (name, grp, m, lo, hi) in zip(ys, ladder):
        c = group_color.get(grp, INK)
        ax3.plot([lo, hi], [y, y], color=c, lw=1.6, solid_capstyle="butt")
        ax3.plot(m, y, "o", color=c, ms=4.2, mfc=c if grp != "ref" else "white", mew=1.2)
    ax3.set_yticks(ys)
    ax3.set_yticklabels([r[0] for r in ladder], fontsize=7)
    for lbl, (_, grp, *_rest) in zip(ax3.get_yticklabels(), ladder):
        lbl.set_color(group_color.get(grp, INK))
    prior_m = next(r[2] for r in ladder if r[0].startswith("generator prior"))
    ax3.axvline(prior_m, color=INK2, lw=0.8, ls=":")
    ax3.axvline(0.0, color=GRID, lw=0.8)
    ax3.set_xlabel("Tier-5 reward per task (nats; mean, 95% CI)", fontsize=8)
    ax3.tick_params(axis="x", labelsize=7)
    ax3.set_title("(b) Tier-5 reward ladder", loc="left", fontsize=9)
    ax3.grid(axis="y", visible=False)
    n_ref = sum(1 for r in ladder if r[1] == "ref")
    n_front = sum(1 for r in ladder if r[1] == "frontier")
    for edge in (n_ref, n_ref + n_front):
        ax3.axhline(len(ladder) - edge - 0.5, color=GRID, lw=0.8)
    tf = ax3.get_yaxis_transform()
    ax3.text(0.02, len(ladder) - 0.5 - 0.25, "references", va="top", fontsize=6.5,
             color=INK2, style="italic", transform=tf)
    ax3.text(0.02, len(ladder) - n_ref - 0.5 - 0.25, "frontier agents\n(tools, 20 turns)", va="top",
             fontsize=6.5, color=INK2, style="italic", transform=tf)
    ax3.text(0.98, len(ladder) - n_ref - n_front - 0.5 - 0.25, "Qwen3-8B\n(code, 4 turns)", ha="right",
             va="top", fontsize=6.5, color=INK2, style="italic", transform=tf)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"phase5_ladder.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def training_trend(train_root: Path) -> dict[str, dict[str, float]]:
    """Mean training reward in steps 101-125 vs 126-150 per run (is it still rising?)."""
    out = {}
    for d in sorted(train_root.iterdir()):
        f = d / "steps.jsonl"
        if not f.is_file():
            continue
        steps = [json.loads(line) for line in f.read_text().splitlines() if line.strip()]
        r = {s["step"]: s["reward_mean"] for s in steps}
        a = [r[i] for i in range(101, 126) if i in r]
        b = [r[i] for i in range(126, 151) if i in r]
        out[d.name] = {"steps_101_125": float(np.mean(a)), "steps_126_150": float(np.mean(b))}
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--eval", default="runs/phase5/eval")
    ap.add_argument("--phase4", default="runs/phase4/dev_calibrated")
    ap.add_argument("--train", default="runs/phase5/train")
    ap.add_argument("--out", default="docs/assets")
    ap.add_argument("--json", default="runs/phase5/reference_ladder.json")
    args = ap.parse_args(argv)
    eval_root, out = Path(args.eval), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    result: dict = {"prior_vs_arms": {}, "widening": {}, "ladder_t5": [], "training_trend": {}}

    for name, (evaldir, fams) in SLICES.items():
        rows = load_phase5(eval_root, evaldir, fams)
        prior = per_task(rows, lambda r: True, lambda r: prior_reward(r["family"], r["truth"], r["ref_sigma"]))
        sl = {"prior": boot(list(prior.values()))}
        one = {r["task"]: r for r in rows}  # truth and ref_sigma per task
        pm = [scoring.score_quantity(_PRIOR[r["family"]], r["truth"], r["ref_sigma"]) for r in one.values()]
        sl["prior_metrics"] = {"cov68": float(np.mean([m["covered68"] for m in pm])),
                               "cov95": float(np.mean([m["covered95"] for m in pm])),
                               "sharp_gm": float(np.exp(np.mean([np.log(m["sharpness"]) for m in pm])))}
        models = sorted({r["model"] for r in rows})
        groups = {"base": None, "binary": None, "log_score": None}
        groups.update({m: m for m in models if arm_of(m) != "base"})
        for g, m in groups.items():
            sel = (lambda r, g=g: arm_of(r["model"]) == g) if m is None else (lambda r, m=m: r["model"] == m)
            arm = per_task(rows, sel, lambda r: r["reward"])
            tasks = sorted(arm)
            sl[g] = {"mean": boot([arm[t] for t in tasks]),
                     "minus_prior": boot([arm[t] - prior[t] for t in tasks]), "n_tasks": len(tasks)}
        result["prior_vs_arms"][name] = sl
        wid = {}
        for g in ("log_score", "binary"):
            wid[g] = {str(k): float(np.mean(list(per_task(
                rows, lambda r, g=g: arm_of(r["model"]) == g, lambda r, k=k: widened(r, k)).values())))
                for k in KS}
        result["widening"][name] = wid
        if name == "t5":
            t5_rows, t5_prior = rows, prior

    front = frontier_tier5(Path(args.phase4))
    tasks = sorted(t5_prior)
    ladder = [("oracle reference", "ref", *boot([front["oracle"][t] for t in tasks])),
              ("generator prior (no data)", "ref", *boot([t5_prior[t] for t in tasks]))]
    frows = []
    for d, label in FRONTIER.items():
        f = front.get(d, {})
        common = [t for t in tasks if t in f]
        if common:
            frows.append((f"{label} (n={len(common)})", "frontier", *boot([f[t] for t in common])))
    ladder += sorted(frows, key=lambda r: -r[2])
    for g, label in (("base", "base"), ("log_score", "RL, log score"), ("binary", "RL, binary")):
        sel = lambda r, g=g: arm_of(r["model"]) == g  # noqa: E731
        arm = per_task(t5_rows, sel, lambda r: r["reward"])
        valid = np.mean([r["valid"] for r in t5_rows if sel(r)])
        ladder.append((f"{label} ({valid:.0%} valid)", g, *boot([arm[t] for t in tasks])))
    result["ladder_t5"] = ladder
    result["training_trend"] = training_trend(Path(args.train))
    figure1(out, ladder)
    Path(args.json).write_text(json.dumps(result, indent=1))

    for name, sl in result["prior_vs_arms"].items():
        pmx = sl["prior_metrics"]
        print(f"== {name}: generator prior {sl['prior'][0]:+.2f}  cov68 {pmx['cov68']:.1%}  "
              f"cov95 {pmx['cov95']:.1%}  sharp_gm {pmx['sharp_gm']:.1f}")
        for g, v in sl.items():
            if g not in ("prior", "prior_metrics"):
                m, lo, hi = v["minus_prior"]
                print(f"   {g:28s} mean {v['mean'][0]:+6.2f}  minus prior {m:+6.2f} [{lo:+.2f}, {hi:+.2f}]")
        for g, w in result["widening"][name].items():
            print(f"   widen {g:10s} " + "  ".join(f"k={k}:{v:+.2f}" for k, v in w.items()))
    print("== Tier-5 ladder")
    for name, grp, m, lo, hi in ladder:
        print(f"   {name:32s} {m:+6.2f} [{lo:+.2f}, {hi:+.2f}]")
    print("== training reward, steps 101-125 vs 126-150")
    for run, v in result["training_trend"].items():
        print(f"   {run:28s} {v['steps_101_125']:+.2f} -> {v['steps_126_150']:+.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
