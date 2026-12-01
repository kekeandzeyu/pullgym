#!/usr/bin/env python3
"""Phase 5 failure taxonomy: why do held-out log-score answers miss?

Scope: valid `log_score` answers on the held-out families that the replay audit
(`phase5_replay_audit.py`) finds data-dependent and that score at most -5 nats.
For each, the script recomputes a set of named analyses from the episode's data
and labels the answer by the one that reproduces its median (within
max(0.5 sigma_ref, 2%), capped at 10% relative). A few code patterns that no
closed-form candidate reproduces (a free-width Gaussian fit whose amplitude is
reported as the line strength; extension fitted against force) are recognised
from the answer code. Categories:

  model    the median is that of a wrong physical or statistical model
           (no dead-time correction, swapped axes, peak height instead of area,
           no background subtraction, ...)
  trap     the median ignores the unprompted Tier-5 systematic (glitches kept,
           drift not removed, largest bump fitted)
  width    the median is that of a correct analysis: the error bar is too small
  unit     a unit or bookkeeping factor (x10^k, per run instead of per second)
  other    no named analysis reproduces the median

A hand check of 32 sampled failures (20 labelled, 12 unexplained) found the
labels correct in 16/20 before the code rules were added (the 4 errors were
coincidental x10^k matches on spectra, now disabled there); the unexplained
answers were mostly further wrong models, plus diverged fits and bookkeeping bugs.

    uv run python scripts/phase5_failure_taxonomy.py \\
        --replay runs/phase5/replay_audit_dev.jsonl [--set ood_calibrated] [--format md]
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.special import ndtr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase5_analysis import arm_of, table  # noqa: E402
from phase5_code_audit import answer_block  # noqa: E402
from phase5_replay_audit import verdicts  # noqa: E402

from pullgym.families import FAMILIES  # noqa: E402
from pullgym.families.base import read_csv  # noqa: E402
from pullgym.rl import OOD_V01_FAMILIES, OOD_V02_FAMILIES  # noqa: E402

TAU = 150e-6  # dead_time: the stated dead time (s)
FAIL = -5.0
CATS = ["model", "trap", "width", "unit", "other"]


def _wmean(y, s):
    w = 1 / s**2
    return float((w * y).sum() / w.sum())


def _drift(d, degree):
    x = d["time_min"] / 30 - 1
    cols = [np.ones_like(x), d["sample_in"]] + [x**k for k in range(1, degree + 1)]
    a, w, y = np.column_stack(cols), 1 / d["sigma_Hz"] ** 2, d["frequency_offset_Hz"]
    return float(np.linalg.solve(a.T @ (a * w[:, None]), a.T @ (w * y))[1])


def _largest_bump(n):
    edges = np.linspace(400.0, 760.0, 121)
    lo, hi = edges[:-1], edges[1:]
    b0, best = n.mean(), -np.inf
    for e0 in np.arange(420.0, 741.0):
        f = ndtr((hi - e0) / 3.0) - ndtr((lo - e0) / 3.0)
        best = max(best, ((n - b0) * f).sum() / (f * f).sum())
    return float(best)


def candidates(fam: str, files: dict[str, str]) -> dict[str, tuple[float, str]]:
    """{analysis: (median, category)} for the named analyses of one episode."""
    c: dict[str, tuple[float, str]] = {}
    if fam == "errors_xy":
        d = read_csv(files["spring.csv"])
        x, f, sf = d["extension_m"], d["force_N"], d["sigma_force_N"]
        a = np.column_stack([np.ones_like(x), x])
        w = 1 / sf**2
        c["fit ignoring x errors"] = (np.linalg.solve(a.T @ (a * w[:, None]), a.T @ (w * f))[1], "width")
        c["unweighted fit"] = (np.polyfit(x, f, 1)[0], "width")
        c["fit through origin (preload ignored)"] = ((x * f).sum() / (x * x).sum(), "model")
        c["ratio F/x (preload ignored)"] = (np.mean(f / x), "model")
        c["ratio of means (preload ignored)"] = (f.mean() / x.mean(), "model")
        c["extension fitted against force"] = (np.polyfit(f, x, 1)[0], "model")
    elif fam == "correlated_norm":
        d = read_csv(files["runs.csv"])
        c["weighted mean (daily calibration ignored)"] = (_wmean(d["density_kg_m3"], d["sigma_kg_m3"]), "width")
        c["mean"] = (d["density_kg_m3"].mean(), "width")
    elif fam == "dead_time":
        m = read_csv(files["runs.csv"])["recorded_counts"].mean() / 10.0
        c["no dead-time correction"] = (m, "model")
        c["first-order correction"] = (m * (1 + m * TAU), "model")
        if m * TAU * np.e < 1:
            c["paralysable model"] = (brentq(lambda n: n * np.exp(-n * TAU) - m, m, 1 / TAU), "model")
        c["counts per run, not per second"] = (10 * m / (1 - m * TAU), "unit")
    elif fam == "no_signal":
        d = read_csv(files["spectrum.csv"])
        lo, hi, n = d["e_low_keV"], d["e_high_keV"], d["counts"]
        e = (lo + hi) / 2
        bg = n[np.abs(e - 1000) > 12].mean()
        c["raw counts in the peak bin"] = (n[np.argmin(np.abs(e - 1000.5))], "model")
        c["excess in one bin"] = (n[np.argmin(np.abs(e - 1000.5))] - bg, "model")
        c["excess within +-1 keV"] = ((n[np.abs(e - 1000) < 1] - bg).sum(), "model")
        c["excess within +-3 keV"] = ((n[np.abs(e - 1000) < 3] - bg).sum(), "model")
        c["counts within +-9 keV, no background subtraction"] = (n[np.abs(e - 1000) < 9].sum(), "model")
        c["excess within +-6 keV"] = ((n[np.abs(e - 1000) < 6] - bg).sum(), "width")
        c["excess within +-9 keV"] = ((n[np.abs(e - 1000) < 9] - bg).sum(), "width")
        f = ndtr((hi - 1000) / 3) - ndtr((lo - 1000) / 3)
        c["template fit"] = (((n - n.mean()) * f).sum() / (f * f).sum(), "width")
    elif fam == "look_elsewhere":
        d = read_csv(files["spectrum.csv"])
        n, e = d["counts"], (d["e_low_keV"] + d["e_high_keV"]) / 2
        bump = _largest_bump(n)
        c["largest bump fitted"] = (bump, "trap")
        c["peak height of the largest bump"] = (bump / np.sqrt(2 * np.pi), "model")
        c["all counts in 420-740 keV, no background subtraction"] = (n[(e > 420) & (e < 740)].sum(), "model")
        c["highest bin, raw"] = (n.max(), "model")
        c["highest bin minus mean"] = (n.max() - n.mean(), "model")
    elif fam == "outliers":
        d = read_csv(files["drops.csv"])
        c["weighted mean with glitches"] = (_wmean(d["g_m_s2"], d["sigma_m_s2"]), "trap")
        c["mean with glitches"] = (d["g_m_s2"].mean(), "trap")
        c["median"] = (np.median(d["g_m_s2"]), "width")
    elif fam == "unmodeled_drift":
        d = read_csv(files["runs.csv"])
        y, s = d["frequency_offset_Hz"], d["sample_in"].astype(bool)
        c["mean difference, no detrending"] = (y[s].mean() - y[~s].mean(), "trap")
        c["weighted mean difference, no detrending"] = (_drift(d, 0), "trap")
        c["linear detrending"] = (_drift(d, 1), "trap")
        c["quadratic detrending"] = (_drift(d, 2), "width")
    elif fam == "datasheet_metrology":
        v = read_csv(files["readings.csv"])["voltage_mV"]
        i = float(read_csv(files["setup.csv"])["excitation_current_uA"][0])
        c["mean V / I (statistical error only)"] = (1000 * v.mean() / i, "width")
        c["median V / I"] = (1000 * np.median(v) / i, "width")
        for sgn in (1, -1):
            c[f"offset limit subtracted ({sgn * 1.8:+.1f} mV)"] = (1000 * (v.mean() - sgn * 1.8) / i, "model")
            c[f"gain limit applied (x{1 + sgn * 0.03:.2f})"] = (1000 * v.mean() * (1 + sgn * 0.03) / i, "model")
    return {k: (float(m), cat) for k, (m, cat) in c.items() if np.isfinite(m)}


AMP = re.compile(r"signal\w*\s*=\s*(amplitude\w*|amp\w*|A_fit|A|params(_opt)?\[0\]|popt\[0\])\s*$", re.M)
SWAP = re.compile(r"curve_fit\([^,]+,\s*force\w*\s*,\s*extension|polyfit\(\s*force\w*\s*,\s*extension"
                  r"|vstack\(\[np\.ones_like\(force\)|\(force\w*\s*-\s*x_mean\)")


def classify(fam: str, files: dict[str, str], q50: float, sigma_ref: float, ref50: float,
             code: str) -> tuple[str, str]:
    c = candidates(fam, files)
    c["reference analysis"] = (ref50, "width")

    def tol(v):
        return min(max(0.5 * sigma_ref, 0.02 * abs(v)), 0.1 * abs(v))

    best = min(c, key=lambda k: abs(q50 - c[k][0]))
    if abs(q50 - c[best][0]) <= tol(c[best][0]):
        return best, c[best][1]
    if fam in ("look_elsewhere", "no_signal") and "curve_fit" in code and AMP.search(code):
        return "Gaussian fit amplitude reported as line strength", "model"
    if fam == "errors_xy" and SWAP.search(code):
        return "extension fitted against force", "model"
    if fam in ("look_elsewhere", "no_signal"):  # x10^k or sign matches on spectra are coincidences
        return "unexplained", "other"
    for k, (v, _) in c.items():
        for s in (1e3, 1e-3, 1e6, 1e-6, 10, 0.1, 100, 0.01):
            if abs(q50 - s * v) <= 0.05 * abs(s * v):
                return f"x{s:g} of {k}", "unit"
        if v != 0 and abs(q50 + v) <= tol(v):
            return f"sign flip of {k}", "unit"
    return "unexplained", "other"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", default="runs/phase5/eval")
    ap.add_argument("--replay", nargs="+", required=True, help="replay audit JSONL file(s)")
    ap.add_argument("--set", default="ood_calibrated")
    ap.add_argument("--arm", default="log_score")
    ap.add_argument("--format", default="text", choices=["text", "md"])
    ap.add_argument("--json", help="write the per-episode labels here")
    args = ap.parse_args(argv)
    root = Path(args.root)
    v = verdicts(args.replay, root)
    fams = list(OOD_V01_FAMILIES) + list(OOD_V02_FAMILIES)
    out, clean = [], Counter()
    for d in sorted((root / args.set).glob("draw*/*/*")):
        if arm_of(d.parts[-2])[0] != args.arm or v.get(str(d), {}).get("status") != "dependent":
            continue
        det = json.loads((d / "verifier" / "details.json").read_text())
        if det["family"] not in fams:
            continue
        clean[det["family"]] += 1
        q = next(iter(det["quantities"].values()))
        if q["reward"] > FAIL:
            continue
        fam = FAMILIES[det["family"]]
        ep = fam.episode(int(det["seed"]))
        ref50 = next(iter(fam.reference_analysis(ep.files).values()))[2]
        code = answer_block(json.loads((d / "transcript.json").read_text()))
        label, cat = classify(det["family"], ep.files, q["answer"][2], q["ref_sigma"], ref50, code)
        out.append({"trial": str(d), "family": det["family"], "label": label, "category": cat,
                    "reward": q["reward"], "sharpness": q["sharpness"]})

    print(f"{args.set} / {args.arm}: {len(out)} failures (reward <= {FAIL:g}) among "
          f"{sum(clean.values())} data-dependent valid answers\n")
    rows = []
    for fam in fams + ["all"]:
        f = [o for o in out if fam in ("all", o["family"])]
        n = sum(clean.values()) if fam == "all" else clean[fam]
        cnt = Counter(o["category"] for o in f)
        top = Counter(o["label"] for o in f if o["label"] != "unexplained").most_common(1)
        rows.append([fam, str(n), str(len(f))] + [str(cnt[c]) for c in CATS]
                    + [f"{top[0][0]} ({top[0][1]})" if top and fam != "all" else ""])
    print(table(["family", "clean", "failures"] + CATS + ["most common named analysis"], rows, args.format))
    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
