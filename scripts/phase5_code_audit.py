#!/usr/bin/env python3
"""Phase 5 code audit: does a valid answer come from an analysis of the data?

For every *valid* evaluation episode, the audit reads the last code block that
writes the answer (`json.dump` / `write(`) and flags two degenerate strategies
that the scorer cannot see:

  fabricated  the code says it simulates or invents the data ("Simulate data
              since the file is not found", "placeholder values", ...). In 12/12
              hand-checked hits this was a real fabrication, usually after a
              guessed filename raised FileNotFoundError. A regex on comments
              misses silent fabrication, so the rate is a lower bound.
  constant    the same five quantiles (to 6 significant digits) are reported
              by the same training run on at least 3 different tasks of the
              same family. The data differ between tasks, so such an answer
              does not depend on the data. Typical case: a textbook value
              (g = 9.81) with a wide guessed interval, typed in.

(Typed-in numbers alone are not flagged: models often print a result in one
turn and copy it into the answer block in the next.)

It also reports, per family, coverage and reward of the flagged vs the
remaining valid answers, so per-family coverage can be read correctly (a wide
guess around a well-known constant can cover the truth without any analysis),
and a strict re-test of the arm comparison: `rl_reward` with every flagged
answer scored as invalid (-12), paired by task (mean over seeds x draws,
bootstrap over tasks) and at the seed level (exact permutation test).

    python scripts/phase5_code_audit.py [--root runs/phase5/eval] [--format md]
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase5_analysis import GROUPS, arm_of, seed_permutation_p, table  # noqa: E402

from pullgym.stats import paired_difference  # noqa: E402

FABRICATED = re.compile(
    r"(?i)\b(simulat\w*|synthetic|dummy|placeholder|hypothetical|example|mock|fake|sample)\s+"
    r"(input\s+)?(data|measurements?|readings?|values|counts|dataset|spectrum)\b"
    r"|not (available|accessible|provided)|(cannot|can't|unable to) (access|read|find|load)"
)
CODE_BLOCK = re.compile(r"```python\n(.*?)```", re.S)
CONSTANT_MIN_TASKS = 3


def answer_block(transcript: list[dict]) -> str:
    """The last assistant code block that writes a file (the answer), else the last block."""
    blocks = [b for m in transcript if m.get("role") == "assistant"
              for b in CODE_BLOCK.findall(m.get("content") or "")]
    writers = [b for b in blocks if "json.dump" in b or "write(" in b]
    return (writers or blocks or [""])[-1]


def is_fabricated(code: str) -> bool:
    return bool(FABRICATED.search(code))


def answer_key(answer: list[float]) -> tuple[str, ...]:
    return tuple(f"{v:.6g}" for v in answer)


def flag_constant(rows: list[dict], min_tasks: int = CONSTANT_MIN_TASKS) -> None:
    """Set row["constant"]: the run reported this exact answer on >= min_tasks distinct tasks
    of the family (in any draw)."""
    tasks = defaultdict(set)
    for r in rows:
        if r["valid"]:
            tasks[(r["model"], r["family"], r["answer_key"])].add(r["task"])
    for r in rows:
        r["constant"] = r["valid"] and len(tasks[(r["model"], r["family"], r["answer_key"])]) >= min_tasks
        r["flagged"] = r["valid"] and (r["fabricated"] or r["constant"])


def strict_rl_reward(r: dict) -> float:
    """The training reward (invalid -12, valid clipped at -10), with flagged answers as invalid."""
    if not r["valid"] or r["flagged"]:
        return -12.0
    return max(-10.0, r["reward"])


def load(root: Path, set_name: str) -> list[dict]:
    """One row per scored episode (valid or not) of `<root>/<set_name>/draw*/<model>/<task>`."""
    rows = []
    for d in sorted((root / set_name).glob("draw*/*/*")):
        det = d / "verifier" / "details.json"
        tr = d / "transcript.json"
        if not det.is_file():
            continue
        j = json.loads(det.read_text())
        valid = bool(j.get("valid"))
        q = next(iter(j["quantities"].values()), {}) if valid else {}
        code = answer_block(json.loads(tr.read_text())) if valid and tr.is_file() else ""
        arm, seed = arm_of(d.parts[-2])
        rows.append({
            "set": set_name, "draw": d.parts[-3], "family": j["family"], "task": j["task"],
            "model": d.parts[-2], "arm": arm, "seed": seed, "valid": valid, "reward": j["reward"],
            "covered68": q.get("covered68", 0.0), "answer_key": answer_key(q.get("answer", [])),
            "fabricated": valid and is_fabricated(code),
        })
    flag_constant(rows)
    return rows


def _pct(k: int, n: int) -> str:
    return f"{100 * k / n:.1f}%" if n else "-"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", default="runs/phase5/eval")
    ap.add_argument("--sets", default="id_calibrated,ood_calibrated,ood_neutral")
    ap.add_argument("--format", default="text", choices=["text", "md"])
    args = ap.parse_args(argv)
    root = Path(args.root)

    for set_name in [s for s in args.sets.split(",") if (root / s).is_dir()]:
        all_rows = load(root, set_name)
        rows = [r for r in all_rows if r["valid"]]
        print(f"\n## {set_name}  ({len(all_rows)} episodes, {len(rows)} valid)\n")
        lines = []
        for gname, fams in GROUPS.items():
            g = [r for r in rows if r["family"] in fams]
            keys = sorted({(r["arm"], r["seed"]) for r in g}, key=lambda k: (k[0], k[1]))
            for arm in sorted({k[0] for k in keys}):
                for seed in ["all"] + [s for a, s in keys if a == arm and s != "-"]:
                    rs = [r for r in g if r["arm"] == arm and (seed == "all" or r["seed"] == seed)]
                    if not rs:
                        continue
                    n = len(rs)
                    fab = sum(r["fabricated"] for r in rs)
                    hard = sum(r["constant"] for r in rs)
                    either = sum(r["fabricated"] or r["constant"] for r in rs)
                    lines.append([gname, arm if seed == "all" else f"  seed {seed}", str(n),
                                  _pct(fab, n), _pct(hard, n), _pct(either, n)])
        print(table(["set", "arm", "valid", "fabricated", "constant", "either"], lines, args.format))

        # Per family: coverage and reward with and without the flagged answers.
        lines = []
        for fam in sorted({r["family"] for r in rows}):
            for arm in ("base", "binary", "log_score"):
                rs = [r for r in rows if r["family"] == fam and r["arm"] == arm]
                if not rs:
                    continue
                flagged = [r for r in rs if r["fabricated"] or r["constant"]]
                clean = [r for r in rs if not (r["fabricated"] or r["constant"])]

                def cov(x):
                    return _pct(int(sum(r["covered68"] for r in x)), len(x))

                def rew(x):
                    return f"{sum(r['reward'] for r in x) / len(x):+.2f}" if x else "-"

                lines.append([fam, arm, str(len(rs)), _pct(len(flagged), len(rs)),
                              cov(rs), cov(flagged), cov(clean), rew(flagged), rew(clean)])
        print()
        print(table(["family", "arm", "valid", "flagged", "cov68 all", "cov68 flagged", "cov68 clean",
                     "rew flagged", "rew clean"], lines, args.format))

        # Strict re-test: flagged answers count as invalid.
        lines = []
        for gname, fams in GROUPS.items():
            g = [r for r in all_rows if r["family"] in fams]
            per_task = defaultdict(lambda: defaultdict(list))
            per_seed = defaultdict(lambda: defaultdict(list))
            for r in g:
                per_task[(r["family"], r["task"])][r["arm"]].append(strict_rl_reward(r))
                per_seed[r["arm"]][r["seed"]].append(strict_rl_reward(r))
            for a, b in (("log_score", "binary"), ("log_score", "base"), ("binary", "base")):
                keys = [k for k, v in per_task.items() if a in v and b in v]
                if len(keys) < 2:
                    continue
                d = paired_difference([np.mean(per_task[k][a]) for k in keys],
                                      [np.mean(per_task[k][b]) for k in keys])
                seeds = {arm: [float(np.mean(v)) for _, v in sorted(per_seed[arm].items())] for arm in (a, b)}
                p = (f"{seed_permutation_p(seeds[a], seeds[b]):.2f}"
                     if len(seeds[a]) >= 2 and len(seeds[b]) >= 2 else "-")
                lines.append([gname, f"{a} - {b}", str(d["n"]), f"{d['mean']:+.2f}",
                              f"[{d['ci_lo']:+.2f}, {d['ci_hi']:+.2f}]",
                              " ".join(f"{v:+.2f}" for v in seeds[a]), " ".join(f"{v:+.2f}" for v in seeds[b]), p])
        print()
        print(table(["set", "pair (strict rl_reward)", "tasks", "mean diff", "95% CI", "seeds a", "seeds b",
                     "perm p (a > b)"], lines, args.format))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
