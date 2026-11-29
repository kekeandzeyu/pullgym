"""CPU checks of the Phase 5 analysis, figure, code-audit and eval-driver scripts."""

import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

SCRIPTS = Path(__file__).parents[1] / "scripts"


def _load(name):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


analysis = _load("phase5_analysis")
audit = _load("phase5_code_audit")


# --- phase5_analysis -------------------------------------------------------------------

def test_trimmed_and_paired_trimmed_ignore_one_floor_outlier():
    x = [1.0] * 19 + [-20.0]
    assert analysis.trimmed(x) == pytest.approx(1.0)
    d = analysis.paired_trimmed([1.0] * 19 + [-20.0], [0.0] * 20, n_boot=500)
    assert d["n"] == 20 and d["mean"] == pytest.approx(1.0)
    assert d["ci_lo"] <= d["mean"] <= d["ci_hi"]


def test_gmean_skips_nonpositive():
    assert analysis.gmean([1.0, 100.0, 0.0, -1.0]) == pytest.approx(10.0)
    assert math.isnan(analysis.gmean([]))


# --- phase5_code_audit -------------------------------------------------------------------

@pytest.mark.parametrize("code", [
    "# Simulate data since the file is not found\nx = np.random.normal(0, 1, 10)",
    "# Create the answer with placeholder values since the data file was not found",
    "# the actual file is not accessible",
    "rows = synthetic data  # (sic)",
])
def test_fabrication_positive(code):
    assert audit.is_fabricated(code)


@pytest.mark.parametrize("code", [
    "samples = np.random.normal(mu, sigma, 10000)  # Monte Carlo propagation",
    "data = pd.read_csv('data/drops.csv')\nweights = 1 / data['sigma']**2",
    "boot = np.random.choice(idx, size=n, replace=True)",
])
def test_fabrication_negative(code):
    assert not audit.is_fabricated(code)


def test_answer_block_prefers_the_last_writer():
    t = [
        {"role": "assistant", "content": "```python\nprint(1)\n```"},
        {"role": "user", "content": "ok"},
        {"role": "assistant", "content": "```python\njson.dump(a, f)\n```"},
        {"role": "assistant", "content": "```python\n# Final answer already written to answer.json\n```"},
    ]
    assert "json.dump" in audit.answer_block(t)


def _row(model, task, answer, valid=True, fabricated=False, reward=-1.0):
    return {"model": model, "family": "outliers", "task": task, "valid": valid, "reward": reward,
            "answer_key": audit.answer_key(answer), "fabricated": fabricated}


def test_constant_answers_need_three_distinct_tasks():
    guess = [8.5, 9.0, 9.81, 10.6, 12.0]
    rows = [_row("m", f"t{i}", guess) for i in range(3)]
    rows += [_row("m", "t0", guess)]                       # same task again (another draw)
    rows += [_row("other", "t0", guess), _row("other", "t1", guess)]  # only 2 tasks
    rows += [_row("m", "t9", guess, valid=False)]          # invalid rows are never flagged
    audit.flag_constant(rows)
    assert [r["constant"] for r in rows] == [True, True, True, True, False, False, False]
    assert rows[0]["flagged"] and not rows[-1]["flagged"]


def test_strict_rl_reward():
    ok = {"valid": True, "flagged": False, "reward": -25.0}
    assert audit.strict_rl_reward(ok) == -10.0
    assert audit.strict_rl_reward({**ok, "reward": 0.3}) == 0.3
    assert audit.strict_rl_reward({**ok, "flagged": True}) == -12.0
    assert audit.strict_rl_reward({**ok, "valid": False}) == -12.0


def test_audit_end_to_end_on_a_fixture(tmp_path):
    root = tmp_path / "eval"
    for i, (model, fab) in enumerate([("qwen3-8b_log_score_mt_s0", False),
                                       ("qwen3-8b_binary_mt_s0", True)]):
        for t in range(2):
            d = root / "ood_calibrated" / "draw0" / model / f"outliers-dev-{t:05d}"
            (d / "verifier").mkdir(parents=True)
            ans = [1.0 + t, 2.0 + t, 3.0 + t, 4.0 + t, 5.0 + t]
            (d / "verifier" / "details.json").write_text(json.dumps({
                "family": "outliers", "task": d.name, "valid": True, "reward": -1.0 - i,
                "quantities": {"g": {"answer": ans, "covered68": 1.0}}}))
            code = ("# Simulate data since the file is not found\n" if fab else "") + "json.dump(a, f)"
            (d / "transcript.json").write_text(json.dumps(
                [{"role": "assistant", "content": f"```python\n{code}\n```"}]))
    rows = audit.load(root, "ood_calibrated")
    assert len(rows) == 4
    assert sum(r["flagged"] for r in rows) == 2
    assert all(r["flagged"] == r["fabricated"] for r in rows)
    assert audit.main(["--root", str(root), "--sets", "ood_calibrated"]) == 0


# --- phase5_figure ---------------------------------------------------------------------

def test_figure_helpers_and_training_plot(tmp_path):
    pytest.importorskip("matplotlib")
    fig = _load("phase5_figure")
    np.testing.assert_allclose(fig.smooth(np.array([1.0, 3.0, 5.0]), k=2), [1.0, 2.0, 4.0])
    rm = fig.rolling_median(np.array([0.1, np.nan, 1e13, 0.1, 0.1]), k=3)
    assert rm[-1] == pytest.approx(0.1) and rm[2] == pytest.approx((0.1 + 1e13) / 2)

    train = tmp_path / "train"
    for arm in ("binary", "log_score"):
        for seed in (0, 1):
            d = train / f"qwen3-8b_{arm}_mt_s{seed}"
            d.mkdir(parents=True)
            steps = [{"step": s, "valid_rate": 0.5, "zero_std_groups": s % 3, "segments": 8,
                      "kl_mean": 1e9 if s == 5 else 0.01} for s in range(1, 21)]
            (d / "steps.jsonl").write_text("\n".join(json.dumps(s) for s in steps))
    runs = fig.load_runs(train)
    assert len(fig.kl_spikes(runs)) == 4
    assert fig.main(["--train", str(train), "--eval", str(tmp_path / "none"), "--out", str(tmp_path)]) == 0
    assert (tmp_path / "phase5_training.png").is_file() and (tmp_path / "phase5_training.pdf").is_file()


# --- phase5_eval -----------------------------------------------------------------------

def test_eval_driver_validates_sets_and_secret_before_any_network_call(tmp_path, capsys):
    ev = _load("phase5_eval")
    assert ev.SETS["test"][4] == "test" and ev.SETS["ood"][4] == "dev"
    # Unreachable server: these must fail on argument checks, not on the network.
    server = ["--server", "http://127.0.0.1:9/v1", "--models", "m"]
    assert ev.main([*server, "--sets", "nope"]) == 2
    assert ev.main([*server, "--sets", "test"]) == 2
    assert ev.main([*server, "--sets", "test", "--secret-file", str(tmp_path / "missing")]) == 2
    err = capsys.readouterr().err
    assert "unknown --sets" in err and "--secret-file" in err
