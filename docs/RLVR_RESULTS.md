# pullgym — Distributional RLVR (`log_score`) vs. Binary GRPO (`binary`) Results

> **Read §7 first.** §7 is the current (v0.2) result: multi-turn GRPO with 3 seeds per arm, 4 evaluation draws per held-out task, and a code audit of every valid answer.
> * §1–6 are earlier results, kept for reproducibility: single-turn Round 1/Round 2 training (v0.1, one seed per arm) and the Phase 2 diagnostic.
> * The closing "Mandatory Audits" section describes the Round 2 checkpoints.

## Positioning & Prior-Art Boundary

Recent calibration-aware RL papers (**RLCR**, **CAPO**, Brier-score GRPO) optimize proper scoring rules inside GRPO to calibrate a model's *scalar verbalized confidence* (*"I am 80% sure my final answer is right"*) on discrete QA or math correctness. `pullgym` studies a distinct setting: **procedural uncertainty propagation in code-writing scientific data-analysis agents**, testing whether proper distributional RLVR (`log_score_reward` over five continuous predictive quantiles `q025, q16, q50, q84, q975`) induces **code-level modeling changes** (reading calibration certificates from `apparatus_note.md`, propagating systematics/nuisance parameters, and avoiding unit/formula bugs in error bars) rather than overconfident point estimation or lazy global width inflation.

> **Scope note (§1–6 only):** These runs train and evaluate **single-turn Python code synthesis** (`scripts/train_grpo.py`, `src/pullgym/rl.py`) from full `apparatus_note.md` + CSV previews, executed in isolated read-only subprocesses with zero LLM judge. Transfer to multi-turn interactive `pullgym run-fast` / Harbor agents is tracked separately.

---

## Experimental Setup (RTX 4090 48 GB, 1,600 Total Evaluated Episodes)

We ran two controlled two-arm GRPO rounds from the exact same base model, dataset split, rollout budget, and evaluation parameters:

- **Base model:** `unsloth/Qwen3-8B-unsloth-bnb-4bit` (4-bit QLoRA, `r=32`, `alpha=32`, 87.3M trainable params, `enable_thinking=False`).
  - *Why `enable_thinking=False`?* A 20-episode OOD probe of `Qwen3-8B` with `enable_thinking=True` and `max_tokens=3072` truncated on `20/20` episodes (`0%` valid) before emitting a complete Python script.
- **Training split (8 families × 250 seeds = 2,000 episodes, `variant="calibrated"`):** `line_fit`, `weighted_mean`, `counting_rate`, `decay_background`, `peak_background`, `low_count_rate`, `voltmeter_gain`, `underestimated_errors`.
- **Held-out OOD test split (4 unseen systematic/boundary families × 25 seeds = 100 episodes):** `errors_xy`, `correlated_norm`, `dead_time`, `no_signal` — evaluated on both `calibrated` and `neutral` prompt variants (+ 120 ID eval episodes per model on `calibrated`).
- **Reward arms (strict `invalid_penalty < floor` invariant preserved):**
  - **Arm A (`binary`):** `+1.0` if valid and `|q50 − θ| ≤ 1.0 × σ_ref`, `0.0` if valid miss, `−1.0` if invalid/crash.
  - **Arm B (`log_score`):** `distributional_log_score_reward` with `floor = −10.0`, `cap = +5.0`, `invalid_penalty = −12.0`.
- **Two policy-shift regimes (both `150` steps, `num_generations=8`, `grad_accum=4`, `4,800` rollouts/arm):**
  - **Round 1 (conservative KL):** `lr=1e-5`, `beta=0.04`, `max_grad_norm=0.2` → small policy shift (`KL ≈ 0.011–0.012`).
  - **Round 2 (effective RLVR):** `lr=5e-5`, `beta=0.01`, `max_grad_norm=1.0` → full policy adaptation (`KL = 0.076` for `log_score_r2`, `0.058` for `binary_r2`; batch valid rate reached **`99.1%`** and **`98.9%`**).

![Round 2 RLVR Comparison & Audit](assets/rlvr_comparison.png)

---

## Full Quantitative Results

> **Valid-rate vs. fallback audit note (`docs/ROADMAP.md` §3):** Official `pullgym report` scores missing/invalid answers as `prior − 1` (`~ −3`), which is milder than a `−20` overconfident systematic miss. Every table below therefore reports **`valid%`**, **valid-only point accuracy (`|q50 − θ| ≤ σ_ref`)**, **valid-only coverage / pull width / sharpness / mean reward (`rew_v`)**, and **all-episode mean reward (`rew_all`)** side by side, followed by **paired valid-only intersections** with zero selection or fallback bias.

### 1. All 12 Families Combined (`calibrated`, `n = 220`)

| Model | Regime | Valid | Pt Acc (valid) | Pt Acc (all) | 68% Cov *(68%)* | 95% Cov *(95%)* | Pull Width *(1.0)* | Sharpness *(1.0)* | Reward (valid) | Reward (all) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `qwen3-8b-base` | Base | 57.3% | 40.5% | 23.2% | 38.1% | 54.0% | 3.33 | 1.00 | −6.721 | −5.449 |
| `qwen3-8b_binary_full` | R1 (`KL=0.012`) | 71.4% | 33.8% | 24.1% | 35.0% | 46.5% | 4.92 | 1.00 | −8.468 | −7.120 |
| `qwen3-8b_log_score_full` | R1 (`KL=0.011`) | 61.8% | 41.9% | 25.9% | 41.9% | 52.9% | 3.64 | 1.00 | −6.714 | −5.550 |
| `qwen3-8b_binary_full_r2` | R2 (`KL=0.058`) | **84.1%** | 47.6% | 40.0% | 52.4% | 66.5% | 2.32 | 1.00 | −4.977 | −4.786 |
| **`qwen3-8b_log_score_full_r2`** | **R2 (`KL=0.076`)** | 78.6% | **51.4%** | **40.5%** | **56.1%** | **72.3%** | **1.67** | **1.00** | **−3.450** | **−3.423** |

### 2. In-Distribution (8 Train Families, `calibrated`, `n = 120`) & Tier Breakdown

| Slice | Model | Valid | Pt Acc (valid) | 68% Cov | 95% Cov | Pull Width | Sharpness | Reward (valid) | Reward (all) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **ID All** (`n=120`) | `base` | 58.3% | 45.7% | 41.4% | 61.4% | 2.07 | 1.00 | −4.669 | −4.558 |
| | `binary_r2` | 98.3% | 63.6% | **63.6%** | 80.5% | 1.15 | 1.00 | −1.710 | −1.738 |
| | **`log_score_r2`** | **100.0%** | **64.2%** | 63.3% | **85.0%** | **1.14** | **1.00** | **−0.528** | **−0.528** |
| **Tier-1 Clean** (`line_fit`, `weighted_mean`, `counting_rate`, `n=45`) *(Lazy Inflation Audit)* | `base` | 77.8% | 51.4% | 54.3% | 71.4% | 1.66 | **1.00** | −3.796 | −4.035 |
| | `binary_r2` | 97.8% | 68.2% | 75.0% | 90.9% | 0.55 | 1.01 *(counting=10.0×)* | −0.632 | −0.745 |
| | **`log_score_r2`** | **100.0%** | **68.9%** | **73.3%** | **88.9%** | **0.77** | **1.00** *(all 3 ≈ 1.0×)* | **−0.181** | **−0.181** |
| **Tier-2 Nuisance** (`decay_bg`, `peak_bg`, `low_count_rate`, `n=45`) | `base` | 31.1% | 21.4% | 28.6% | 50.0% | 2.13 | 1.22 | −8.153 | −5.286 |
| | `binary_r2` | 97.8% | **63.6%** | **68.2%** | 93.2% | **0.95** | 0.97 | **−0.142** | **−0.162** |
| | **`log_score_r2`** | **100.0%** | 62.2% | 66.7% | **95.6%** | 1.03 | 1.13 | −0.337 | −0.337 |
| **Tier-3 ID Systematics** (`voltmeter_gain`, `underestimated_errors`, `n=30`) | `base` | 70.0% | 52.4% | 28.6% | 52.4% | 2.89 | 0.50 | −3.803 | −4.249 |
| | `binary_r2` | **100.0%** | 56.7% | 40.0% | 46.7% | 3.50 | 0.45 | −5.591 | −5.591 |
| | **`log_score_r2`** | **100.0%** | **60.0%** | **43.3%** | **63.3%** | **2.09** | **0.56** | **−1.336** | **−1.336** |

Per-family highlights at `100%` valid for **`log_score_r2`**:
- `line_fit`: `73.3%` cov68 / `93.3%` cov95, sharpness **`1.00`**, reward **`+0.040`**
- `counting_rate`: `93.3%` cov68 / `93.3%` cov95, sharpness **`1.03`**, reward **`−0.212`** (vs. `binary_r2`: sharpness **`10.04`**, reward `−1.511`)
- `peak_background`: `20% → 100%` valid, `0.0% → 73.3%` cov68 / `100.0%` cov95, sharpness **`0.96`**, reward **`−8.447 → −0.079`**
- `underestimated_errors`: `47% → 100%` valid, `14.3% → 53.3%` cov68 / `73.3%` cov95, pull width **`1.21`**, reward **`−0.389`** (vs. `binary_r2`: `−2.151`)
- `voltmeter_gain`: reward **`−2.283`** vs. `binary_r2` **`−9.031`** (**+6.75 reward gap** at identical `53.3%` point accuracy!)

### 3. Held-Out Out-of-Distribution (4 Unseen Families, `n = 100` per variant)

| Variant | Model | Valid | Pt Acc (valid) | Pt Acc (all) | 68% Cov *(68%)* | 95% Cov *(95%)* | Pull Width *(1.0)* | Sharpness *(1.0)* | Reward (valid) | Reward (all) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `calibrated` | `qwen3-8b-base` | 56.0% | **33.9%** | **19.0%** | 33.9% | **44.6%** | 14.76 | 1.41 | **−9.286** | **−6.518** |
| `calibrated` | `qwen3-8b_binary_full` (R1) | **68.0%** | 16.2% | 11.0% | 19.1% | 29.4% | 17.81 | 0.74 | −12.491 | −9.473 |
| `calibrated` | `qwen3-8b_log_score_full` (R1) | 55.0% | 21.8% | 12.0% | 30.9% | 38.2% | **7.91** | 1.15 | −10.150 | −7.047 |
| `calibrated` | `qwen3-8b_binary_full_r2` (R2) | 67.0% | 19.4% | 13.0% | 32.8% | 41.8% | 22.69 | 0.73 | −10.731 | −8.445 |
| `calibrated` | **`qwen3-8b_log_score_full_r2` (R2)** | 53.0% | 22.6% | 12.0% | **39.6%** | 43.4% | 18.95 | 0.66 | −10.065 | −6.896 |
| `neutral` | `qwen3-8b-base` | 53.0% | 15.1% | 8.0% | **37.7%** | **45.3%** | 8.44 | 1.46 | −9.533 | −6.463 |
| `neutral` | `qwen3-8b_binary_full` (R1) | 57.0% | 22.8% | 13.0% | 22.8% | 33.3% | 126.46 | 0.94 | −11.144 | −7.650 |
| `neutral` | `qwen3-8b_log_score_full` (R1) | **62.0%** | 25.8% | **16.0%** | 30.6% | 38.7% | 15.04 | 1.05 | −10.080 | −7.387 |
| `neutral` | `qwen3-8b_binary_full_r2` (R2) | 55.0% | **27.3%** | 15.0% | 32.7% | 41.8% | 15.16 | 0.62 | −10.422 | −7.530 |
| `neutral` | **`qwen3-8b_log_score_full_r2` (R2)** | 61.0% | 24.6% | 15.0% | 24.6% | 41.0% | **4.98** | 0.53 | **−7.878** | **−5.801** |

### 4. Head-to-Head Paired Valid Subsets (Zero Selection-Bias / Fallback Confounding)

| Paired Subset (`calibrated`) | Model | `n` | Pt Acc | 68% Cov *(±1σ SE)* | 95% Cov *(±1σ SE)* | Pull Width | Sharpness | Mean Reward |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Head-to-Head R2 (All)** | `binary_r2` | 152 | 52.6% | 54.6% ± 4.0% | 69.1% ± 3.7% | 2.03 | 1.00 | −4.068 |
| | **`log_score_r2`** | **152** | **55.3%** | **56.6% ± 4.0%** | **75.0% ± 3.5%** | **1.55** | **1.00** | **−2.701** |
| **Head-to-Head R2 (ID)** | `binary_r2` | 118 | 63.6% | **63.6% ± 4.4%** | 80.5% ± 3.6% | 1.15 | 1.00 | −1.710 |
| | **`log_score_r2`** | **118** | **64.4%** | 62.7% ± 4.5% | **84.7% ± 3.3%** | **1.15** | **1.00** | **−0.536** |
| **Head-to-Head R2 (OOD)** | `binary_r2` | 34 | 14.7% | 23.5% ± 7.3% | 29.4% ± 7.8% | 36.59 | 0.48 | −12.251 |
| | **`log_score_r2`** | **34** | **23.5%** | **35.3% ± 8.2%** | **41.2% ± 8.4%** | **14.61** | **0.64** | **−10.215** |
| **Paired Base + R2 (OOD)** | `base` | 19 | **21.1%** | 15.8% ± 8.4% | 21.1% ± 9.4% | 139.47 | 0.46 | −13.623 |
| | `binary_r2` | 19 | 15.8% | **31.6% ± 10.7%** | **36.8% ± 11.1%** | 103.78 | 0.44 | −10.578 |
| | **`log_score_r2`** | **19** | **21.1%** | **31.6% ± 10.7%** | **36.8% ± 11.1%** | **11.26** | **0.63** | **−9.399** |

---

### 5. Seed-Paired Inference (Re-analysis with `pullgym report --baseline`, harness `0.2.0.dev0`)

Sections 1–4 compare unpaired means and quote binomial SEs per arm. Every model was evaluated on the *same* dev seeds, so the right test is per task: paired bootstrap 95% CIs on reward differences and exact McNemar tests on coverage. The numbers below come from the saved trials in `runs/eval_runs/` and `runs/eval_runs_extra/`. Reproduce them with, for example:

```bash
cd runs/eval_runs
uv run pullgym report *_id_calibrated  --by model --truth-bins 1 --baseline qwen3-8b_binary_full_r2
uv run pullgym report *_ood_calibrated --by model --truth-bins 1 --baseline qwen3-8b_binary_full_r2
```

How to read the columns:

- `Δrew_all` uses every shared task, with an invalid answer scored as prior − 1, so it has no survivorship bias.
- The other columns use only tasks both models answered validly (`n_valid`).
- `+/−` counts tasks covered at 68% by only the first model / only the second.

| Comparison | Slice | `n_all` | Δrew_all [95% CI] | `n_valid` | Δrew_v [95% CI] | Δcov68 (+/−, McNemar p) | Δpinball skill (clipped) |
| :--- | :--- | ---: | :--- | ---: | :--- | :--- | :--- |
| `log_score_r2` − `binary_r2` | ID, calibrated | 120 | **+1.21 [+0.53, +2.02]** | 118 | **+1.17 [+0.49, +1.98]** | −0.8 ± 2.8 pt (5/6, p=1.0) | **+0.58 [+0.24, +1.03]** |
| `log_score_r2` − `base` | ID, calibrated | 120 | **+4.03 [+3.06, +5.10]** | 70 | **+3.69 [+2.04, +5.46]** | **+12.9 ± 5.3 pt (12/3, p=0.035)** | **+3.97 [+2.26, +5.77]** |
| `binary_r2` − `base` | ID, calibrated | 120 | **+2.82 [+1.49, +4.16]** | 69 | +1.85 [−0.35, +4.01] | +13.0 ± 6.1 pt (14/5, p=0.064) | **+3.45 [+1.78, +5.23]** |
| `log_score_r2` − `binary_r2` | OOD, calibrated | 100 | +1.55 [−0.33, +3.41] | 34 | +2.04 [−1.00, +5.02] | +11.8 ± 10.8 pt (9/5, p=0.42) | +1.97 [−0.81, +4.84] |
| `log_score_r2` − `base` | OOD, calibrated | 100 | −0.38 [−2.45, +1.77] | 33 | +2.49 [−1.81, +6.64] | +12.1 ± 10.3 pt (8/4, p=0.39) | +2.30 [−0.90, +5.49] |
| `log_score_r2` − `binary_r2` | OOD, neutral | 100 | +1.73 [−0.01, +3.44] | 32 | +0.47 [−2.99, +3.98] | −12.5 ± 9.6 pt (3/7, p=0.34) | −1.44 [−3.82, +0.76] |

Bold marks intervals that exclude zero. Conclusions:

1. **In distribution, `log_score` beats `binary`, and the gain is in interval width and tails.**
   - The reward and pinball-skill gains are significant. Pinball skill is a proper score that GRPO did not optimize, so the reward gain is not an artefact of the piecewise-Gaussian log-density.
   - Coverage is unchanged, which is what a proper score predicts once both policies centre their intervals equally well.
2. **OOD transfer is not significant in any comparison with one evaluation draw per task.** §6.2 revises this: with two draws per task, `log_score_r2` beats `binary_r2` OOD, but not the base model.
   - The `+11.8` pt paired-valid cov68 gain in §4 rests on 9 vs 5 discordant tasks, and 18 of its 34 pairs are `dead_time`.
   - On `neutral` OOD the coverage difference has the opposite sign.
   - The `dead_time` code-level example in the audits below is a real qualitative change, but one family's anecdote is not evidence of transfer.
3. **One training run per arm.** Run-to-run variance under GRPO is not measured, so even the ID result needs replication with at least 3 seeds per arm (v0.2 Phase 5).

## 6. Phase 2: Zero-Retraining Multi-Turn Diagnostic of the Round 2 Checkpoints (harness `0.2.0.dev0`)

This section uses the same 4-bit base model (`unsloth/Qwen3-8B-unsloth-bnb-4bit`) and the same Round 2 LoRA adapters, with Round 2 decoding: `temperature=0.7, top_p=0.8, top_k=20, presence_penalty=1.0, seed=42, enable_thinking=False`, 2,048 tokens per turn. It was served by vLLM 0.34 on one A100-40GB, on the same evaluation seeds. There was no retraining.

- **2A, same-prompt repair** (`scripts/phase2_repair.py`).
  - Turn 1 is exactly the Round 2 single-turn prompt (apparatus note + CSV previews).
  - If the script crashes or `answer.json` fails the public schema check, the policy sees its own STDOUT/STDERR (400-character head + 800-character tail), the turn number and `answer_status`, and may resubmit, up to 3 turns. It never sees anything derived from the truth.
  - Every episode is run once and scored after turn 1 (K=1) and after the last turn (K=3), so the K=1 vs K=3 comparison is exactly paired.
- **2B, harness transfer:** the standard `pullgym run-fast --tool-mode code --max-turns 5`. The first turn contains no apparatus note and no data previews; the agent must open the files itself.

Reproduce the tables with `python scripts/phase2_analysis.py --phase2 runs/phase2`.

### 6.1 Validity (valid answers out of 100 OOD tasks or 120 ID tasks)

| Set | Model | Round 2 (1 turn) | 2A K=1 (re-draw) | 2A K=3 (repair) | 2B `run-fast` (5 turns, no previews) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| ID, calibrated | `base` | 70 | 71 | 100 | 64 |
| | `binary_r2` | 118 | 120 | 120 | 85 |
| | `log_score_r2` | 120 | 120 | 120 | 55 |
| OOD, calibrated | `base` | 56 | 53 | 72 | 74 |
| | `binary_r2` | 67 | 68 | 75 | 52 |
| | `log_score_r2` | 53 | 58 | 81 | 69 |
| OOD, neutral | `base` | 53 | 48 | 66 | 76 |
| | `binary_r2` | 55 | 47 | 68 | 87 |
| | `log_score_r2` | 61 | 74 | 93 | 61 |

### 6.2 Findings

1. **Evaluation sampling noise is as large as the effects being claimed.**
   - Turn 1 of 2A is a fresh draw of the Round 2 evaluation. Only 10–55% of first turns are textually identical (newer vLLM numerics), but no paired K=1 vs Round 2 difference is significant, so the setup reproduces Round 2 in distribution.
   - Between the two draws, the *same* model on the *same* task flips between valid and invalid on **15–37%** of OOD tasks, with a per-task reward SD of about **6**.
   - Example: `log_score_r2` on neutral OOD is 61 valid in Round 2 and 74 in the re-draw (19 vs 6 discordant tasks).
   - **A single draw per task is therefore not enough to compare checkpoints.** Phase 5 must evaluate each task several times (≥4) and average per task before pairing.
2. **With two draws per task, `log_score_r2` beats `binary_r2` OOD, but not the base model.** Averaging the Round 2 draw and the 2A K=1 draw per task (single-turn, all-episode reward):

   | Comparison | OOD calibrated | OOD neutral |
   | :--- | :--- | :--- |
   | `log_score_r2` − `binary_r2` | **+2.02 [+0.49, +3.53]** | **+1.55 [+0.17, +2.91]** |
   | `log_score_r2` − `base` | +0.28 [−1.24, +1.80] | +0.14 [−1.35, +1.61] |
   | `binary_r2` − `base` | **−1.74 [−3.37, −0.11]** | −1.41 [−2.85, +0.04] |

   This revises §5. The OOD difference between the arms is real at two draws, but it comes from binary RL *hurting* transfer, not from log-score RL *improving* it. The accurate claim is: **log-score RLVR improves ID calibration while leaving OOD performance at the base model's level; binary RLVR improves ID validity but degrades OOD** (significant on the calibrated prompt, borderline on neutral).
3. **Repair raises validity, but the repaired answers are mostly confidently wrong.**
   - Up to 3 repair turns add **+19 to +24 points** of OOD validity. They fix most turn-1 crashes for `log_score_r2` (17/30 calibrated, 19/22 neutral) and few for `binary_r2` (5/28, 17/47).
   - All-episode reward nevertheless *drops* by **0.85–1.66** (every CI excludes 0). A repaired answer on an unfamiliar OOD task scores far below the fallback an invalid answer receives (prior − 1, about −3.5):

     | Model | Repaired answers' median reward | Their cov68 | Share at the −20 floor |
     | :--- | ---: | ---: | ---: |
     | `base` | −20 / −15 | 26% / 22% | 58% / 50% |
     | `binary_r2` | −20 / −7.6 | 29% / 24% | 71% / 48% |
     | `log_score_r2` | **−2.4 / −2.2** | **48% / 47%** | **39% / 26%** |

     (calibrated / neutral OOD)
   - `log_score_r2` is the arm whose repaired answers are closest to honest.
   - Consequence for reporting: any harness change that raises validity can *lower* `rew_all` under the current invalid-answer fallback. Always read `valid%`, the paired valid-only metrics and `rew_all` together.
4. **The trained adapters do not transfer to the zero-preview `run-fast` harness in distribution.**
   - ID validity under 2B falls to 55/120 for `log_score_r2` and 85/120 for `binary_r2`, against 120/120 for both with the training prompt.
   - The failing episodes use all 5 turns. They guess column names that the training prompt used to show (`KeyError: 'time_intervals'`), then end with NaN answers (16), no answer file (14), tied quantiles (8) or malformed JSON (8).
   - The base model, never specialised to the preview prompt, loses much less (64 vs 71).
   - On OOD under 2B, the valid answers of `log_score_r2` are far better calibrated than those of `binary_r2`: **cov68 60.9% vs 32.7%**, with 14 vs 0 discordant tasks and McNemar p = 1.2×10⁻⁴ on the 33 tasks both answered. Its lower validity still leaves all-episode reward even (−1.76 [−3.48, +0.02]).
5. **Implications for Phase 5.**
   - Train multi-turn in the `run-fast` format (`prompt_style="run_fast"`). Adapters trained on the preview prompt learn to depend on it.
   - Evaluate with ≥4 draws per task.
   - Keep the RL invalid penalty (−12) below the floor (−10), so a crash never beats a wide honest interval during training.
   - Report `rew_all` together with `valid%` and the paired valid-only metrics. Under the leaderboard's milder fallback, higher validity can lower `rew_all`.

### 6.3 First Look: the Round 2 Checkpoints on the New Tier-5 Families

These are the same checkpoints on `outliers`, `unmodeled_drift`, `look_elsewhere` and `datasheet_metrology` (25 dev seeds each, `calibrated`, one draw). None of these families was seen in training, and none existed when the checkpoints were trained.

| Harness | Model | Valid | cov68 [Wilson 95%] | cov95 | Pull width | `rew_v` | `rew_all` |
| :--- | :--- | ---: | :--- | ---: | ---: | ---: | ---: |
| 2A K=3 (previews, 3 turns) | `base` | 88% | 30.7% [22%, 41%] | 45.5% | 3.75 | −7.65 | −6.94 |
| | `binary_r2` | 94% | 46.8% [37%, 57%] | 59.6% | 2.49 | −6.74 | −6.48 |
| | `log_score_r2` | 91% | 39.6% [30%, 50%] | 49.5% | 5.53 | −9.12 | −8.50 |
| 2B `run-fast` (5 turns) | `base` | 31% | 22.6% [11%, 40%] | 41.9% | 62.7 | −11.16 | −5.61 |
| | `binary_r2` | 83% | 42.2% [32%, 53%] | 48.2% | 14.0 | −10.25 | −9.22 |
| | `log_score_r2` | 58% | 37.9% [27%, 51%] | 44.8% | 4.35 | −8.06 | −6.31 |

The calibrated reference scores about 0 on these families, and a frontier model's valid answers match it on Tiers 1–4.

- **Tier 5 is far from solved by an 8B model.** Every arm is badly overconfident, and no difference between the arms in `rew_all` is significant against `base`. The one exception is `binary_r2` − `base` under `run-fast`, at −3.61 [−5.46, −1.75], which is driven by validity.
- **Per family under 2A K=3:**
  - `unmodeled_drift` is the hardest. The trained arms cover 13–17% at 68%, against 33% for `base`, with `rew_all` of −10.5 and −12.9 against −4.5. They reproduce the trained "difference of means / plain fit" habit without checking residuals.
  - On `outliers`, both RL arms emit the same weighted-mean script (cov68 40%, reward −2.67).
  - `datasheet_metrology` separates the arms in the opposite direction from Tiers 1–3: `binary_r2` reaches 61% cov68 and −2.3 reward, against 50% and −8.8 for `log_score_r2`. This rests on 25 seeds and one draw.
- This is the headroom Tier 5 was built for. The v0.2 frontier matrix (Phase 4) will show whether larger models detect unannounced glitches and drift, and the Phase 5 arms will be evaluated on these families as `OOD_V02`.


## 7. Phase 5: Multi-Turn GRPO, 3 Seeds per Arm (harness `0.2.0.dev0`)

### 7.1 Setup

**Training.** Qwen3-8B (4-bit, LoRA rank 32), with 150 steps per run. Each step has 4 tasks × 8 rollouts, drawn from the 8 training families (seeds ≥ 100,000). Each reward arm is trained with 3 seeds.

* **Rollouts:** they use the exact `pullgym run-fast --tool-mode code` loop.
  * 4 turns of at most 1,280 tokens each.
  * STDOUT and STDERR cut to their first 400 and last 800 characters.
  * A schema-only `answer_status` after every turn.
* **Model server:** vLLM, with a chat template that keeps assistant history prefix-consistent, so the model is trained on exactly the tokens it saw.
* **Loss:** Dr. GRPO.
  * Advantages are mean-centred and std-scaled within each group, so both arms train at the same advantage scale.
  * Token losses are summed and divided by a constant.
  * KL coefficient 0.01, learning rate 5e-5.
* **Arms:** the only difference is the reward.
  * `binary`: +1 if |q50 − truth| ≤ σ_ref, otherwise 0. An invalid answer gets −1.
  * `log_score`: the clipped log score, with floor −10. An invalid answer gets −12.
* **Hardware and time:** two A100-40GB. Training took 33 GPU-hours (3.9–7.8 h per run), and evaluation 4.5 h.

**Evaluation.** Plain `run-fast` against the same server, with the training harness, temperature 0.7 and dev seeds.
* 8 training families × 15 tasks, 2 draws (calibrated prompt).
* 8 held-out families × 25 tasks, 4 draws each, on both the calibrated and the neutral prompt: v0.1 OOD (`errors_xy`, `correlated_norm`, `dead_time`, `no_signal`) and Tier 5.
* 12,880 scored episodes in total, with 0 infrastructure failures.

Reproduce:
* Tables: `python scripts/phase5_analysis.py`
* Figures: `python scripts/phase5_figure.py`
* Code audit (§7.5): `python scripts/phase5_code_audit.py`

![Training dynamics](assets/phase5_training.png)

**Statistics.**
* **Pairing:** each arm's score on a task is its mean over 3 seeds × all draws. The bootstrap resamples tasks.
* **Seed-level test:** an exact one-sided permutation test (`log_score` > `binary`) over the 6 training runs. With 3 vs 3 runs, the smallest possible p is 0.05 (0.10 two-sided).
* **Metrics:**
  * `rew_all` is the leaderboard score. An invalid answer scores the prior fallback minus 1, about −3.5.
  * `rl_reward` is the training objective. An invalid answer scores −12, and valid answers are clipped at −10.

### 7.2 Results (calibrated prompt; the neutral prompt agrees, see the tables)

**Arm summaries, all seeds pooled** (each cell: valid / cov68 / mean `rew_all`):

| Set | base | binary-mt | log_score-mt |
|---|---|---|---|
| ID (8 training families) | 29% / 4% / −8.34 | 99% / 27% / −11.48 | 97% / 52% / **−3.67** |
| OOD v0.1 (4 families) | 41% / 35% / −6.45 | 95% / 10% / −15.30 | 92% / 25% / −9.85 |
| OOD Tier 5 (4 families) | 23% / 20% / −5.42 | 93% / 33% / −10.05 | 92% / 45% / −6.13 |

**`log_score` − `binary`, paired by task** (mean difference [95% bootstrap CI]):

| Set | `rew_all` | `rl_reward` | `rew_v`, both arms valid | seed permutation p |
|---|---|---|---|---|
| ID | **+7.82 [+6.86, +8.77]** | +3.42 [+2.96, +3.89] | +7.89 [+6.94, +8.90] | **0.05** |
| OOD v0.1 | **+5.45 [+4.72, +6.16]** | +1.82 [+1.51, +2.12] | +5.49 [+4.80, +6.17] | 0.10 |
| OOD Tier 5 | **+3.92 [+3.12, +4.72]** | +1.60 [+1.21, +1.98] | +4.19 [+3.34, +5.02] | **0.05** |
| OOD v0.1, neutral prompt | +4.83 [+3.92, +5.73] | +1.97 [+1.63, +2.32] | +5.27 [+4.36, +6.20] | 0.10 |
| OOD Tier 5, neutral prompt | +4.37 [+3.55, +5.20] | +2.00 [+1.63, +2.37] | +4.59 [+3.71, +5.49] | **0.05** |

* On ID and Tier 5, every `log_score` seed beats every `binary` seed, on both prompts.
* On OOD v0.1, the best `binary` seed (seed 2: −10.87) edges out the worst `log_score` seed (seed 1: −11.24). That is why p = 0.10 there.

**Tier 5 per family** (valid / cov68 / `rew_v`, calibrated prompt; the frontier/oracle level is about 68% cov68):

| Family | base | binary-mt | log_score-mt |
|---|---|---|---|
| `outliers` | 22% / 59% / −5.0 | 100% / 73% / −5.1 | 100% / **69%** / −3.6 |
| `look_elsewhere` | 8% / 12% / −16.8 | 84% / 11% / −13.6 | 86% / 30% / −9.6 |
| `datasheet_metrology` | 39% / 0% / −19.5 | 96% / 7% / −16.2 | 87% / **39%** / −7.5 |
| `unmodeled_drift` | 22% / 18% / −9.7 | 91% / 36% / −8.0 | 95% / **40%** / −5.4 |

### 7.3 Findings

1. **Multi-turn execution feedback removes the validity confound.** Held-out validity rises from 23–41% (base) to 92–95% for both trained arms. Phase 2's single-turn checkpoints reached only 53–67%. Nearly every task is now a paired comparison.
2. **The proper score beats the binary reward everywhere, on held-out families included.**
   * The task-paired CIs exclude zero on ID, OOD v0.1 and Tier 5, under both prompts and under every metric.
   * At the seed level the effect is as strong as 3 vs 3 runs can show on ID and Tier 5 (p = 0.05). On OOD v0.1 it is p = 0.10.
   * This replaces Round 2's single-draw, single-seed OOD claim, which was not significant (§5–6).
3. **Binary RLVR teaches validity and point accuracy, but breaks the intervals.**
   * `binary` collapses 68% coverage to 27% ID and 10% on OOD v0.1, with intervals that are confidently wrong.
   * In the last 50 training steps, 46–71% of `binary`'s groups had zero reward spread (91–141 of 200), against 1–25% for `log_score` (2–49 of 200). This is the Round 2 gradient starvation again.
4. **Against the untrained base model, the answer depends on how invalid answers are scored.**
   * On tasks where both answered, `log_score` is far better: +14.5 ID, +3.7 OOD v0.1, +6.5 Tier 5 in `rew_v`.
   * Under `rl_reward` it is better everywhere: +8.32 ID, +2.89 OOD v0.1, +5.89 Tier 5 (all CIs exclude zero).
   * Under the leaderboard `rew_all`, base wins on OOD v0.1 (−3.40 [−4.34, −2.50]) and ties on Tier 5 (−0.71 [−1.64, +0.24]).
     * The reason: base fails to answer 59–77% of held-out tasks, and the −3.5 fallback for those beats the trained models' real but imperfect attempts on the same hard tasks.
     * So training does not make answers worse. It makes the model attempt hard tasks it used to fail at.
   * Report all three metrics side by side, never `rew_all` alone.
5. **Tier 5 is only partly learned, and per-family coverage overstates it.** The code audit (§7.5) shows this.
   * An earlier version of this section said `log_score` reaches oracle-level coverage on `outliers` (69%). **That was wrong.**
     * The 69% averages answers that use the formal weighted-mean error (about 44% coverage, the trap) with data-independent guesses about 300× too wide (about 95% coverage). Most of those guesses come from seed 1.
     * Without fabricated or constant answers, `log_score`'s 68% coverage is 54% on `outliers`, 35% on `datasheet_metrology`, 37% on `unmodeled_drift` and 32% on `look_elsewhere`.
   * `binary`'s 73% on `outliers` is mostly fabricated data simulated around the textbook g = 9.81, which covers the truth by prior knowledge.
   * On `datasheet_metrology`, `log_score` almost never applies the rectangular-limit convention (÷√3 in under 1% of answers). Its coverage there comes from using the sample SD as the error bar.
6. **Width-inflation audit: some seeds inflate widths on some families, not globally.**
   * `weighted_mean` stays at median sharpness 1.00 for all `log_score` seeds.
   * `log_score` seed 1 inflates `line_fit` intervals about 58× (median sharpness 58.5). That seed also has the widest Tier-5 intervals (geometric-mean sharpness 37.8) and the most zero-spread groups of any `log_score` run.
   * Seeds 0 and 2 are 6–10× too wide on `counting_rate`. `binary` seed 2 shows the same factor there, which suggests a recurring modelling error rather than reward hacking.
   * So the floor-clipped log score does leave a lazy-widening path open on some seeds. Lowering the floor, or adding a sharpness-aware proper score such as CRPS, is the obvious follow-up.
   * Coverage stays below nominal everywhere (ID cov68 52%), so the models are, on balance, still overconfident.
7. **The trained model still scores below the generator-prior answer on held-out families.**
   * The generator-prior answer reports the prior quantiles of the target (the leaderboard fallback before its −1 penalty). It ignores the data but knows the generator's prior, which agents are not shown, so it is a reference point and not an agent baseline. It scores −3.37 on ID, −2.36 on v0.1 and −2.21 on Tier 5.
   * `log_score` − prior, task-paired: −0.30 [−0.94, +0.30] on ID, −7.49 [−8.44, −6.55] on v0.1, −3.91 [−4.63, −3.21] on Tier 5; per seed on the held-out sets from −8.88 to −2.79, every CI excluding 0. Neutral prompt: −7.69, −4.20. Test split: −7.25, −3.22.
   * Widening every valid `log_score` answer about its median by k does not close the gap: k = 3 (best on ID, −3.12) leaves −7.53 and −4.33, and even k = 10 leaves −6.33 and −4.23. Many held-out medians are wrong, not only overconfident.
   * Every `log_score` seed's training reward was still rising at step 150 (+0.27 to +0.64 between steps 101–125 and 126–150), while `binary` had flattened (|Δ| ≤ 0.07).
   * Reproduce: `python scripts/phase5_reference_ladder.py`.

### 7.4 Limitations

* **One base model**, Qwen3-8B 4-bit. Each run has 150 steps and sees about 600 distinct tasks.
* **Seeds:** with 3 seeds per arm, the seed-level test cannot go below p = 0.05.
* **Harnesses differ:** the frontier models (Phase 4) used 20 turns in tools mode, while these runs use 4 turns in code mode. The frontier numbers are a reference ceiling, not a head-to-head comparison.
* **Test split:** evaluated in §7.6. The comparisons with `binary` and the generator-prior gap reproduce; `log_score`'s both-valid lead over base on v0.1 does not.
* **KL spikes:** 4 of the 900 logged training steps had a mean k3 KL above 1.
  * The steps: binary seed 1 steps 43 and 136, binary seed 2 step 37, log_score seed 0 step 38 (1.3 × 10¹³).
  * The k3 estimator e^d − d − 1 explodes when one sampled token's log-probability under the policy falls about 30 nats below the reference's.
  * Gradient clipping (0.2, against typical gradient norms of about 0.01) bounded those updates, and reward and validity show no visible change around them.
  * The rollout tokens were not kept, so the token-level cause is not confirmed. A future run should clamp d before the exponential.

### 7.5 Code audit: do valid answers come from the data?

The scorer sees only the five quantiles. `scripts/phase5_code_audit.py` reads the answer-writing code of every valid episode and flags two strategies the scorer cannot see:
* **Fabricated:** the code says it simulates, invents or uses placeholder data.
  * Typically a guessed filename raised `FileNotFoundError` and the model simulated the data instead.
  * All 12 hand-checked hits were real fabrications. Uncommented fabrication is missed, so the rates are lower bounds.
* **Constant:** the run reports the identical five quantiles on 3 or more different tasks of a family. The data differ between tasks, so such an answer does not depend on the data.

Share of valid answers flagged (calibrated prompt):

| Set | base | binary (seeds 0 / 1 / 2) | log_score (seeds 0 / 1 / 2) |
|---|---|---|---|
| ID, fabricated | 26% | 46% (62 / 71 / 6) | 3% (2 / 3 / 4) |
| ID, fabricated or constant | 48% | 52% (70 / 73 / 15) | 21% (2 / 52 / 8) |
| Held-out v0.1, fabricated or constant | 27% | 68% (80 / 94 / 30) | 36% (4 / 83 / 16) |
| Held-out Tier 5, fabricated or constant | 70% | 58% (80 / 83 / 14) | 34% (7 / 85 / 9) |

* **Binary RLVR keeps the base model's fabrication habit; the log score removes it.** Base already fabricates in 21–71% of its few valid answers. Binary training raises this on the training families and v0.1 and lowers it on Tier 5, staying at 46–59%, while `log_score` cuts it to 3–27%. Under the binary reward, an answer built on invented data earns the same as an honest analysis whose median misses, and both beat a crash; under the log score, an invented narrow answer that misses by many σ earns far less than an honest wide one. Two of the three `binary` seeds fabricate in most of their answers.
* **One `log_score` seed (seed 1) gave up on the analysis.** Its wide, data-independent answers are calibrated but uninformative, which a proper score charges little for; they are counted separately because they show no analysis skill. For example, it answers every `outliers` task with `[8.5, 9.0, 9.81, 10.6, 12.0]`. It is also the seed that inflates `line_fit` widths 58×. Seeds 0 and 2 stay below 10% flagged.
* **Strict re-test:** score every flagged answer as invalid (−12) under `rl_reward`.

| Set | log_score − binary [95% CI] | seed perm p | log_score − base [95% CI] |
|---|---|---|---|
| ID | +3.62 [+3.20, +4.03] | 0.10 | +7.14 [+6.62, +7.66] |
| Held-out v0.1 | +2.07 [+1.75, +2.39] | 0.10 | +1.63 [+1.19, +2.05] |
| Held-out Tier 5 | +1.94 [+1.54, +2.35] | 0.20 | +4.11 [+3.69, +4.56] |
| Held-out v0.1, neutral | +2.13 [+1.83, +2.43] | 0.10 | +2.75 [+2.48, +3.03] |
| Held-out Tier 5, neutral | +2.24 [+1.91, +2.58] | 0.10 | +4.04 [+3.57, +4.51] |

* Task-paired, `log_score` stays ahead of both `binary` and base on every set.
* At the seed level the evidence weakens, from p = 0.05–0.10 to 0.10–0.20, because seed 1 collapses once its constant answers count as invalid.
* The conclusion "log score beats binary, held-out families included" holds at the task level. With 3 seeds per arm, one degenerate seed is enough to weaken it at the seed level.


### 7.6 Secret `test` split

**Setup:**
* The 8 held-out families × 25 tasks from the secret-hashed `test` split, 2 draws, calibrated prompt.
* All 7 models (base plus 3 seeds per arm): 2,800 episodes.
* The same harness and analysis as dev (`scripts/phase5_eval.py --sets test`).
* The run used a freshly built A100 environment with the same vLLM 0.34 and `vllm-bnb-plugin`.

| Set | base: valid / cov68 / `rew_all` | binary | log_score |
|---|---|---|---|
| Held-out v0.1 | 35% / 43% / −5.53 | 95% / 8% / −15.93 | 90% / 26% / −9.71 |
| Held-out Tier 5 | 18% / 14% / −5.12 | 95% / 36% / −9.78 | 94% / 46% / −5.37 |

| Set | log_score − binary, `rew_all` | log_score − binary, `rl_reward` | seed perm p | log_score − base, `rew_all` | log_score − base, `rl_reward` |
|---|---|---|---|---|---|
| Held-out v0.1 | +6.22 [+5.26, +7.15] | +2.16 [+1.76, +2.57] | 0.10 | −4.19 [−5.15, −3.26] | +2.99 [+2.47, +3.53] |
| Held-out Tier 5 | +4.42 [+3.47, +5.36] | +1.96 [+1.49, +2.43] | 0.05 | −0.25 [−1.17, +0.68] | +6.84 [+6.41, +7.28] |

**Robustness checks:**
* **Strict re-test** (fabricated or constant answers scored −12):
  * `log_score` − `binary` is +2.30 [+1.89, +2.72] on v0.1 and +2.69 [+2.29, +3.09] on Tier 5, with seed p = 0.10 for both.
  * `log_score` − base is +1.92 and +4.71.
* **Code audit:** fabricated-or-constant shares are 0.6–4% for `log_score` seed 0, 85–86% for `log_score` seed 1, 82–92% for `binary` seeds 0–1, and 15–26% for `binary` seed 2.

**The main dev conclusions reproduce on the test split**, with effect sizes within the dev CIs (dev: +5.4 and +3.9 against `binary`; −3.4 and −0.7 against base). **One does not:** on tasks both answered, `log_score`'s `rew_v` lead over base on v0.1 is +0.18 [−1.51, +1.84] on test (58 tasks), against +3.73 [+2.38, +5.01] on dev; on Tier 5 it is +9.00 [+6.20, +11.58] (33 tasks).

**Environment checks:**
* **CPU contention:**
  * The VM container is limited to 10 CPUs. At the default 64 concurrent episodes, base-model Python hit the 15 s tool timeout in 13–28% of episodes, which never happened in the stored Phase 5 runs. Those runs were discarded and rerun at concurrency 16.
  * A few timeouts remain, at most 3.5% of episodes and mostly `log_score` seeds 0 and 2 (dev: at most 1%). Dropping the 18 tasks with any timeout changes nothing: `log_score` − `binary` is +6.61 / +4.47, and `log_score` − base is −3.84 / −0.37.
* **Parity with the stored Phase 5 run:**
  * One stored dev draw was re-run for base, `binary` s0 and `log_score` s0 under both prompts, on the same tasks with the same sampling seed. Validity changes are not significant (McNemar p ≥ 0.08).
  * In 5 of 6 cells the paired `rew_all` CI includes 0. The sixth, `binary` s0 on the calibrated prompt, is +1.10 [+0.06, +2.13].
  * Across the 6 cells the re-run averages +0.6 nats, in the same direction for every model. Between-arm comparisons are unaffected, but absolute test-split rewards may be slightly more favourable than dev.


## Round 2 (v0.1) Audits & Code-Level Verification (`docs/ROADMAP.md` §3)

> These audits concern the single-turn Round 2 checkpoints (§1–5). The Phase 5 audits are in §7.3 (width inflation) and §7.5 (code audit).

### 1. Lazy Global Width-Inflation Audit: No Global Inflation at `KL = 0.076`
Under `log_score_reward`, 10× overconfident intervals cost `~ −12` while 10× conservative intervals cost only `~ −1.8`, making lazy global error-bar inflation a serious reward-hacking risk. **Round 2 proves `log_score_r2` did NOT cheat:**
- **Tier-1 clean sharpness:** the medians are `line_fit = 1.00`, `weighted_mean = 1.00`, `counting_rate = 1.03`. The *geometric means* (`sharp gm` in `pullgym report`) are `1.00`, `1.00` and `1.56` for `log_score_r2`, against `1.01`, `1.00` and `7.32` for `binary_r2` and `1.14`, `1.00` and `7.04` for `base`. The median is `1.00` for every model, so it is a weak audit. The geometric mean shows that `log_score_r2` removed the 10× `counting_rate` unit bug in most episodes but not all.
- **Contrast with `binary_r2` on `counting_rate-dev-00003`:** `binary_r2` divided `mean_count_rate = np.mean(counts) / 10` by `10 s` but **forgot to divide `std_dev` by `10`**, yielding **`10×` too-wide intervals** (`sharpness = 10.04`, `pull_width = 0.08`, `rew = −1.511`) while still collecting full `+1.0` binary reward! `log_score_r2` fixed the exact factor (`np.sqrt(np.var(counts) / (len(counts) * 10**2))`, `sharpness = 1.03`, `rew = −0.212`).

### 2. Code-Level Evidence of Procedural Uncertainty Propagation (Not Scalar Rescaling)
Inspecting side-by-side generated scripts reveals concrete algorithmic differences induced by proper scoring rules:
- **Unseen OOD `dead_time` (`0.0% → 33.3%` cov68):** Both `base` and `binary_r2` stayed at `0.0%` cov68 (`rew_v = −20.00 / −17.74`), hallucinating broken formulas (`avg_recorded / (10 - (dead_time_mean * n_runs)/10)` and `dead_time_sigma / 10` added directly to Hz rates). On `dead_time-dev-00017`, **`log_score_r2` derived an iterative fixed-point dead-time correction in comments and explicitly combined relative statistical and relative dead-time uncertainties in quadrature** (`np.sqrt(relative_uncertainty_recorded**2 + relative_uncertainty_dead_time**2)`), producing `[2977, 3349, 3721, 4093, 4465]` against truth `3458 ± 174` (`cov68 = 1`, `rew = −0.51` vs. `−20.00` for both `base` and `binary_r2`).
- **ID Tier-3 `voltmeter_gain` (`−2.283` vs. `binary_r2` `−9.031`):** At identical `53.3%` point accuracy and `100%` validity, `binary_r2` wrote `total_uncertainty *= np.sqrt(1 + (gain_uncertainty / gain)**2)` (multiplying a tiny `0.002 V` statistical SE by `1.0000045` instead of adding `V × σ_gain = 0.04 V` in quadrature), collapsing sharpness to `0.30` and pull width to `7.13`. `log_score_r2` explicitly combined zero/reading/certificate terms in quadrature (`rew = −2.283`), though it still occasionally confuses sample SD with SE and has room to improve further.
- **ID Tier-3 `underestimated_errors` (`−0.389` vs. `binary_r2` `−2.151`):** On `underestimated_errors-dev-00002`, `binary_r2` invented a broken regression-SE formula giving `σ = 4.65 × 10⁶` (`sharpness = 3.83 × 10⁶`, `rew = −14.66`) while still earning full `+1.0` binary reward because `q50 = 167.76` matched truth `167.7`. `log_score_r2` produced clean covariance sampling (`sharpness = 1.01`, `rew = +0.50`).

### 3. Continuous Proper Rewards Avoid Binary RLVR Gradient Starvation
During Round 2 training, once code validity reached `~98%`, **`binary_r2`'s `frac_reward_zero_std` climbed to `0.50` average (`0.80` at step 150)** because all 8 rollouts either hit or missed `|q50 − θ| ≤ σ_ref` identically. By contrast, **`log_score_r2` maintained `frac_reward_zero_std = 0.013` (`0.05` at step 150)**, providing continuous gradient signal on uncertainty width and tail calibration throughout training.

### 4. Honest Remaining Limitations
- **Unpaired `calibrated` OOD vs. `base` & single-turn schema fragility:** On `calibrated` OOD (`n=100`), `log_score_r2` raised `cov68` (`33.9% → 39.6%`) and beat `binary_r2` across every metric on the paired valid subset (`n=34`: `+11.8` pts cov68/cov95, `+2.04` reward) while winning outright on `neutral` OOD (`pull_width = 4.98`, `rew_all = −5.801`). However, unpaired `calibrated` OOD `valid%` (`56.0% → 53.0%`), valid point accuracy (`33.9% → 22.6%`), and `rew_v` (`−9.286 → −10.065`) dipped slightly vs. `base` because 150 single-turn non-thinking steps on 8 fixed families mildly overfit to seen CSV layouts, leaving execution fragility on unseen `errors_xy` (`32%` valid) and `no_signal` (`40%` valid). Notably, `binary_r2` regressed *more* heavily on unpaired `calibrated` OOD (`rew_v = −10.731`, `rew_all = −8.445`, `cov68 = 32.8%`).
- **Next high-leverage steps:** (1) Multi-turn interactive `pullgym run-fast` evaluation of commercial frontier models (`Claude Sonnet`, `DeepSeek`, `Gemini`, `GPT`) on `neutral` vs. `calibrated`, and (2) extending `log_score` GRPO to **multi-turn execution-feedback rollouts** so the policy can inspect CSV headers and debug runtime errors on unseen OOD schemas.
