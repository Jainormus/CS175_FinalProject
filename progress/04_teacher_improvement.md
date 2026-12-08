# Step 7: improving the teacher (started 2026-11-29)

Goal (user): make the teacher (D) perform better without changing the setup: same student, same PPO budget
(980 x 8,192 steps), same probe banks, same evaluation. The 15 frozen runs (hash `c39164a1`) stay untouched.

## Diagnosis from the frozen D runs (3 seeds)
| Quantity | Value | Meaning |
|---|---|---|
| Mean per-block probe progress | 0.0005 | the true learning signal per block is tiny |
| SD of per-block progress | 0.046-0.048 | ... and buried in noise |
| SD of progress between two probes of the SAME fixed policy | 0.043 | the measured SD is almost all sampling noise |
| Lag-1 autocorrelation of progress | -0.47 to -0.49 | about -0.5 is the signature of differenced pure noise |
| Reward split | progress 0.0005, c bonus 0.072 | r is about 99% the 0.1*c term |
| Teacher entropy, start -> end | 2.20 -> 0.63-0.83 | collapse (uniform is 2.20) |
| Training-episode share of the 4 easiest bins | 3-6% each (uniform 11%) | easy and 11x11 p=0.1 bins are starved |
| abs(w) at the end | about [8, 15, 16, 28] | unbounded growth under Adam lr 0.05 |

Interpretation: the teacher effectively optimizes "pick bins with success near 0.5" (the c term) plus noise. The
negative weight on progress is regression to the mean: a noisy high progress reading predicts a low next one.

## Measurement: common random numbers (CRN) for probes
Same probe seed and pre-drawn sampling noise per (step, maze), D_s0 final model trained further for 1 or 5 blocks:
- 1 block: progress SD 0.028 (independent noise) vs 0.025 (CRN).
- 5 blocks: 0.032 vs 0.024.
CRN helps only 10-25%, because a PPO update changes enough actions that trajectories diverge. So the progress
signal also needs averaging over time: an OLS slope over a window of past probes.

## Plan (cumulative ladder, screened on seed 0, then 3 seeds for the chosen one)
- D1: CRN probes + progress = OLS fitted change over the last 50 probes (feature and reward).
- D2: D1 + bounded teacher: advantage normalization, entropy bonus 0.05, AdamW weight decay 0.01.
- D3: D2 + larger uniform floor (eps 0.3 instead of 0.1).
- D4: D2 + per-episode bin sampling from the teacher's distribution (instead of one bin per env per block).
  This changes how D's choices reach the student, so it is labeled as a structural variant.

## Selection rule (fixed before any run)
- Choose by **sampled validation AUC on seed 0** only. Tiebreak (AUC within 0.005): the mechanism diagnostics
  (teacher entropy, easy-bin share, progress autocorrelation).
- Test and gen numbers of the variants are not looked at until the choice is made.
- The chosen variant then gets seeds 1 and 2. The original D stays in the results as its own row.
- Fairness note: only D gets this tuning budget. A, B, C and E are unchanged. E keeps the frozen spec probes.

## Implementation (done)
- Variants live in `Config.teacher_variants` (hash-skipped); run files are `D1-<hash of options>_s<seed>.pkl`.
- Regression check: with the new code, the original D reproduces blocks 1-5 of the saved `D_s0.pkl` exactly
  (probs, bins, s, r, w), and the frozen config hash is still `c39164a1`.
- 4-block smoke test of D1-D4: all run (D4 sampled about 70 episode bins per block).
- New notebook section 8 screens the variants, applies the selection rule, runs the chosen one on 3 seeds, and
  writes `results/teacher_improvement_*.csv` and `results/figures/6_teacher_improvement.png`.

## Run (2026-11-29, finished, about 1h45)
- `CL_STAGE=tune`: screening D1-D4 on seed 0 (about 16 min each), then the chosen variant on seeds 1 and 2.

## Screening on seed 0 (validation only)
| Arm | Val AUC | Final val | Entropy (last 300) | Max prob | Easy share (mean per easy bin) | Probe AC | abs(w) end |
|---|---|---|---|---|---|---|---|
| A Uniform | 0.682 | 0.761 | 2.20 | 0.11 | 0.111 | - | - |
| D (spec) | 0.653 | 0.756 | 1.08 | 0.65 | 0.045 | -0.49 | 28 |
| D1 CRN + window | 0.611 | 0.717 | 1.02 | 0.69 | 0.112 | -0.37 | 36 |
| D2 + regularized | 0.657 | 0.789 | 1.10 | 0.68 | 0.119 | -0.38 | 29 |
| **D3 + eps 0.3** | **0.671** | **0.817** | 1.51 | 0.55 | 0.122 | -0.37 | 33 |
| D4 + per-episode | 0.653 | 0.683 | 1.13 | 0.63 | 0.072 | -0.37 | 37 |

Chosen by the rule: **D3** (`results/runs/c39164a1/teacher_choice.json`).

## D3 on 3 seeds (sampled success, mean ± SD)
| Arm | Test | Gen | Val AUC |
|---|---|---|---|
| A Uniform | 0.754 ± 0.007 | 0.746 ± 0.011 | 0.678 ± 0.004 |
| D Teacher (spec) | 0.741 ± 0.003 | 0.729 ± 0.018 | 0.663 ± 0.009 |
| E TSCL | 0.747 ± 0.011 | 0.731 ± 0.013 | 0.670 ± 0.002 |
| **D3 Teacher (tuned)** | **0.764 ± 0.015** | **0.748 ± 0.025** | 0.669 ± 0.015 |

Paired per seed (0, 1, 2):
- D3 - A: test +0.022, -0.001, +0.011; gen +0.013, -0.030, +0.025; val AUC -0.012, +0.005, -0.021.
- D3 - D: test +0.035, +0.004, +0.031; gen +0.047, -0.030, +0.040; val AUC +0.017, +0.011, -0.011.
- Seed 0 was used for selection. On the held-out seeds 1 and 2 only: D3 - A test -0.001, +0.011; gen -0.030, +0.025.

## Verdict
- D3 clearly beats the spec teacher D (test +2.3 points, better on 3 of 3 seeds).
- D3 vs uniform is a tie within noise: +1.0 test, +0.2 gen on average, mixed signs on the held-out seeds, and
  slightly lower val AUC. The teacher now matches uniform instead of losing to it; it does not clearly beat it.
- Mechanism: the learned part of D3 still concentrates (max prob 0.55, abs(w) still grows), but the 30% uniform
  floor keeps every bin at least 3.3%, so each easy bin keeps about 12% of episodes (uniform: 11%). Its distribution also now moves
  in a visible easy-to-hard order (9x9 p=0.1 early, 11x11 p=0.1 mid, 11x11 p=0.2/0.3 late; figure 6).
