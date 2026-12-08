# Results: adaptive curricula for grid-maze PPO

Frozen config hash `c39164a1`. 5 arms x 3 seeds = 15 runs, 980 blocks x 8,192 = 8,028,160 PPO steps each, on the CPU.
The primary metric is sampled-action success, averaged over 5 sampled episodes per maze (the same seeds for every
model). Deterministic success is reported as secondary. Values are mean ± SD over 3 seeds.

## Answer to the research question
**No.** Under equal PPO step budgets, the adaptive bandit teacher (D) did not improve success on unseen mazes over
the uniform curriculum. On the test set it was 1.3 points lower (0.741 vs 0.754), lower than uniform on all 3 seeds.
On the unseen sizes 8 and 10 it was 1.7 points lower (0.729 vs 0.746), lower or equal on all 3 seeds. It was
roughly tied with TSCL (E) and with replay (C), and clearly better than the fixed schedule (B). Uniform sampling was
the best or tied-best arm on every primary metric. The teacher also needed about 61.6M probe steps per run, 7.7 times
its PPO budget.

## Main table
| Arm | Test (sampled) | Gen (sampled) | Test (det) | Gen (det) | Val AUC | Path eff. test | Wall min | Overhead |
|---|---|---|---|---|---|---|---|---|
| A Uniform | **0.754 ± 0.007** | **0.746 ± 0.011** | 0.222 ± 0.006 | 0.183 ± 0.022 | **0.678 ± 0.004** | 0.494 ± 0.011 | 12.8 | none |
| B Fixed | 0.628 ± 0.036 | 0.593 ± 0.044 | 0.118 ± 0.018 | 0.078 ± 0.038 | 0.554 ± 0.013 | 0.378 ± 0.023 | 12.8 | none |
| C Replay | 0.721 ± 0.013 | 0.726 ± 0.019 | 0.178 ± 0.023 | 0.156 ± 0.017 | 0.630 ± 0.008 | 0.449 ± 0.012 | 14.4 | replay 31 s |
| D Teacher | 0.741 ± 0.003 | 0.729 ± 0.018 | 0.162 ± 0.029 | 0.161 ± 0.024 | 0.663 ± 0.009 | 0.434 ± 0.006 | 17.4 | probes 61.6M steps, 204 s |
| E TSCL | 0.747 ± 0.011 | 0.731 ± 0.013 | **0.233 ± 0.028** | **0.197 ± 0.029** | 0.670 ± 0.002 | **0.503 ± 0.008** | 17.3 | probes 57.8M steps, 194 s |

- Test = 200 held-out mazes from the training bins. Gen = 120 mazes of sizes 8 and 10, never used for training,
  probing or tuning.
- Val AUC is the area under the sampled validation curve (180 mazes) over PPO steps, normalized by total steps.
- Path efficiency is BFS length / path length over sampled successes.
- Wall clock for C, D and E seed 2 (16.6 to 20.5 min) is inflated: those runs overlapped a period of low system
  memory. Seeds 0 and 1 give the clean timings: C 13.3, D 15.8 and E 15.7 min.

## Paired differences vs uniform (per seed 0, 1, 2; same env and init seeds across arms)
| | Test sampled | Gen sampled | Val AUC |
|---|---|---|---|
| D - A | -0.013, -0.005, -0.020 | -0.033, 0.000, -0.015 | -0.029, -0.006, -0.010 |
| E - A | +0.002, -0.014, -0.008 | -0.010, -0.017, -0.017 | -0.010, -0.008, -0.006 |
| C - A | -0.016, -0.039, -0.043 | -0.007, -0.032, -0.022 | -0.050, -0.041, -0.052 |
| B - A | -0.102, -0.099, -0.175 | -0.112, -0.168, -0.178 | -0.114, -0.136, -0.119 |
| D - E | -0.015, +0.009, -0.012 | -0.023, +0.017, +0.002 | -0.018, +0.002, -0.004 |

With 3 seeds these are descriptive, not significance tests. The D vs A gaps are small (1 to 2 points) but
consistent in sign. The D vs E gaps change sign across seeds.

## Success per bin (sampled, mean over seeds)
| Bin | A | B | C | D | E |
|---|---|---|---|---|---|
| 7x7 p=0.1 | 0.96 | 0.90 | 0.97 | 0.97 | 0.97 |
| 7x7 p=0.2 | 0.93 | 0.83 | 0.92 | 0.90 | 0.92 |
| 7x7 p=0.3 | 0.76 | 0.62 | 0.75 | 0.76 | 0.75 |
| 9x9 p=0.1 | 0.93 | 0.78 | 0.96 | 0.94 | 0.95 |
| 9x9 p=0.2 | 0.69 | 0.64 | 0.72 | 0.71 | 0.71 |
| 9x9 p=0.3 | 0.59 | 0.50 | 0.56 | 0.60 | 0.61 |
| 11x11 p=0.1 | 0.92 | 0.68 | 0.78 | 0.82 | 0.88 |
| 11x11 p=0.2 | 0.62 | 0.37 | 0.47 | 0.59 | 0.58 |
| 11x11 p=0.3 | 0.36 | 0.31 | 0.34 | 0.37 | 0.33 |
| 8x8 p=0.1 (unseen) | 0.98 | 0.81 | 0.98 | 0.96 | 0.99 |
| 8x8 p=0.2 (unseen) | 0.76 | 0.63 | 0.79 | 0.75 | 0.79 |
| 8x8 p=0.3 (unseen) | 0.69 | 0.54 | 0.65 | 0.65 | 0.63 |
| 10x10 p=0.1 (unseen) | 0.90 | 0.71 | 0.88 | 0.89 | 0.90 |
| 10x10 p=0.2 (unseen) | 0.64 | 0.52 | 0.63 | 0.64 | 0.60 |
| 10x10 p=0.3 (unseen) | 0.50 | 0.35 | 0.42 | 0.49 | 0.46 |

## Observations
- **The arms differ most on the largest mazes.** On sizes 7 to 9 the arms other than B are within a few points of
  each other. On 11x11 uniform leads (0.92 at p=0.1, vs 0.78 for replay and 0.82 for the teacher).
- **The teacher (D) concentrates on hard bins.** Its shared weights grow without bound (|w| about 28 by block 980
  on seed 0), so its distribution becomes nearly one-hot on one of the 9x9 or 11x11 bins at p 0.2 or 0.3. The
  chosen bin keeps switching between blocks (figure 4). The easy bins sit at the 1.1% epsilon floor for most of
  training. Uniform sampling, which keeps every bin in the mix, did slightly better, including on 11x11 p=0.1,
  which the teacher mostly ignored.
- **TSCL (E) stays near uniform.** Its bin probabilities stay between 0.07 and 0.17, tilted toward the harder bins,
  and its results are close to uniform. It is the best arm on the deterministic and path-efficiency metrics.
- **The fixed schedule (B) is clearly worst.** Its curve is flat while it trains on easy bins. It catches up only
  partly after moving to larger mazes (figure 1) and ends 10 to 18 points below uniform. It also has the largest
  seed variance.
- **Replay (C) learns more slowly than uniform** (AUC 0.630 vs 0.678). Half its episodes replay buffered mazes, so
  it sees fewer new layouts, and generalization to new layouts is what the test measures.
- **Probe overhead is large.** The teachers' probes (900 mazes after every block) cost about 7 to 8 times the PPO
  step budget in environment steps. The question fixes the PPO step budget, so this does not count against them in
  the comparison, but it is a real cost.
- **Deterministic success stays low for every arm (0.08 to 0.23).** The memoryless policy keeps a fairly flat action
  distribution, so argmax often gets stuck (see lessons). Sampled success is the meaningful metric here.

## Caveats
- 3 seeds per arm. The differences among A, C, D and E are 1 to 4 points, so treat them as suggestive.
- Changes from the spec, all made during the pilot and before freezing:
  - a 4th observation plane with per-cell visit counts;
  - a -0.01 penalty for moving into a wall;
  - a 4x budget (980 blocks);
  - sampled-action success as the primary metric.
  See `lessons/00_lessons.md` and the notebook's notes cell.
- The teacher (D) ran exactly as specified (Adam lr 0.05, no regularization). A tuned teacher is reported separately
  below (section "Improved teacher"); the frozen 15 runs are unchanged.

## Files
- `runs_summary.csv`: one row per run. `arm_summary.csv`: mean and SD per arm. `per_bin_success.csv`: per run, per bin.
- `figures/1_2_validation_and_test.png`: plot 1 (validation curves) and plot 2 (final test success).
- `figures/3_5_size_and_efficiency.png`: plot 3 (success by maze size) and plot 5 (path efficiency).
- `figures/4_teacher_probs.png`: plot 4 (D and E bin probabilities over training, mean over seeds).
- `runs/c39164a1/`: per-run pickles (full logs) and trained models.

## Improved teacher (added after the main study)
Only the teacher was changed; student, budget, probes, banks and evaluation are identical (hash `c39164a1`).
Four cumulative variants were screened on seed 0 by sampled validation AUC only (rule fixed before running):
D1 = common-random-number probes + progress as the fitted change over the last 50 probes; D2 = D1 + advantage
normalization, entropy bonus 0.05, weight decay 0.01; D3 = D2 + uniform floor eps 0.3; D4 = D2 + per-episode bin
sampling. Screening val AUC: D1 0.611, D2 0.657, **D3 0.671**, D4 0.653 (spec D 0.653, uniform 0.682).

| Arm | Test (sampled) | Gen (sampled) | Test (det) | Val AUC | Path eff. test |
|---|---|---|---|---|---|
| A Uniform | 0.754 ± 0.007 | 0.746 ± 0.011 | 0.222 ± 0.006 | **0.678 ± 0.004** | **0.494 ± 0.011** |
| D Teacher (spec) | 0.741 ± 0.003 | 0.729 ± 0.018 | 0.162 ± 0.029 | 0.663 ± 0.009 | 0.434 ± 0.006 |
| E TSCL | 0.747 ± 0.011 | 0.731 ± 0.013 | 0.233 ± 0.028 | 0.670 ± 0.002 | 0.503 ± 0.008 |
| D3 Teacher (tuned) | **0.764 ± 0.015** | **0.748 ± 0.025** | 0.220 ± 0.017 | 0.669 ± 0.015 | 0.469 ± 0.008 |

Paired per seed (0, 1, 2): D3 - A test +0.022, -0.001, +0.011; gen +0.013, -0.030, +0.025; val AUC -0.012,
+0.005, -0.021. D3 - D test +0.035, +0.004, +0.031.

- **D3 fixes the teacher's deficit** against the spec teacher (+2.3 test points, ahead on all 3 seeds).
- **Against uniform it is a tie.** The mean is 1 point higher on test, but seed 0 was the selection seed, the two
  held-out seeds give -0.001 and +0.011 (gen -0.030 and +0.025), and val AUC is slightly lower. The answer to the
  research question stays "no clear improvement over uniform".
- **Mechanism.** Most of the gain comes from the 30% uniform floor: each bin keeps at least 3.3% of episodes and
  easy bins about 12% each, versus about 4% under the spec teacher. The learned part still concentrates (max prob
  0.55, weights still grow), but its choices now move in an easy-to-hard order (figure 6).
- **Fairness.** Only D got a tuning budget (4 variants). Smoothing alone (D1) and per-episode sampling (D4) did not
  help; see `lessons/00_lessons.md`.
- Files: `teacher_improvement_runs.csv`, `teacher_improvement_summary.csv`, `figures/6_teacher_improvement.png`,
  `runs/c39164a1/D*-<hash>_s*.pkl`, `runs/c39164a1/teacher_choice.json`.
