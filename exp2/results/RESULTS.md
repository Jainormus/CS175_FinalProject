# Experiment 2 results: a task distribution meant to favor a teacher

Config hash `64cbde6a`. 6 arms x 3 seeds = 18 runs, 980 blocks x 8,192 = 8,028,160 PPO steps each, on the CPU.
Setting: 15 bins (sizes 5, 7, 11, 15, 21 x p 0.1/0.2/0.3), a fixed set of 600 training levels, and sparse reward
(+1 at the goal, 0 otherwise). The student and curricula are unchanged from experiment 1 (see `exp2/README.md`).
Primary metric: sampled success, 5 episodes per maze. Values are mean ± SD over 3 seeds. Every trained model is
saved in `runs/64cbde6a/<arm>_s<seed>_model.zip`.

## Answer
**The teachers still lose to uniform, by more than in experiment 1.** On held-out test mazes, D is 5.8 points below
uniform, TSCL 4.2 and D3 6.6, lower on all 3 seeds in every case. They do learn faster early: at 1M steps the
teachers reach about 0.30 validation success against 0.21 for uniform. Uniform catches up by about 2M steps and
finishes ahead. The setting change gave the teachers an early advantage, but not a better final policy.

## Main table
| Arm | Test | Gen (unseen sizes) | Train levels | Gap (train - test) | Val AUC | Steps on mastered bins | Steps on unsolved bins |
|---|---|---|---|---|---|---|---|
| A Uniform | **0.351 ± 0.013** | **0.163 ± 0.008** | 0.587 ± 0.045 | 0.236 ± 0.032 | 0.315 ± 0.003 | 1.5% | 8.6% |
| B Fixed | 0.099 ± 0.022 | 0.065 ± 0.009 | 0.137 ± 0.021 | 0.037 ± 0.021 | 0.147 ± 0.001 | 8.7% | 7.6% |
| C Replay | 0.320 ± 0.019 | 0.139 ± 0.010 | 0.499 ± 0.020 | 0.179 ± 0.023 | 0.279 ± 0.010 | 0.4% | 10.7% |
| D Teacher | 0.293 ± 0.023 | 0.100 ± 0.011 | 0.563 ± 0.039 | 0.270 ± 0.018 | 0.308 ± 0.006 | 12.9% | 3.8% |
| E TSCL | 0.309 ± 0.017 | 0.135 ± 0.016 | **0.627 ± 0.022** | 0.318 ± 0.009 | **0.320 ± 0.003** | 13.3% | 5.1% |
| D3 Teacher | 0.285 ± 0.011 | 0.123 ± 0.009 | 0.546 ± 0.015 | 0.261 ± 0.020 | 0.275 ± 0.007 | 20.0% | 6.0% |

Test = 450 held-out mazes (30 per bin). Gen = 180 mazes of sizes 9, 13, 17. Train levels = all 600 training levels.
Mastered / unsolved = training-level success >= 0.95 / <= 0.02 at the last validation. Teacher probe overhead:
about 16.6M to 17.4M extra environment steps per run (2.1x the PPO budget).

## Paired differences vs uniform (seeds 0, 1, 2)
| | Test | Gen | Val AUC |
|---|---|---|---|
| D - A | -0.048, -0.090, -0.034 | -0.080, -0.066, -0.043 | -0.009, -0.012, -0.002 |
| E - A | -0.044, -0.068, -0.014 | -0.026, -0.046, -0.014 | **+0.004, +0.005, +0.005** |
| D3 - A | -0.064, -0.082, -0.053 | -0.042, -0.036, -0.042 | -0.047, -0.030, -0.045 |
| C - A | -0.019, -0.041, -0.032 | -0.043, -0.022, -0.007 | -0.045, -0.040, -0.024 |
| B - A | -0.286, -0.242, -0.228 | -0.097, -0.100, -0.098 | -0.173, -0.165, -0.167 |

## Validation success over training (sampled, mean over seeds)
| Arm | 1M steps | 2M | 4M | 8M (end) |
|---|---|---|---|---|
| A Uniform | 0.209 | 0.318 | 0.330 | 0.357 |
| D Teacher | 0.298 | 0.327 | 0.336 | 0.327 |
| E TSCL | 0.300 | 0.346 | 0.329 | 0.338 |
| D3 Teacher | 0.233 | 0.229 | 0.287 | 0.309 |
| C Replay | 0.130 | 0.256 | 0.332 | 0.321 |
| B Fixed | 0.162 | 0.187 | 0.150 | 0.107 |

## Where the steps went (share of PPO steps over the whole run)
| Arm | Sizes 15 and 21 | Sizes 5 and 7 | Bins with >= 10% of a block's steps |
|---|---|---|---|
| A Uniform | 67% | 15% | 3.5 |
| C Replay | 58% | 19% | 2.2 |
| E TSCL | 34% | 40% | 4.4 |
| D Teacher | 17% | 42% | 2.7 |
| D3 Teacher | 14% | 55% | 2.1 |

## Observations
- **Uniform over bins is not uniform over steps.** Failed episodes on 15x15 and 21x21 run to the step limit (90 and
  126 steps), so uniform spends two thirds of its PPO steps there although they are 40% of its episodes. These
  steps were expected to be wasted (success there stays at 0.01 to 0.19), yet uniform is best on every size,
  including 5x5 and 7x7. Long exploration in big mazes seems to teach navigation that transfers to smaller ones.
- **The teachers fall back to small mazes.** D and D3 put 42 to 55% of their steps on sizes 5 and 7, and 13 to 20%
  on bins already mastered. Sparse reward gives near-zero probe success on big bins, so the zero-success penalty
  and the bonus for 50% success both push the teachers toward small, solvable bins.
- **Teachers memorize more.** TSCL has the highest training-level success (0.627) but the largest gap to held-out
  mazes (0.318). The teachers probe training levels, so they reward progress on levels the student can memorize.
  They also concentrate on 2 to 4 bins (80 to 160 of the 600 levels) at a time.
- **The early advantage is real.** D and TSCL reach 0.30 validation success at about 1M steps; uniform needs about
  2M. TSCL's AUC is slightly above uniform's on all 3 seeds, but its final test success is lower.
- **Replay (C) narrows the gap but learns more slowly.** It has the smallest generalization gap among the
  adaptive arms (0.179) and ends 3.1 points below uniform.
- **Fixed (B) forgets.** It trains on one bin at a time and finishes on 21x21 p=0.3. Its success falls over training
  and ends at 0.10, the worst by far.

## Caveats
- 3 seeds per arm. The teacher vs uniform gaps (4 to 7 points) have the same sign on every seed.
- The teachers were not tuned for this setting (by design). D3 was the best variant in experiment 1 and is the
  worst teacher here, so its uniform floor does not transfer.
- Runs used 3 parallel workers with 2 torch threads each (seed 0 A, B and C ran alone with 4 threads). This changes
  wall-clock time, not results.

## Files
- `runs_summary.csv`, `arm_summary.csv`, `paired_vs_uniform.csv`, `per_bin_success.csv`.
- `figures/1_2_curves_and_final.png`: validation curves (held-out and training levels) and final success.
- `figures/3_4_size_and_waste.png`: success by maze size, steps on mastered / unsolved bins.
- `figures/5_step_share.png`: where each curriculum spends its PPO steps over training.
