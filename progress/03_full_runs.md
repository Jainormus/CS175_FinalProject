# Steps 3-6: teacher loop, smoke arms, 3 seeds, final evaluation

Started 2026-11-28 with `CL_STAGE=full`, frozen config hash `c39164a1` (cpu, 980 blocks).
Order: A s0 (cached) -> D s0 -> B, C, E s0 -> remaining seeds 1, 2 for all arms. 14 new runs, about 13-20 min each.

Pre-run smoke test (4 blocks per arm): all arms run. Teacher probe cost is about 100k env steps and 0.35 s per
probe (12x the 8,192-step PPO block), recorded as overhead.

## Step 3: arm D (bandit teacher), seed 0 (finished 18:30)
- Wall 15.8 min; probes 62.3M env steps (7.9x the PPO budget), 185 s of probe time.
- Sampled validation 0.22 -> 0.61 (block 140) -> 0.76 (block 980), similar to arm A (0.76).
- Final, 5 sampled episodes per maze: test 0.738 (A: 0.751), generalization 0.720 (A: 0.753).
- Teacher behavior: uniform at block 1; by block 200 it favors the larger and harder bins (9x9 p=.2, 11x11 p=.1/.2);
  it then collapses onto one bin: 0.79 on 11x11 p=0.2 at block 500, and 0.87 on 9x9 p=0.3 at block 980.
  The other bins sit at the 0.011 epsilon floor.
- w at block 980: [-7.8, -15.1, -16.0, -28.0] for [s, progress, f*s, f*progress]. It keeps growing in magnitude,
  which makes the softmax nearly one-hot. The negative weight on s means it prefers low-success bins, which fits
  the c bonus (largest at s = 0.5). The negative weight on progress is not what one would expect.
- Final probe success per bin: .96 .91 .84 | .90 .71 .59 | .79 .59 .27.

## Step 4: smoke round, all arms at seed 0 (finished 19:12)
| Arm | wall min | val sampled | test sampled (5 eps) | gen sampled (5 eps) | test det | overhead |
|---|---|---|---|---|---|---|
| A Uniform | 12.8 | 0.761 | 0.751 | 0.753 | 0.225 | - |
| B Fixed | 12.8 | 0.711 | 0.649 | 0.642 | 0.120 | - |
| C Replay | 13.3 | 0.750 | 0.735 | 0.747 | 0.155 | replay 30 s, buffer full at 1000, replay fraction 0.50 |
| D Teacher | 15.8 | 0.756 | 0.738 | 0.720 | 0.195 | probes 62.3M steps, 185 s |
| E TSCL | 15.7 | 0.756 | 0.753 | 0.743 | 0.205 | probes 57.8M steps, 173 s |

- E stays close to uniform (bin probabilities 0.07-0.17), leaning slightly toward the harder bins; it does not collapse like D.
- One seed only, so the differences of a few points between A, C, D and E are within noise. B (fixed schedule) is
  clearly lower, probably from forgetting the small mazes after it moves on.
- Seeds 1 and 2 for every arm are now running.

## Interruption and restart
- 21:37: background job stopped for low system memory. Saved: all arms for seeds 0-2 except E seed 2.
- Restarted at the user's request with `CL_STAGE=full`; only E seed 2 trains, then the final evaluation cells run.

## Step 5-6 complete (all 15 runs, final evaluation and plots)
- E seed 2 rerun after the interruption; the notebook then ran the final evaluation cells end to end.
- Full results, tables and interpretation: `results/RESULTS.md`. Figures in `results/figures/`.
- Headline (sampled success, test / unseen sizes): A 0.754 / 0.746, B 0.628 / 0.593, C 0.721 / 0.726,
  D 0.741 / 0.729, E 0.747 / 0.731. The adaptive teacher did not beat uniform; it was 1 to 2 points lower on
  every seed.
