# Step 2: pilot (2026-11-28)

Config hash `5dcad2d7`. Spec review by a subagent was applied before this run (see lessons).

## Device benchmark (8 blocks after warm-up)
- cpu 0.71 s/block, cuda 0.97 s/block. Using **cpu** (small MLP, single-env Python stepping dominates).

## Arm A (uniform), seed 0
- Wall clock 3.0 min for 245 blocks (2,007,040 PPO steps), validation 4 s total.
- Validation success (deterministic) at block 245: **0.033**. Sampled-action validation success: **0.544** (rising from 0.21).
- Final test: det 0.065, sampled 0.555. Generalization: det 0.025, sampled 0.45.
- Final val per bin (det): 7x7 .05/.00/.00, 9x9 .15/.05/.05, 11x11 .00/.00/.00.
- Training-episode success rose from 0.28 (block 1) to 0.58 (block 245).

## Gate
**FAILED** (deterministic 0.033 < 0.30). Stopped before the teacher loop as the spec requires.

## Diagnosis
- 90% of deterministic failures end with the agent pushing into a wall for the rest of the episode
  (1 distinct cell visited over steps 60-128). A memoryless policy gets the same observation after a blocked
  move, so argmax repeats the same action forever. Sampled actions escape, which explains 0.54 vs 0.03.

## Pilot v2 (config hash `e396ce21`): 4-plane obs with visit counts, 980 blocks
- Wall clock 12.8 min for 8,028,160 PPO steps.
- Validation success, deterministic: 0.00 -> 0.08 (block 70) -> 0.14 (block 420) -> **0.172** (block 980).
- Sampled: 0.22 -> 0.52 (block 70) -> 0.66 (block 420) -> **0.70** (block 980), mostly flat after about block 350.
- Final test: det 0.19, sampled 0.655. Generalization: det 0.167, sampled 0.683.
- Final val per bin (det): 7x7 .35/.30/.10, 9x9 .30/.15/.05, 11x11 .25/.05/.00.

## Gate v2
**FAILED again** (0.172 < 0.30). Stopped before the teacher loop.
- 99% of deterministic failures are still stuck in one cell, and the median time to get stuck is step 2. The policy
  never learned to react to the visit plane: in training, sampled actions escape walls by chance, so nothing
  pushes the policy to stop putting its argmax into a wall.
- Sampled successes take a median of 21 steps (efficiency 0.49), so the sampled policy wanders.

## Pilot v3 (config hash `c39164a1`): + wall-bump penalty -0.01
- Wall clock 12.8 min. Validation det 0.04 (block 70) -> 0.10 (420) -> 0.17 (700) -> **0.20** (980).
  Sampled 0.57 -> 0.62 -> 0.77 -> **0.76**.
- Final test: det 0.225, sampled 0.785. Generalization: det 0.167, sampled 0.708.
- Final val per bin (det): 7x7 .55/.25/.10, 9x9 .20/.20/.10, 11x11 .35/.00/.05.

## Gate v3
**FAILED** (0.20 < 0.30). No train/eval mismatch: SB3 `predict(deterministic=True)` in the gym env gives the
same result. The policy is not sharp (mean top-action probability at the start state is 0.61), and at stuck states
the top two actions are near-tied. The visit plane does sometimes break loops (a maze stuck for several steps
later succeeds), but it saturates at 16 visits, after which the obs stops changing.

## Decision (user): sampled-action success is primary, config frozen at v3 (hash `c39164a1`)
- Gate on sampled validation: 0.76, inside [0.30, 0.85]: PASSED.
- Final sampled evaluation averages 5 episodes per maze with fixed seeds (same for every model).
