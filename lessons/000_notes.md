All 15 runs are done, the notebook ran end to end with no errors, and the results are compiled.

  Answer to the question: no. The adaptive teacher (D) did not beat uniform sampling. It scored 1 to 2 points lower on every seed.

  Success with sampled actions (the primary metric), mean ± SD over 3 seeds:

  ┌───────────┬───────────────┬───────────────────────┬────────────────┐
  │    Arm    │     Test      │ Unseen sizes 8 and 10 │ Validation AUC │
  ├───────────┼───────────────┼───────────────────────┼────────────────┤
  │ A Uniform │ 0.754 ± 0.007 │ 0.746 ± 0.011         │ 0.678          │
  ├───────────┼───────────────┼───────────────────────┼────────────────┤
  │ B Fixed   │ 0.628 ± 0.036 │ 0.593 ± 0.044         │ 0.554          │
  ├───────────┼───────────────┼───────────────────────┼────────────────┤
  │ C Replay  │ 0.721 ± 0.013 │ 0.726 ± 0.019         │ 0.630          │
  ├───────────┼───────────────┼───────────────────────┼────────────────┤
  │ D Teacher │ 0.741 ± 0.003 │ 0.729 ± 0.018         │ 0.663          │
  ├───────────┼───────────────┼───────────────────────┼────────────────┤
  │ E TSCL    │ 0.747 ± 0.011 │ 0.731 ± 0.013         │ 0.670          │
  └───────────┴───────────────┴───────────────────────┴────────────────┘

  - Why the teacher fell short: its weights grow without limit, so it ends up sampling almost only the hard 9x9 and 11x11 bins. The easy bins and 11x11 p=0.1
    get starved (0.82 there, against 0.92 for uniform).
  - TSCL: it stays close to uniform and scores close to uniform.
  - Fixed schedule: clearly the worst arm.
  - Replay: learns more slowly, because half its episodes reuse mazes it has already seen.
  - Probe cost: the teachers' probes used about 7 to 8 times the PPO step budget in extra environment steps. This is logged as overhead and not counted against
    the budget.

  With 3 seeds, the gaps between A, C, D and E are small, so treat them as suggestive. The fixed schedule's deficit is clear.

  These results reflect four changes made to the spec during the pilot, before the config was frozen:
  - a 4th observation plane holding per-cell visit counts;
  - a -0.01 penalty for moving into a wall;
  - 4 times the step budget (980 blocks);
  - sampled-action success as the primary metric, because deterministic success stayed below 25% for every arm.