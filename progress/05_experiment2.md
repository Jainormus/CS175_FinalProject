# 05 Experiment 2: a task distribution that leaves room for a teacher

## Goal
Test the same curricula on a task distribution where uniform sampling wastes steps. Changes to the setup only;
the teachers are not tuned for it (D and E are the spec teachers, D3 is the experiment 1 choice, unchanged).

## Design (2026-11-30)
- Bins: sizes 5, 7, 11, 15, 21 x p 0.1, 0.2, 0.3 (15 bins). 5x5 is trivial once learned; 15x15 and 21x21 should be
  near-unsolvable early under sparse reward.
- Fixed finite training set: 40 levels per bin (600). Teachers probe the first 20 per bin (300 training levels).
- Sparse reward: +1 at the goal, 0 otherwise. Episode limit 6 x size.
- Observation padded to 21x21 (4 planes, 1,764 inputs). Unseen sizes 9, 13, 17.
- Student, budget (980 blocks) and curriculum parameters unchanged; arm B has 15 stages of 65 blocks.
- New metrics: generalization gap (training levels vs test) and share of steps on mastered / unsolved bins.

## Implementation status
- Code in `exp2/` (Python package, not a notebook: long runs are easier to resume and run in the background).
- `tests` stage passed (2026-11-30): BFS vs env dynamics, sparse reward, per-size horizon, bank disjointness,
  training only draws training levels, batched evaluator equals the env on 60 mazes.
  Random policy val success 0.097: 0.20-0.35 on 5x5, 0.00 on all 21x21 bins.
- Config hash `64cbde6a`. Banks cached in `exp2/results/`.
- `smoke` passed (2026-11-30): all 6 arms train 3 blocks, 73 s total.
- Running (started 2026-11-30): `pilot` then `full`, log in `exp2/results/run.log`. Every run saves its trained model as `exp2/results/runs/64cbde6a/<arm>_s<seed>_model.zip`.

## Next
1. `smoke` (3 blocks of every arm) to check the training and logging paths.
2. `pilot`: arm A seed 0; check final val success is in 0.15-0.85 and that the 21x21 bins are not all trivially 0
   or all solved (otherwise the waste argument does not hold).
3. `full`, then `analyze`; write `exp2/results/RESULTS.md`.

## Pilot result (arm A, seed 0, 2026-11-30): in range
- Final held-out val success 0.347 (range 0.15-0.85: OK), val AUC 0.319, wall 20.0 min.
- Success by size (test + gen, sampled): 5: 0.80, 7: 0.58, 9: 0.35, 11: 0.25, 13: 0.12, 15: 0.12, 17: 0.05, 21: 0.05.
  The large bins are hard but not all zero, so the setting has the intended difficulty spread.
- **Large generalization gap:** 0.62 success on the 600 training levels vs 0.36 on test (gap 0.26). In experiment 1
  there was no gap. The fixed level set is now a real lever for curricula that pick levels (replay).
- Uniform spends 1.7% of steps on mastered bins and 7.3% on unsolved bins (by training-level success). That is
  less waste than expected, partly because the training levels of large bins get partly memorized.
- The analysis code was checked on this run (tables and 3 figures written). The outputs in `exp2/results/` will be
  overwritten when the full run finishes.
- Sequential `full` stopped by request after A, B, C seed 0 (D seed 0 at 34% was discarded).
- Relaunched (2026-11-30) as 3 parallel workers, one per seed, 2 torch threads each
  (`full --seeds k --threads 2 --no-analyze`), then one `analyze`. Logs: `exp2/results/run_s{0,1,2}.log`.
  Finished runs are skipped, so seed 0 starts at D. Trained models saved next to each run pickle.

## Result (2026-11-30): done, 18 runs, all models saved
- Test success: A 0.351, C 0.320, E 0.309, D 0.293, D3 0.285, B 0.099. Teachers below uniform on all 3 seeds.
- Teachers learn faster early (0.30 val at 1M steps vs 0.21 for uniform) but uniform catches up by 2M and ends ahead.
- Full write-up: `exp2/results/RESULTS.md`.
