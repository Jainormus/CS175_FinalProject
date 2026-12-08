# Experiment 2: a task distribution that leaves room for a teacher

## Why
Experiment 1 found no gain from adaptive teachers over uniform sampling. Its diagnosis: every one of the 9 bins was
learnable and useful throughout, every episode used a newly generated maze (so there was no generalization gap to
manage), and the shaped reward made progress smooth. Experiment 2 changes the task distribution, not the curricula,
so that uniform sampling has something to waste:

| Change | Experiment 1 | Experiment 2 |
|---|---|---|
| Bins | 7, 9, 11 x p 0.1/0.2/0.3 (9 bins) | 5, 7, 11, 15, 21 x p 0.1/0.2/0.3 (15 bins): trivial 5x5, near-unsolvable 15x15 and 21x21 |
| Training mazes | a new maze every episode | fixed set: 40 levels per bin (600 total), nothing else is trained on |
| Reward | +1 goal, -0.001 per step, -0.01 per wall bump | +1 goal, 0 otherwise (sparse) |
| Episode limit | 128 steps | 6 x size (30 for 5x5, 126 for 21x21) |
| Observation | 4 planes of 11x11 | 4 planes of 21x21 (same planes, padded with walls) |
| Unseen sizes | 8, 10 | 9, 13, 17 |
| Teacher probes | 900 dedicated probe mazes | 300 training levels (first 20 of each bin) |

Unchanged: the PPO student and its hyperparameters, the budget (980 blocks x 8,192 = 8,028,160 PPO steps), the
curricula and their parameters, sampled-action success as the primary metric, 3 seeds.

## Arms
A Uniform, B Fixed (15 stages of 65 blocks), C Replay (PLR-inspired, now replaying training levels),
D bandit teacher (experiment 1 spec), E TSCL (spec), D3 (the teacher variant chosen in experiment 1, run with its
options unchanged). The teachers are not re-tuned for this setting.

## Metrics
- Primary: sampled success on 450 held-out test mazes (30 per bin) and 180 unseen-size mazes, 5 episodes per maze.
- Validation AUC on 300 held-out mazes (every 10 blocks).
- Generalization gap: success on the 600 training levels minus test success.
- Waste: share of PPO steps spent on bins that were already mastered (training-level success >= 0.95) or still
  unsolved (<= 0.02) at the last validation. Same rule for every arm.

## How to run (from the project root)
```
.venv/Scripts/python.exe -m exp2.run_experiment tests     # correctness checks, no training (seconds)
.venv/Scripts/python.exe -m exp2.run_experiment smoke     # 3 blocks of every arm, nothing saved
.venv/Scripts/python.exe -m exp2.run_experiment pilot     # arm A seed 0, full budget, range check 0.15-0.85
.venv/Scripts/python.exe -m exp2.run_experiment full      # all arms x seeds, skips finished runs, then analyze
.venv/Scripts/python.exe -m exp2.run_experiment analyze   # tables and figures from existing runs
```
Options: `--arms A D3 --seeds 0 1`. Results go to `exp2/results/` (runs under `runs/<config hash>/`).

Rough cost: experiment 1 runs took 13 to 17 min each on the CPU, so 18 runs is about 4.5 to 5.5 hours. The larger
observation (1,764 inputs instead of 484) will add some time per block.

## Files
- `config.py`: every parameter (one frozen dataclass), arm names and colors.
- `mazes.py`: bins, maze generator, BFS, observation encoding, the fixed banks.
- `env.py`: shared context, training environment (draws only from the training levels), batched evaluator.
- `curricula.py`: the six arms.
- `train.py`: training loop, caching, validation and final evaluation.
- `analysis.py`: tables (`runs_summary.csv`, `arm_summary.csv`, `paired_vs_uniform.csv`, `per_bin_success.csv`)
  and figures.
- `tests.py`, `run_experiment.py`.
