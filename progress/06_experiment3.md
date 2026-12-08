# 06 Experiment 3: stronger student + held-out frontier teacher

## Goal
Test the most promising combination from the lessons: a stronger student (CNN, CNN + LSTM) and a frontier teacher
that probes held-out mazes, targets bins with success in [0.2, 0.8] and mixes in 50% uniform sampling. Compare with
uniform at 1M steps and at the full budget (8M). Full plan: `exp3/README.md`.

## Plan
1. `tests`: banks equal experiment 2, held-out probe bank disjoint, evaluator == env for all three students
   (including LSTM state handling), frontier rule.
2. `bench`: s/block per student on CPU and GPU; set `student_device` in `exp3/config.py`.
3. `smoke`: 3 blocks of every arm.
4. Full: 3 students x 2 curricula x 3 seeds = 18 runs (`bash exp3/run_parallel.sh`), possibly CNN first.
5. `analyze`, then write `exp3/results/RESULTS.md` against the pre-registered hypotheses H1-H3.

## Status (2026-12-01)
- Code written in `exp3/` (config, students, curricula, train, analysis, tests, CLI, parallel launcher, README).
- Installed `sb3-contrib==2.9.2` in `.venv` (RecurrentPPO).
- `tests` passed (2026-12-01) on the first try: banks identical to experiment 2, held-out probe bank disjoint,
  evaluator == env for MLP, CNN and CNN+LSTM (LSTM state handled per maze), frontier rule. Config hash `5c48c4cc`.
- `bench` (pure training, s/block): MLP cpu 1.35, CNN cuda 1.50 (cpu 11.3), LSTM cuda 7.0. So CNN and LSTM run on
  the GPU (`student_device` in config.py; not part of the hash). Estimated alone: MLP 23 min, CNN 26, LSTM about 2 h.
- `smoke --curricula F`: all three students run with the frontier teacher.
- Running (started 2026-12-01): `bash exp3/run_parallel.sh`, 3 workers (one per seed, 2 threads each), order MLP,
  CNN, LSTM within each worker. Logs `exp3/results/run_s{0,1,2}.log`. Both models of every run are saved.

## Local run cancelled, moved to Google Colab (2026-12-01)
- The local run (3 workers) was stopped by request after about 10 minutes; no run had finished (only 3 partial
  `mlp-U_s*_model_1M.zip` checkpoints, which will be replaced). Local estimate had been about 10 h.
- Added sharding for several machines: `exp3/jobs.py` (deterministic longest-run-first split), CLI options
  `plan`, `--shard/--num-shards`, `--runs`, `--root`, `--bank-root`; a maze-bank fingerprint check
  (`4f79a51c6cfe`); `exp3/colab_worker.ipynb`; `exp3/make_colab_bundle.py` (builds `exp3_colab_bundle.zip`).
- Verified locally (no training): banks rebuilt from scratch give the same fingerprint and config hash; tests pass.
- Recommended: 6 Colab GPU instances, about 3.2 h each. Results go to `MyDrive/cs175/exp3/results/`.
- Next: user runs the shards on Colab; then copy `runs/` back to `exp3/results/runs/`, run `analyze`, write RESULTS.md.
