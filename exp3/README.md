# Experiment 3: a stronger student and a held-out frontier teacher

## Why
Experiments 1 and 2 found that learning-progress bandit teachers never beat uniform sampling on final held-out
success (see `lessons/00_lessons.md`). The measured causes were:
1. **Noisy signal:** per-block progress was about 1% of the probe noise (experiment 1).
2. **Memorization chasing:** the teachers probed training levels, so they rewarded progress the student could get
   by memorizing; TSCL had the best training-level success and the worst generalization gap (experiment 2).
3. **Retreat to easy bins:** the zero-success penalty and the 50%-success bonus pushed the teachers onto small,
   solved mazes and starved the rest (experiment 2).
4. **Weak student:** the memoryless MLP gets stuck in loops (deterministic success about 0.2), which caps what any
   curriculum can do.

The teachers' one win was speed: in experiment 2 they reached 0.30 validation success at about 1M steps, against
about 2M for uniform. Experiment 3 targets each cause with one design and also measures the small budget.

## Design
| Cause | Change in experiment 3 |
|---|---|
| Weak student | Two new students: **CNN** (3 conv layers on the 4 x 21 x 21 planes, feedforward PPO) and **CNN + LSTM** (same CNN, 128-unit LSTM, RecurrentPPO from sb3-contrib). The experiment 2 **MLP** student stays as the reference. |
| Memorization chasing | The teacher probes a new **held-out probe bank** (`tprobe`: 20 mazes per bin, never trained on, disjoint from val, test and gen). |
| Noisy signal | No progress signal at all: the teacher uses the **success level** per bin, which is far less noisy than a difference of two noisy probes. Probes use common random numbers and are smoothed with an EMA (0.3), every 5 blocks. |
| Retreat to easy bins, collapse | **Frontier rule:** target bins with smoothed held-out success in **[0.2, 0.8]**. If none, target the bins closest to that range. **50% uniform mix:** every bin always keeps at least 3.3% of episodes. |
| Block-level choices | Each episode draws its bin from the mixture (no block restarts, which would also cut LSTM memory). |

Frontier teacher distribution, recomputed after every probe:

    p(b) = 0.5 / 15 + 0.5 * frontier(b),   frontier = uniform over bins with 0.2 <= s_b <= 0.8

**Unchanged from experiment 2:** the task distribution (15 bins: sizes 5, 7, 11, 15, 21 x p 0.1, 0.2, 0.3), the 600
fixed training levels, sparse reward, horizons, val/test/gen banks (same seeds, so the same mazes), the PPO
hyperparameters except the network, the budget (980 blocks = 8,028,160 steps), sampled success as primary metric.

## Arms
3 students x 2 curricula x 3 seeds = 18 runs.

| | Uniform (U) | Frontier teacher (F) |
|---|---|---|
| MLP | `mlp-U` (replicates experiment 2 arm A) | `mlp-F` |
| CNN | `cnn-U` | `cnn-F` |
| CNN + LSTM | `lstm-U` | `lstm-F` |

## Budgets
Every run is evaluated twice with the full final evaluation (train levels, test, gen; 5 sampled episodes per maze):
- **1M steps** (block 123, 1,007,616 steps): the small-budget comparison. Model saved as `<run>_model_1M.zip`.
- **8M steps** (block 980): the full budget. Model saved as `<run>_model.zip`.

## Pre-registered comparisons (decided before any run)
Primary metric: sampled test success. All comparisons are paired by seed (same env and init seeds).
- **H1 (small budget):** F > U at 1M steps, for each student.
- **H2 (full budget):** F >= U at 8M steps, for each student. This is the claim experiments 1 and 2 could not support.
- **H3 (student):** CNN and CNN + LSTM beat MLP under uniform at 8M, and reduce the generalization gap.
- Reported per student: F - U on test, gen, val AUC (up to that budget) and gap, with per-seed values.
- A hypothesis is supported only if the mean difference is positive and positive on at least 2 of 3 seeds.
  With 3 seeds this is descriptive, not a significance test.
- No tuning: the teacher parameters above are fixed before running. If a pilot shows a bug, it is fixed and logged
  in `lessons/`; parameter changes after seeing results are reported as such.

## Cost and how to run
The CNN and especially the LSTM student are slower than the MLP (experiment 2 MLP runs took about 20 min alone,
33 to 39 min with 3 in parallel). Run `bench` first and set `student_device` in `config.py` if the GPU is faster
for the CNN or LSTM (for the MLP the CPU was faster). Teacher probe cost: 300 mazes every 5 blocks.

From the project root:
```
.venv/Scripts/python.exe -m exp3.run_experiment tests      # correctness checks, no training
.venv/Scripts/python.exe -m exp3.run_experiment bench      # s/block per student on cpu and cuda
.venv/Scripts/python.exe -m exp3.run_experiment smoke      # 3 blocks of every arm, nothing saved
bash exp3/run_parallel.sh                                  # 3 seed workers in parallel (2 threads each), then analyze
.venv/Scripts/python.exe -m exp3.run_experiment analyze    # tables and figures from existing runs
```
A cheaper first pass: `bash exp3/run_parallel.sh cnn` (6 runs), then add `lstm` and `mlp` later; finished runs are
skipped, so nothing is redone.

Requires `sb3-contrib==2.9.2` (installed in `.venv`, matches stable-baselines3 2.9.2).

## Outputs (`exp3/results/`)
- `runs/<hash>/<student>-<curriculum>_s<seed>.pkl`: full logs (validation curves, per-block teacher probabilities
  and probes, both final evaluations). `_model_1M.zip` and `_model.zip`: the trained models.
- `runs_summary.csv` (one row per run and budget), `summary.csv` (mean ± SD), `paired_F_minus_U.csv`.
- `figures/1_val_curves.png` (U vs F per student, 1M marked), `2_test_1M_vs_full.png`, `3_size.png`,
  `4_frontier_probs.png`.

## Files
- `config.py`: every parameter. `students.py`: CNN extractor, the three students, batched evaluator (carries LSTM
  state per maze). `curricula.py`: context with the held-out probe bank, Uniform and Frontier. `train.py`: training
  loop with the 1M checkpoint. `analysis.py`, `tests.py`, `run_experiment.py`, `run_parallel.sh`.
- The environment, maze generator and banks are imported from `exp2/` unchanged.

## Running on several Google Colab instances
The 18 runs are split into shards with `exp3/jobs.py` (longest-run-first, using the measured costs). Every machine
computes the same split, so shard k always means the same runs. See the split for any number of instances:
```
.venv/Scripts/python.exe -m exp3.run_experiment plan --num-shards 6
```
| Instances | Runs per instance | Estimated wall-clock |
|---|---|---|
| 3 | one seed each (6 runs) | ~6.3 h |
| 6 (recommended) | 1 LSTM + 1 CNN + 1 MLP run | ~3.2 h |
| 9 | 6 instances with 1 LSTM run each, 3 with 4 CNN/MLP runs | ~2.3 h |

Estimates are from an RTX 5060; an L4 or A100 should be similar or faster (the env stepping is CPU-bound).

Steps:
1. Locally: `.venv/Scripts/python.exe exp3/make_colab_bundle.py` creates `exp3_colab_bundle.zip` (the exp2 and exp3
   code only). Upload it to Google Drive at `MyDrive/cs175/exp3_colab_bundle.zip`.
2. Upload `exp3/colab_worker.ipynb` to Colab. Open one copy per instance, choose a GPU runtime, set `SHARD` (0 to
   NUM_SHARDS - 1, different on each) and the same `NUM_SHARDS` on all, then Run all.
3. Each instance: mounts Drive, unzips the code, installs `stable-baselines3==2.9.2 sb3-contrib==2.9.2
   gymnasium==1.4.0`, runs `tests`, then runs its shard. Results and both models of every run go straight to
   `MyDrive/cs175/exp3/results/runs/5c48c4cc/`, and a log to `.../results/logs/shard<k>.log`.
4. If an instance disconnects, run all again on it: finished runs are skipped, only the run in progress restarts.
5. When `plan` shows every run as `(done)`, either run `analyze` in Colab (last cell), or download
   `MyDrive/cs175/exp3/results/runs/` into the local `exp3/results/runs/` and run
   `.venv/Scripts/python.exe -m exp3.run_experiment analyze`.

Safety checks for mixing machines:
- The maze banks are rebuilt on each instance from fixed seeds (no pickles are shipped, which avoids numpy version
  problems). `Context` checks a fingerprint of every maze against the reference (`expected_bank_fingerprint` in
  `config.py`) and stops if anything differs. Verified locally by rebuilding the banks from scratch.
- The config hash ignores the device, threads, root and bank folder, so runs from every machine land in the same
  `runs/5c48c4cc/` folder and are comparable. Instances write different files, so they never collide.
- GPU vs CPU runs are not bit-identical, but seeds pair the arms within a run in the same way on every machine.
