# Adaptive Curriculum for Reinforcement Learning Agents (CS 175 final project, Justin Le)

Can an adaptive teacher that picks maze difficulty from student feedback train a PPO student that beats uniform,
fixed-schedule and replay curricula on new mazes? Run `project.ipynb` from this folder (about 10 to 20 s on a CPU).
Tested with Python 3.12, torch 2.11, stable-baselines3 2.9.2, gymnasium 1.4.0, numpy, pandas and matplotlib
(sb3-contrib 2.9.2 only for `src/exp3`). The models are SB3 policy files, so use the same stable-baselines3 version
if loading fails. `project.html` shows every output if your environment differs.

## Top level
- `README.md`: this file, a one-line description of every file in `project/`.
- `project.ipynb`: demo notebook; loads sample mazes and 5 trained students, evaluates them, plots learning curves, teacher choices and example rollouts (good and bad).
- `project.html`: the executed notebook with all outputs.

## data/ (0.5 MB in total)
- `data/exp1_mazes.json`: experiment 1 held-out mazes: 200 test mazes (sizes 7, 9, 11) and 120 unseen-size mazes (8, 10).
- `data/exp2_mazes.json`: experiment 2 held-out mazes: 450 test mazes (sizes 5 to 21) and 180 unseen-size mazes (9, 13, 17).
- `data/exp1_val_curves.csv`: sampled validation success every 10 blocks for every experiment 1 run (all arms, seeds and teacher variants).
- `data/exp2_val_curves.csv`: the same for every experiment 2 run.
- `data/exp1_teacher_probs.csv`: per-block bin probabilities of teachers D and D3 (experiment 1, seed 0).
- `data/exp1_summary.csv`: experiment 1 results per arm, mean and SD over 3 seeds (test, unseen sizes, validation AUC, efficiency, cost).
- `data/exp1_teacher_improvement_summary.csv`: experiment 1 results including the tuned teacher D3.
- `data/exp2_summary.csv`: experiment 2 results per arm, mean and SD over 3 seeds, including the generalization gap.
- `data/reference_results.json`: per-maze final results saved during training for the 5 exported models, used to check the notebook's evaluator.

## models/ (trained students, SB3 policy weights without optimizer state)
- `models/exp1_uniform_s0.zip`: experiment 1, uniform curriculum (arm A), seed 0.
- `models/exp1_teacher_s0.zip`: experiment 1, bandit teacher (arm D), seed 0.
- `models/exp1_teacherD3_s0.zip`: experiment 1, tuned bandit teacher (D3), seed 0.
- `models/exp2_uniform_s0.zip`: experiment 2, uniform curriculum (arm A), seed 0.
- `models/exp2_teacher_s0.zip`: experiment 2, bandit teacher (arm D), seed 0.

## src/ (all code written for the project)
- `src/maze_demo.py`: helpers for the notebook: load mazes and models, batched evaluator, rollout drawing.
- `src/exp1/curriculum_mazes.ipynb`: experiment 1 notebook (outputs removed): maze generator, environment, banks, evaluator, tests, 5 curricula, training loop, analysis, teacher variants D1 to D4.
- `src/exp1/curriculum_mazes.py`: the same notebook exported as a Python script.
- `src/exp2/README.md`: experiment 2 design and how to run it.
- `src/exp2/__init__.py`: package marker.
- `src/exp2/config.py`: every experiment 2 parameter in one dataclass, with the config hash.
- `src/exp2/mazes.py`: maze generator (BFS-filtered), bins, fixed training levels and held-out banks.
- `src/exp2/env.py`: Gymnasium maze environment and the batched evaluator.
- `src/exp2/curricula.py`: uniform, fixed, replay (PLR-inspired), bandit teacher (D, D3) and TSCL curricula.
- `src/exp2/train.py`: PPO training loop in blocks, validation, final evaluation, run caching.
- `src/exp2/analysis.py`: tables and figures from finished runs.
- `src/exp2/tests.py`: correctness checks (BFS vs env, bank disjointness, evaluator vs env).
- `src/exp2/run_experiment.py`: command line entry point (tests, smoke, pilot, full, analyze).
- `src/exp3/README.md`: experiment 3 design (CNN and CNN+LSTM students, held-out frontier teacher) and pre-registered hypotheses.
- `src/exp3/__init__.py`: package marker.
- `src/exp3/config.py`: experiment 3 parameters.
- `src/exp3/students.py`: CNN feature extractor, MLP / CNN / CNN+LSTM students, evaluator that carries LSTM state.
- `src/exp3/curricula.py`: uniform and frontier teacher (held-out probes, success band 0.2 to 0.8, 50% uniform mix).
- `src/exp3/train.py`: training loop with a 1M-step checkpoint.
- `src/exp3/analysis.py`: tables and figures for experiment 3.
- `src/exp3/tests.py`: correctness checks for experiment 3.
- `src/exp3/jobs.py`: splits the 18 runs into shards for several machines.
- `src/exp3/run_experiment.py`: command line entry point for experiment 3.
- `src/exp3/run_parallel.sh`: launches 3 seed workers in parallel.
- `src/exp3/make_colab_bundle.py`: packs the code for Google Colab.
- `src/exp3/colab_worker.ipynb`: Colab notebook that runs one shard.
- `src/tools/export_demo_assets.py`: exports the data files and models in this folder from the full runs.
- `src/tools/make_notebook.py`: writes `project.ipynb`.
- `src/tools/build_project.py`: copies the sources, executes the notebook, checks this README and builds project.zip.
- `src/tools/make_report_figures.py`: draws the report's diagram and maze figures.
- `src/tools/build_report.py`: renders the report and the individual contribution page to PDF with headless Chrome.

The exp2 and exp3 packages are run from `src/` (for example `python -m exp2.run_experiment tests`); exp3 imports
the environment from exp2.
