# Progress tracker

Notebook: `curriculum_mazes.ipynb` (single source of truth). Results: `results/`.
Run control: env var `CL_STAGE` = tests | pilot | teacher | smoke | full.

| Step | Description | Status |
|---|---|---|
| 0 | Environment setup (.venv, torch cu128, SB3 2.9.2, kernel `cl175`) | done |
| 1 | Maze generator, env, banks, batched evaluator + tests | done |
| 2 | Pilot: device benchmark + arm A seed 0, gate 30-85% val success | v3 frozen, sampled primary (gate passed at 0.76) |
| 3 | Teacher loop: arm D seed 0 | done |
| 4 | Smoke test: arms B, C, E seed 0 | done |
| 5 | Freeze config, 3 seeds per arm | done (15 runs) |
| 6 | Final evaluation and plots | done, see results/RESULTS.md |
| 7 | Teacher improvement (D1-D4 screened on seed 0, D3 chosen, 3 seeds) | done, see progress/04 and results/RESULTS.md |
| 8 | Experiment 2 (wider bins, fixed training set, sparse reward), code in exp2/ | done, see exp2/results/RESULTS.md (teachers lose again; faster early only) |
| 9 | Overall conclusion and future directions | recorded in lessons/00_lessons.md |
| 10 | Experiment 3 (CNN / CNN+LSTM student, held-out frontier teacher, 1M and 8M), code in exp3/ | ready for Google Colab (6 shards), local run cancelled |
| 11 | Final submission: FinalReport.pdf, project.zip, individual contribution (exp3 reported as design only) | done, see progress/07_submission.md |

See the numbered files in this folder for details per step.
