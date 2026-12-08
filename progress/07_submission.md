# 07 Final submission (2026-12-08)

Everything for the course submission lives in `submission/`.

| Deliverable | File | Status |
|---|---|---|
| Report (5 to 7 pages + appendix) | `submission/FinalReport.pdf` | done: 7 pages body and references, 2-page appendix |
| Code and demo | `submission/project.zip` (single `project/` folder, 13 MB) | done |
| Individual contribution | `submission/IndividualContribution_58636917.pdf` | done, 1 page (solo project) |

## project/ contents
- `project.ipynb` + `project.html`: loads 5 trained students and the held-out mazes, evaluates them, plots curves,
  teacher heatmaps and good/bad rollouts. About 12 s to execute (limit 60 s).
- `models/`: exp1 A, D, D3 and exp2 A, D (seed 0), saved as SB3 policy weights without optimizer state
  (1.5 MB and 4.2 MB each instead of 4.7 and 12.6 MB).
- `data/` (0.5 MB): test and unseen-size banks as JSON, validation curves of every run, teacher probabilities, summaries.
- `src/`: exp1 notebook (+ .py export), exp2 and exp3 packages, the demo module and the build tools.
- Check: the standalone evaluator in `src/maze_demo.py` reproduces the saved per-maze final results exactly
  (deterministic and all 5 sampled episodes) for all 5 models.

## How to rebuild (from the repo root)
1. `.venv/Scripts/python.exe submission/tools/export_demo_assets.py` (needs the full run folders on disk)
2. `.venv/Scripts/python.exe submission/tools/make_report_figures.py`
3. `.venv/Scripts/python.exe submission/tools/build_report.py` (headless Chrome prints the PDFs)
4. `.venv/Scripts/python.exe submission/tools/build_project.py` (copies src, executes the notebook, checks the README, zips)

## Decisions
- Experiment 3 is reported as design only (user decision): the Colab runs did not finish.
- Only the demo models are in git; the full run folders (about 350 MB of models and pickles) stay on disk and are
  git-ignored.
- Citations were checked against the publishers' pages (PMLR, NeurIPS, JMLR, arXiv) before use.
