# Step 0-1: setup, environment, banks, evaluator (2026-11-28)

## Setup
- Python 3.12 venv in `.venv` (3.14 is too new for torch wheels).
- torch 2.11.0+cu128 (GPU is an RTX 5060, not the 5090 in the spec), stable-baselines3 2.9.2, gymnasium 1.4.0.
- Jupyter kernel registered as `cl175`.

## Decisions confirmed with the user
- Teachers probe on all 900 probe mazes; validation uses all 180 validation mazes.
- Runs are sequential inside the notebook.

## Banks
- probe 900, val 180, test 200 (23/23/22 x 7), gen 120. Seeds come from disjoint ranges per bank; hashes checked globally.

## Tests (all pass)
1. BFS shortest action sequence executed in the env terminates in exactly `bfs` steps.
2. Banks disjoint by seed and hash; 900 fresh training mazes avoid every bank hash.
3. Batched evaluator equals the env step by step (positions, success, length) for 2 fixed policies on 32 mazes.
4. Random policy runs: validation success 0.189.
