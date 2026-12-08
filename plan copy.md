Build a single Jupyter notebook for a small curriculum-learning experiment
(CS 175 final project). Stack: Python, Gymnasium, Stable-Baselines3 PPO,
PyTorch, NumPy, pandas, matplotlib, tqdm. Runs locally on one machine with an
RTX 5090. Keep the code compact and readable. Put every parameter in one
Config dataclass at the top. Save results to disk after each run and skip
runs that already have results, so a kernel restart loses nothing.

QUESTION
Does an adaptive teacher that picks maze difficulty from student feedback
improve success on unseen mazes, compared with uniform, fixed-schedule and
replay curricula, under equal PPO step budgets?

ENVIRONMENT (Gymnasium)
- Grid mazes: each cell is a wall with probability p. Training bins: sizes
  7, 9, 11 x p in {0.10, 0.20, 0.30} = 9 bins.
- Generation: sample walls, pick start and goal, keep the maze only if BFS
  finds a path with length >= n-1. Store the BFS length, seed and layout hash.
  BFS never chooses actions.
- Observation: 3 binary 11x11 planes (walls, agent, goal), smaller mazes
  placed top-left and padded with walls, flattened to 363 values.
- Actions: up, down, left, right. Moving into a wall leaves the agent in place.
- Reward: +1 at the goal, -0.001 per step. End at the goal, truncate at 128.
- Each env has set_bin(b) and set_maze(m) so a curriculum controls what the
  next reset produces. Training mazes are generated fresh at reset and must
  not collide (by hash) with any stored bank.

MAZE BANKS (generated once, stored, mutually disjoint by seed and hash)
- Probe: 100 per training bin = 900 (training-only, used by teachers).
- Validation: 20 per training bin = 180.
- Test: 200, stratified across the 9 training bins.
- Generalization check (final evaluation only, never used for training,
  probing or tuning): sizes 8 and 10 x p in {0.10, 0.20, 0.30}, 20 each = 120.

BATCHED EVALUATOR
Write one function that takes a policy and a list of stored mazes, steps all
of them in parallel as NumPy arrays with one batched policy forward pass per
step, and returns per-maze success and path length. Use it for probes,
validation and final tests. Support sampled and deterministic actions. Check
it against the Gymnasium env on a few mazes.

STUDENT
- SB3 PPO, MlpPolicy with two hidden layers of 256. Start from: 16 envs x
  512 steps = 8,192 per rollout, batch 1024, 4 epochs, lr 3e-4, gamma 0.99,
  GAE 0.95, clip 0.2, entropy 0.01. Try device cpu and cuda in the pilot and
  keep the faster.
- One block = one call to learn(8192, reset_num_timesteps=False).
  245 blocks = 2,007,040 steps. Identical settings in every arm.

ARMS
A. Uniform: each episode draws a bin uniformly.
B. Fixed: nine stages ordered by size then p, 27 blocks each, remaining
   blocks on the hardest bin.
C. Replay (PLR-inspired): keep a buffer of training mazes seen so far, scored
   by mean absolute advantage from the rollout buffer for that maze's latest
   episode. Each episode: with probability 0.5 replay a buffered maze chosen
   by rank-prioritised score (temperature 0.1) mixed with 0.1 staleness
   weight, otherwise a fresh maze from a uniform bin.
D. Teacher (the proposed method): linear softmax contextual bandit trained
   with REINFORCE.
   - Probes: before training and after every block, run all 450 probe mazes
     with sampled actions. This gives success s[a] for every bin a; the
     result after block t is also the "before" for block t+1.
   - Input, 19 features: latest success for each of the 9 bins, latest
     progress (s_after - s_before) for each of the 9 bins, and f = fraction
     of training done. Progress starts at 0.
   - Policy with weights shared across bins: for each bin a build
     phi[a] = [s[a], progress[a], f*s[a], f*progress[a]] and compute
     logit[a] = w . phi[a] + bias[a]. One 4-value w for all bins, plus a
     per-bin bias. Everything starts at zero.
   - Probabilities = 0.9 * softmax(logits) + 0.1 * uniform over the 9 bins.
   - Each block, sample a bin independently for each of the 16 envs from
     these probabilities. Each env generates fresh mazes from its bin for
     the whole block.
   - Reward per bin: r[a] = (s_after[a] - s_before[a]) + 0.1*c[a] - 0.1*z[a],
     with c[a] = 4*s_before[a]*(1 - s_before[a]) and z[a] = 1 if both are
     zero else 0.
   - One REINFORCE update per block using all 16 samples:
     loss = -mean over envs of log prob(bin_i) * (r[bin_i] - baseline),
     where baseline is a running mean of past rewards (decay 0.9).
     Adam, lr 0.05.
   - Log per block: probabilities, sampled bins, s and r for every bin,
     w, and probe steps.
E.TSCL-average teacher. Same
   probes, rewards and per-env sampling as D, but no learned policy: keep a
   per-bin running average of r (alpha 0.3) and sample from
   0.9 * softmax(avg / 0.1) + 0.1 * uniform.
Probe episodes do not count toward the PPO budget; record them as overhead.

EVALUATION
- Validation every 10 blocks: success on the 90 mazes, for learning curves
  and area under the curve.
- Final checkpoint: one deterministic episode per maze (primary), plus
  sampled-action success (secondary), on the 200 test mazes and the 120
  generalization mazes. Same mazes for every model.
- Path efficiency on successes: BFS length / agent path length.
- 3 seeds per arm. Report mean and SD across seeds, success per bin,
  wall-clock time and probe/replay overhead per run.

PLOTS
1. Validation success vs PPO steps, one curve per arm with seed bands.
2. Final test success per arm.
3. Success by maze size 7, 8, 9, 10, 11 (8 and 10 unseen), one line per arm.
4. Heatmap of teacher bin probabilities over training.
5. Path efficiency per arm.

BUILD ORDER 
1. Maze generator, env, banks and batched evaluator, with tests: BFS agrees
   with env dynamics, banks are disjoint, evaluator matches the env, a random
   policy runs.
2. Pilot: arm A, one seed. Report the validation curve, per-bin success and
   time per run.
3. Teacher loop: arm D, one seed. Show rewards, bin probabilities and w over
   time.
4. Arms B and C (and E if enabled), one seed each as a smoke test.
5. Freeze the config, then run 3 seeds per arm.
6. Final evaluation and plots.

Keep a folder called progreess comprised of markdowns to keep track of what is being done
Keep a folder of lessons compiling up the failures and changes done to try and get better results
spin up sub agents