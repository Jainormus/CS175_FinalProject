# Lessons, failures and changes

Each entry: what happened, why, what we changed.

## Environment
- Python 3.14 had no packages and is too new for torch wheels: used the 3.12 install for the venv.
- GPU is a Blackwell card: torch must come from the cu128 index; verified with a real matmul, not only `is_available()`.

## Evaluator test
- First evaluator-vs-env check used a random linear policy that never reached the goal (0 successes), so the
  success/length branch was untested. Added a goal-seeking test policy (reads the obs planes, no BFS) so the
  check covers both successful and truncated episodes.

## Spec review (subagent) fixes before the pilot
- Config hash included `device`, so a different benchmark winner would silently retrain everything: excluded
  device, torch_threads, bench_blocks and the gate thresholds from the hash.
- Bank cache was not keyed to bank parameters: file name now includes a hash of the bank fields.
- Removed an unused `n_blocks` override in `run()` that could have cached a short run as a full one.
- Block boundaries: episodes in progress kept the previous bin's maze for up to 128 of the 512 steps per env.
  B (at stage changes), D and E (every block) now restart all envs when bins are assigned.
- TSCL (E) now updates all 9 running averages, since r is measured for every bin.
- Added probe time to the overhead table; imported `display` explicitly.

## Pilot gate failure (deterministic success 3%)
- Cause: deterministic argmax on a memoryless MLP loops when a move is blocked (observation does not change),
  90% of failures are stuck in place. Sampled-action success is 54%.
- Not yet changed: waiting for the user to choose how to adjust settings.

## Pilot fix chosen by the user: loop-breaking obs, keep deterministic primary, 4x budget
- The user picked "previous-position plane". Checked before building it: after a blocked move, previous position
  equals current position, so a second blocked move gives an identical obs and argmax still loops. A last-action
  one-hot fails the same way. Used a **visit-count plane** instead (min(count, 16) / 16 per cell): the count at the
  stuck cell rises every step, so the obs keeps changing. Same intent, mechanism that actually works.
- Budget raised to 980 blocks (8,028,160 steps). Arm B stages scaled to 108 blocks each.
- The first pilot (3 planes, 245 blocks) is kept only in these notes; its results directory was under a different
  config hash.

## Pilot v2 failure (visit plane + 4x budget): deterministic 17%, sampled 70%
- The visit-count plane helped (det 3% -> 17%) but did not fix it: 99% of deterministic failures are stuck in
  place from about step 2. Adding the information is not enough if training never rewards using it: with
  ent_coef 0.01 the trained policy stays stochastic, and random escapes in training hide the wall-pushing argmax.
- Lesson: a deterministic metric for a policy trained only with stochastic rollouts needs training pressure
  against no-op moves (bump penalty, lower or annealed entropy, or masking blocked moves), not only more observation.
- Sampled success flattens around 0.65-0.70 after block 350, so the extra budget helped mostly in the first 2M steps.

## Change for pilot v3 (chosen by the user): wall-bump penalty
- A move into a wall now gives -0.01 instead of -0.001. The visit plane is kept, as is the 980-block budget.

## Pilot v3 failure (bump penalty): deterministic 20%, sampled 76%
- The bump penalty raised sampled success (0.70 -> 0.76) but deterministic only 0.17 -> 0.20.
- Ruled out a bug: SB3's own deterministic predict in the gym env matches the batched evaluator.
- Root issue: the memoryless policy stays uncertain (top-action prob about 0.6) on unseen random mazes, so
  argmax is a weak summary of it. Three env/reward changes moved det from 3% to 20%; sampled success is the
  property this policy class actually has.
- The visit plane saturating at 16 recreates a fixed point after 16 bumps; an unsaturated count would keep
  changing the obs.

## Freeze
- Decision: sampled-action success is the primary metric (deterministic secondary). Final sampled evaluation uses
  5 episodes per maze to cut noise in the primary metric.
- Bug caught by a 4-block smoke test of every arm before the long run: the teacher's float32 softmax did not sum to
  exactly 1, so `rng.choice` raised. Probabilities are now renormalized in float64. Lesson: smoke-test every code path
  for a few blocks before launching hours of runs; the pilot only exercised arm A.

## Observation from arm D seed 0 (not changed: config is frozen)
- The REINFORCE teacher's shared weights grow without bound (|w| about 28 by the end, with Adam at lr 0.05), so the
  bin distribution collapses to nearly one bin, held only by the 10% uniform mix. Possible fixes for future work:
  a lower teacher lr, weight decay or an entropy bonus on the teacher, or normalized advantages.

## Run interruption (2026-11-28, about 21:37)
- Claude Code stopped the background notebook job because the machine ran low on memory while the session was idle.
  14 of 15 runs were already saved; only E seed 2 (about 13 min in) was lost. The skip-if-saved design meant the
  restart only had to redo that one run. Lesson: per-run saving paid off; for longer jobs, consider saving
  intra-run checkpoints too.

## What the final results taught us
- Uniform sampling was a strong baseline: no curriculum beat it on any primary metric. When every bin is learnable
  within the budget and the test covers all bins, keeping all of them in the mix is hard to beat.
- The bandit teacher's failure mode was collapse, not slowness: unbounded shared weights made it nearly one-hot on
  hard bins, starving the easy and large-sparse bins (11x11 p=0.1: 0.82 vs 0.88 to 0.92 for uniform and TSCL).
  Ideas for a follow-up: teacher weight decay or an entropy bonus, a lower lr, or a larger uniform mix.
- Fixed schedules that move on permanently lose ground (B ends 10 to 18 points behind). Replay at 50% reduces
  layout diversity and slowed learning on this generalization task.
- Wall-clock numbers measured under memory pressure (C, D, E seed 2) were inflated by about 30%; report the
  timings from clean runs.
- Getting the evaluation metric right took 3 pilot iterations. A pilot that checks both deterministic and sampled
  success early would have surfaced the memoryless-argmax problem on day one.


## More final notes results learnings 
- Why the teacher fell short: its weights grow without limit, so it ends up sampling almost only the hard 9x9 and 11x11 bins. The easy bins and 11x11 p=0.1 get starved (0.82 there, against 0.92 for uniform).
- TSCL: it stays close to uniform and scores close to uniform.
- Fixed schedule: clearly the worst arm.
- Replay: learns more slowly, because half its episodes reuse mazes it has already seen.
- Probe cost: the teachers' probes used about 7 to 8 times the PPO step budget in extra environment steps. This is logged as overhead and not counted against the budget.

## Why the teacher lost (diagnosis, 2026-11-29)
- The learning-progress reward was almost pure noise: true progress is about 0.0005 per block, and sampling noise
  between probes is about 0.043 (lag-1 autocorrelation of progress about -0.5). So r was about 99% the c bonus,
  and the teacher learned "pick bins near 50% success", then collapsed (entropy 2.2 -> 0.7) and starved the easy bins.
- The negative weight on progress was regression to the mean, not a real preference.
- Common random numbers in probes (same seed, noise pre-drawn per step and maze) reduce progress noise by only
  10-25%: a PPO block changes enough actions that trajectories diverge. Smoothing over time is required.
- Implementation detail: CRN needs noise indexed by (step, maze). Drawing noise for the active subset each step
  (the original evaluator) breaks pairing as soon as mazes finish at different steps.
- Student changes were ruled out: the student is shared by all arms, so any change would force rerunning all 15
  runs, and the diagnosis points at the teacher.

## Teacher improvement results (2026-11-29)
- **Failure: smoothing alone made things worse.** D1 (CRN + 50-probe OLS progress) had the lowest val AUC (0.611).
  A cleaner progress signal fed to an unbounded REINFORCE teacher just let it commit harder (max prob 0.69).
- **Failure: weight decay 0.01 did not bound the weights.** abs(w) still ended at 29 to 37 in D2-D4. With Adam-style
  steps of size lr = 0.05 every block, decay of 0.01 is far too weak. The entropy bonus alone did not prevent collapse.
- **Failure: per-episode sampling (D4) did not help** (AUC 0.653, easy share 7%). Faster feedback of the teacher's
  choices into the student is not what was missing.
- **What worked: a large uniform floor (eps 0.3, D3).** Val AUC 0.671 on seed 0, and on 3 seeds test 0.764 vs 0.741
  for the spec teacher, ahead of D on all 3 seeds. Lesson: in this task, every bin keeps being useful (generalization
  to new layouts), so a teacher should never starve any bin. Most of the gain comes from staying closer to uniform.
- **Honest comparison to uniform: a tie.** D3 - A test is +1.0 points on average but -0.001 and +0.011 on the two
  seeds not used for selection, and val AUC is slightly lower. D also got a tuning budget (4 variants) that the
  other arms did not.
- **Process lesson:** fixing the selection rule (val AUC on one seed, no test peeking) before running made it
  possible to report the held-out seeds separately and avoid overclaiming.
- **Next things to try** (not run): a much stronger bound on the teacher (clip abs(w), or lr 0.005), eps scheduled
  from 0.5 down, or mixing the teacher with uniform 50/50 at the episode level; and fewer, cheaper probes (for
  example 270 mazes every 5 blocks) since temporal smoothing is needed anyway.

## Experiment 2 design (2026-11-30)
- **Why it was attempted:** experiment 1 gave the teacher no room. Every bin was learnable and useful, fresh mazes
  every episode meant no generalization gap, and shaped reward made progress smooth. A teacher can only beat uniform
  if uniform wastes steps.
- **What changed:** trivial (5x5) and near-unsolvable (15x15, 21x21) bins, a fixed set of 600 training levels, and
  sparse reward. The curricula were left exactly as in experiment 1, so any difference comes from the setting.
- **Choice to watch:** under sparse reward the student might learn nothing on 15x15 and 21x21 within the budget for
  any arm, or the fixed set may be memorized. Both show up in the pilot (per-bin success, training-level vs held-out
  curves), so check them before the full run.
- **Infrastructure:** moved from a notebook to a package (`exp2/`) with a CLI; every run is cached on its own, so
  interruptions (like the experiment 1 low-memory kill) cost at most one run.
- **Pilot observation (not a failure):** under uniform, only about 9% of PPO steps land on bins that are mastered
  or unsolved, because sizes 15 and 21 get partly solved on their (memorized) training levels. The bigger new
  effect is the generalization gap (0.62 train levels vs 0.36 test). Watch whether teachers, which probe training
  levels, chase memorization progress instead of held-out progress.

## Experiment 2 results (2026-11-30)
- **Failed hypothesis: "uniform wastes steps on unsolvable bins".** Uniform spent 67% of its PPO steps on 15x15 and
  21x21 (failed episodes run to the step limit), and still won on every maze size, including 5x5 and 7x7. Long
  exploration in big mazes transferred to small ones. Lesson: measure waste by transfer, not by success on the bin.
- **Why the teachers lost:** under sparse reward, big bins have near-zero probe success, so the zero-success
  penalty and the 50%-success bonus both steer the teachers to small, solvable bins (42-55% of steps on sizes 5
  and 7, 13-20% on mastered bins). Probing training levels also rewards memorization: TSCL had the best
  training-level success (0.627) but the largest generalization gap (0.318).
- **What did work:** teachers reach 0.30 validation success about 2x faster (1M vs 2M steps). A teacher is useful
  for a small budget, not for the final policy here.
- **D3 did not transfer:** the best teacher of experiment 1 was the worst teacher here. A setting-specific choice
  (its uniform floor over 15 bins puts only 2% on each bin) should not be assumed to carry over.
- **Infrastructure:** 3 parallel seed workers with 2 torch threads each gave about 1.6x the throughput of one
  sequential process (runs about 33-39 min each instead of 20, three at a time).
- **What would change next (not run):** probe held-out levels instead of training levels, measure progress per
  step rather than per episode bin, and drop the zero-success penalty under sparse reward.

## Overall conclusion across experiments 1 and 2 (2026-12-01)
- **Possible dead end:** for this environment, this student (memoryless PPO + MLP) and this teacher family (bandit /
  TSCL teachers that choose a bin from probe-measured learning progress), adaptive teaching does not seem to be a
  working angle for improving final performance or generalization. About 30 teacher runs, no win over uniform on
  final held-out success: a tie at best (exp 1), 4 to 7 points worse on every seed (exp 2).
- **Suggested wording for the report:**
  > "Across two task distributions, including one designed to favor adaptive curricula (wider difficulty range,
  > finite training set, sparse reward), learning-progress bandit teachers did not improve final held-out success
  > over uniform sampling and were 4 to 7 points worse in the second setting. They learned faster early in training.
  > We attribute this to a low signal-to-noise progress estimate, probe-on-training-levels feedback that rewards
  > memorization, and the transfer value of the diverse experience that uniform sampling already provides. We did not
  > test generative teachers, held-out probing, or recurrent students."
- **Scope limits (do not overclaim):** only one teacher family was tested and tuning was light (4 variants, 1
  seed, exp 1 only). Teachers did help early (about 2x faster to 0.30 val in exp 2), so they may suit small budgets.
  The memoryless student caps what any curriculum can achieve.

## Changes that could still make a teacher helpful (not tested)
Ranked by expected value, with the failure each one targets.

Teacher:
1. **Probe held-out levels, not training levels.** Targets memorization chasing (exp 2). The reward then measures
   generalization progress. Needs a separate probe bank (not val or test).
2. **Reward with a low-noise progress signal.** Targets the signal-to-noise problem (exp 1). Options: the student's
   own training-episode success per bin (free, many episodes), value-loss or TD-error drop per bin, or the absolute
   learning progress of fast-vs-slow moving averages (as in ALP-GMM). Also removes most probe cost.
3. **Never starve a bin, decide only the tilt.** Targets collapse and lost diversity. Mix with uniform 50/50 at the
   episode level, or cap each bin at for example 2x its uniform share.
4. **Remove the zero-success penalty and the 50%-bonus under sparse reward.** Targets the retreat to small mazes
   (exp 2). Replace with a frontier rule: target bins with success in 0.2 to 0.8 on held-out probes.
5. **Teach at the level of single mazes, not bins.** Full PLR (Jiang et al.): score each maze by positive value loss,
   rank-based sampling with staleness, replay only levels already seen ("robust PLR"). Arm C was a simplified version.
6. **Account for step cost, not episode count.** Big-maze failures cost 126 steps; uniform-over-episodes is really
   67% big mazes by steps. A teacher could choose per step (progress per PPO step).
7. **Generative teachers** (PAIRED, ACCEL): create mazes at the frontier instead of choosing from fixed bins.

Student:
1. **Memory (LSTM or GRU policy, e.g. sb3-contrib RecurrentPPO).** Targets the main capacity limit: the
   memoryless policy loops (deterministic success about 0.2). A stronger student has more room for any curriculum.
2. **Convolutional encoder** instead of an MLP on flattened planes: translation-invariant features should transfer
   across maze sizes (the gen split).
3. **Egocentric or partially observed view** (agent-centred crop): makes maze size irrelevant to the input and
   favors transfer from small to big mazes, which is where curriculum ordering could matter.
4. **Larger budget per run or shorter episodes on hard bins.** Only if the goal is final performance; the teachers'
   only clear win was speed, so a smaller budget is the setting where they are most likely to beat uniform.

Most promising single test: a recurrent or CNN student + a teacher that probes held-out levels with a frontier
target and a 50% uniform mix, compared with uniform at both a small (1M steps) and the full budget.

## Experiment 3 design (2026-12-01)
- **Why it was attempted:** it combines the top student and teacher fixes from the conclusion above into one test,
  so a null result here would be much stronger evidence against teaching in this domain.
- **Choices made and why:**
  - The teacher uses the success level, not progress: experiment 1 showed progress estimates are mostly noise.
  - It probes a new held-out bank: experiment 2 showed training-level probes reward memorization.
  - The 50% uniform mix and a fixed [0.2, 0.8] frontier, no learned weights: removes the collapse and the
    retreat to easy bins, and leaves nothing to tune.
  - Bins are drawn per episode, with no block restarts: restarts would cut the LSTM's memory mid-episode.
  - Both a 1M and an 8M evaluation: the teachers' only previous win was early speed.
- **Risks to check before the full run:** LSTM speed on CPU (may need the GPU), and whether any bin is ever inside
  [0.2, 0.8] for the big mazes (if not, the frontier only re-weights small and medium bins).
- **Compute (experiment 3):** the CNN is 7.5x slower on the CPU than on the GPU (11.3 vs 1.5 s/block), and the LSTM
  student costs about 5x the MLP even on the GPU. Three local workers sharing one GPU would have taken about 10 h, so
  the runs were split across Google Colab instances. When splitting across machines, rebuild data from seeds and check a
  fingerprint, instead of shipping pickles, and keep device and paths out of the config hash.

## Final submission (2026-12-08)
- **Model size:** SB3 `.zip` models carry the Adam optimizer state, about two thirds of the file. Saving only the policy
  (`model.policy.save`) cut each demo model from 4.7 / 12.6 MB to 1.5 / 4.2 MB, and `ActorCriticPolicy.load` reloads it.
- **Verify the demo against the saved runs:** the demo evaluator reuses the Gumbel-max sampling with the same seeds, so
  it reproduced every saved per-maze result exactly. That check would have caught any change in the observation encoding.
- **Page-limit checks without PDF tools:** no LaTeX, pandoc or poppler on this machine. The report is HTML printed by
  headless Chrome; page counts come from counting `/Type /Page` objects, and section positions from printing
  truncated copies of the HTML.
- **Failed:** a Python heredoc that wrote `
` into source code turned it into real newlines and broke string
  literals; and the Write tool turned a `—` escape into the character itself, which then tripped the em-dash
  check. Use `chr(0x2014)` in code that checks for it.
- **Push:** the first `git push` waited on the Git Credential Manager sign-in window; run it early so a sign-in prompt
  does not block the end of the work.

