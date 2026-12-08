All 18 runs finished and every trained model is saved in exp2/results/runs/64cbde6a/. The teachers lose to uniform again, and by more than in
  experiment 1. Their one real gain is faster early learning.

  Test success on held-out mazes:

  ┌─────────────┬───────┬─────────────────────────┬──────────────────────────┐
  │     Arm     │ Test  │ Difference from uniform │ Unseen sizes (9, 13, 17) │
  ├─────────────┼───────┼─────────────────────────┼──────────────────────────┤
  │ Uniform     │ 0.351 │ -                       │ 0.163                    │
  ├─────────────┼───────┼─────────────────────────┼──────────────────────────┤
  │ Replay      │ 0.320 │ -3.1                    │ 0.139                    │
  ├─────────────┼───────┼─────────────────────────┼──────────────────────────┤
  │ TSCL        │ 0.309 │ -4.2                    │ 0.135                    │
  ├─────────────┼───────┼─────────────────────────┼──────────────────────────┤
  │ Teacher (D) │ 0.293 │ -5.8                    │ 0.100                    │
  ├─────────────┼───────┼─────────────────────────┼──────────────────────────┤
  │ Teacher D3  │ 0.285 │ -6.6                    │ 0.123                    │
  ├─────────────┼───────┼─────────────────────────┼──────────────────────────┤
  │ Fixed       │ 0.099 │ -25.2                   │ 0.065                    │
  └─────────────┴───────┴─────────────────────────┴──────────────────────────┘

  All three teachers are below uniform on test on every seed.

  What happened:
  - The teachers learn faster early. At 1M steps they reach about 0.30 on held-out mazes, against 0.21 for uniform. Uniform catches up by about
    2M steps and finishes ahead. TSCL's area under the curve is slightly above uniform's on all 3 seeds, but its final result is lower.
  - The "wasted steps" idea was wrong. Failed episodes in big mazes run to the step limit, so uniform spent 67% of its training steps on 15x15
    and 21x21 mazes. It still won on every maze size, including 5x5 and 7x7, so long exploration in big mazes seems to transfer to small ones.
  - The teachers retreat to small mazes. With sparse reward the big mazes show near-zero success, and the teachers' reward pushes them toward
    small bins they can already solve. D and D3 spent 42 to 55% of steps on 5x5 and 7x7, and 13 to 20% on bins already mastered.
  - The teachers encourage memorization. They measure progress on training mazes, which rewards memorizing them. TSCL scored highest on its
    training mazes (0.627) but has the largest gap to held-out mazes (0.318, against 0.236 for uniform).
  - D3 doesn't carry over. The best teacher from experiment 1 is the worst teacher here.

  For your report: the second experiment strengthens the first. Even in a setting built to favor teachers, uniform sampling gave the best final
  policy. Teachers only help when the training budget is small.

  Untested ideas (each changes the teacher, which this experiment deliberately did not do):
  - probe held-out mazes instead of training mazes;
  - measure progress per training step rather than per episode;
  - drop the zero-success penalty under sparse reward.

  Everything is in exp2/results/: the write-up RESULTS.md, four CSV tables and three figures. I also updated progress/05_experiment2.md and
  progress/00_overview.md (step 8 marked done), and added a results section to lessons/00_lessons.md.