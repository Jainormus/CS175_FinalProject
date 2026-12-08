The improved teacher now beats the original teacher clearly, but it only ties uniform sampling. I changed only the teacher; the student, step budget, probes
  and evaluation are exactly as before.

  What I tried. Each variant adds to the one before it. I picked the winner by validation score on seed 0 only, a rule I fixed before running anything.

  ┌──────────────┬─────────────────────────────────────────────────────────────────────────────────┬───────────────────────────┐
  │   Variant    │                                     Change                                      │ Validation score (seed 0) │
  ├──────────────┼─────────────────────────────────────────────────────────────────────────────────┼───────────────────────────┤
  │ D (original) │ none                                                                            │ 0.653                     │
  ├──────────────┼─────────────────────────────────────────────────────────────────────────────────┼───────────────────────────┤
  │ D1           │ Same random draws in every probe, and progress measured over the last 50 probes │ 0.611 (worse)             │
  ├──────────────┼─────────────────────────────────────────────────────────────────────────────────┼───────────────────────────┤
  │ D2           │ D1 plus limits meant to stop the teacher collapsing onto a few bins             │ 0.657                     │
  ├──────────────┼─────────────────────────────────────────────────────────────────────────────────┼───────────────────────────┤
  │ D3           │ D2 plus 30% uniform sampling instead of 10%                                     │ 0.671 (chosen)            │
  ├──────────────┼─────────────────────────────────────────────────────────────────────────────────┼───────────────────────────┤
  │ D4           │ D2 plus a fresh bin choice for every episode                                    │ 0.653                     │
  └──────────────┴─────────────────────────────────────────────────────────────────────────────────┴───────────────────────────┘

  Uniform scored 0.682 on the same measure.

  D3 on all 3 seeds (success on unseen mazes with sampled actions):

  ┌──────────────────┬───────┬───────────────────────┐
  │       Arm        │ Test  │ Unseen sizes 8 and 10 │
  ├──────────────────┼───────┼───────────────────────┤
  │ Uniform          │ 0.754 │ 0.746                 │
  ├──────────────────┼───────┼───────────────────────┤
  │ Original teacher │ 0.741 │ 0.729                 │
  ├──────────────────┼───────┼───────────────────────┤
  │ TSCL             │ 0.747 │ 0.731                 │
  ├──────────────────┼───────┼───────────────────────┤
  │ D3 teacher       │ 0.764 │ 0.748                 │
  └──────────────────┴───────┴───────────────────────┘

  - Against the original teacher: D3 is 2.3 points better on test and ahead on all 3 seeds. That deficit is fixed.
  - Against uniform it's a tie. D3 is 1 point higher on average, but seed 0 was the one used to pick it. On the two seeds it wasn't picked on, the test
    differences are -0.001 and +0.011. Its validation score is also slightly lower than uniform's. So the answer to the research question is still "no clear
    gain over uniform." Only the teacher got four tries at tuning; the other arms got none.
  - Why D3 works: most of the gain comes from the 30% uniform floor, which stops the teacher starving the easy bins. Each easy bin now gets about 12% of
    episodes, against about 4% before. The learned part still concentrates on a few bins, but its choices now move from easy to hard over training, which shows
    in figure 6.

  What failed:
  - Smoothing the progress signal alone (D1) made things worse. A cleaner signal just let the teacher commit harder to a few bins.
  - The limits in D2 (weight decay and an entropy bonus) didn't stop the teacher's weights growing.
  - Choosing a bin per episode (D4) didn't help.

  Why I left the student alone: the student is shared by all five arms, so changing it would mean rerunning all 15 runs. The diagnosis also pointed at the
  teacher, not the student.

  Not yet tried:
  - Much stronger limits on the teacher's weights, such as capping them or a 10x lower learning rate.
  - Starting the uniform share near 50% and lowering it over training.
  - Cheaper, less frequent probes. Progress has to be averaged over time anyway, so probing every block may not be needed.

  Everything is written up in these files:
  - results/RESULTS.md (new "Improved teacher" section)
  - results/teacher_improvement_summary.csv and results/teacher_improvement_runs.csv
  - results/figures/6_teacher_improvement.png
  - progress/04_teacher_improvement.md, plus a new step 7 row in progress/00_overview.md
  - lessons/00_lessons.md (what failed and what worked)