"""Writes submission/project/project.ipynb (run from the repository root). Execute it afterwards with
jupyter nbconvert --to html --execute project.ipynb  (inside submission/project)."""
import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
md("""# Adaptive Curriculum for Reinforcement Learning Agents: demo notebook
**Question.** Can an adaptive teacher, which picks maze difficulty from student feedback, train a PPO student that
beats uniform, fixed-schedule and replay curricula on new mazes, under the same PPO step budget?

This notebook loads trained students and held-out mazes from the project and shows what they do. It does not train
anything (each training run took 13 to 40 minutes). It runs in well under a minute on a CPU.

- **Experiment 1:** 9 difficulty bins (sizes 7, 9, 11 x wall probability 0.1, 0.2, 0.3), a fresh maze every episode,
  shaped reward. Models: uniform (A), bandit teacher (D) and the tuned teacher (D3), seed 0.
- **Experiment 2:** 15 bins (sizes 5 to 21), 600 fixed training mazes, sparse reward. Models: uniform (A) and
  bandit teacher (D), seed 0.

Primary metric: success rate with sampled actions, averaged over 5 sampled episodes per maze (the same random seeds
for every model). Deterministic (argmax) success is shown as a secondary metric."""),
code("""import sys, json, time
import numpy as np, pandas as pd, matplotlib.pyplot as plt
sys.path.insert(0, "src")
from maze_demo import load_mazes, load_policy, evaluate, sampled_success, draw_rollout, path_of
t0 = time.time()
pd.set_option("display.precision", 3)

E1, E2 = load_mazes("data/exp1_mazes.json"), load_mazes("data/exp2_mazes.json")
MODELS = {name: load_policy(f"models/{name}.zip") for name in
          ["exp1_uniform_s0", "exp1_teacher_s0", "exp1_teacherD3_s0", "exp2_uniform_s0", "exp2_teacher_s0"]}
REF = json.load(open("data/reference_results.json"))
print(f"exp1: {len(E1['test'])} test mazes, {len(E1['gen'])} unseen-size mazes (grid {E1['grid']})")
print(f"exp2: {len(E2['test'])} test mazes, {len(E2['gen'])} unseen-size mazes (grid {E2['grid']})")
print("models:", list(MODELS))
print(MODELS["exp1_uniform_s0"])"""),
md("""## 1. Sample data: what the mazes look like
Each maze is a square grid. Every cell is a wall with probability p. Start (green) and goal (red star) are kept only
if the shortest path is at least n - 1 moves. The student sees 4 planes (walls, agent, goal, visit counts) padded
to the largest grid size."""),
code("""fig, axs = plt.subplots(2, 5, figsize=(13, 5.4))
picks = [E1["test"][i] for i in (0, 70, 140, 199)] + [E1["gen"][110]]
picks += [E2["test"][i] for i in (0, 120, 200, 330, 449)]
for ax, m in zip(axs.flat, picks):
    draw_rollout(ax, m, [m["start"]], f"{m['n']}x{m['n']}, p={m['p']:.1f}, shortest path {m['bfs']}")
axs[0, 0].set_ylabel("experiment 1"); axs[1, 0].set_ylabel("experiment 2")
plt.tight_layout(); plt.show()"""),
md("""## 2. Experiment 1: evaluate the trained students on held-out mazes
Test = 200 new layouts from the training bins. Gen = 120 mazes of sizes 8 and 10, never used in training.
These are single-seed models (seed 0); the report gives the mean over 3 seeds."""),
code("""rows, SAMP1 = [], {}
for name in ["exp1_uniform_s0", "exp1_teacher_s0", "exp1_teacherD3_s0"]:
    row = dict(model=name)
    for split in ("test", "gen"):
        s = sampled_success(MODELS[name], E1[split], E1["grid"]); SAMP1[name, split] = s
        d = evaluate(MODELS[name], E1[split], E1["grid"], deterministic=True)["success"]
        row[f"{split} sampled"], row[f"{split} argmax"] = s.mean(), d.mean()
        row[f"{split} matches saved run"] = bool(np.allclose(s.round(3), REF[name][split]["samp"]) and (d == REF[name][split]["det"]).all())
    rows.append(row)
pd.DataFrame(rows).set_index("model")"""),
md("""The last two columns confirm that this standalone evaluator reproduces, maze by maze, the final evaluation
saved during training. Argmax success is low for every model: the memoryless policy repeats the same action when a
move is blocked (section 5). Sampled actions escape these loops, so sampled success is the primary metric.

**Success by maze size** (8 and 10 were never seen in training):"""),
code("""size_rows = []
for name in ["exp1_uniform_s0", "exp1_teacher_s0", "exp1_teacherD3_s0"]:
    for split in ("test", "gen"):
        n = np.array([m["n"] for m in E1[split]])
        for size in np.unique(n): size_rows.append(dict(model=name, size=size, success=SAMP1[name, split][n == size].mean()))
pd.DataFrame(size_rows).pivot(index="size", columns="model", values="success")"""),
md("""## 3. Learning curves over all runs (from the saved logs)
Mean sampled validation success over 3 seeds, with min-max bands."""),
code("""NAMES = dict(A="Uniform", B="Fixed", C="Replay", D="Teacher", E="TSCL", D3="Teacher D3")
COLORS = dict(A="tab:gray", B="tab:orange", C="tab:green", D="tab:blue", E="tab:purple", D3="tab:olive")
fig, axs = plt.subplots(1, 2, figsize=(13, 4))
for ax, f, title in zip(axs, ["data/exp1_val_curves.csv", "data/exp2_val_curves.csv"], ["Experiment 1", "Experiment 2"]):
    v = pd.read_csv(f)
    for arm in NAMES:
        g = v[v.arm == arm].groupby("ppo_steps").val_success
        if g.ngroups == 0 or v[v.arm == arm].seed.nunique() < 3: continue
        m = g.mean(); ax.plot(m.index / 1e6, m, color=COLORS[arm], label=NAMES[arm])
        ax.fill_between(m.index / 1e6, g.min(), g.max(), color=COLORS[arm], alpha=0.15)
    ax.set(title=title, xlabel="PPO steps (millions)", ylabel="validation success (sampled)"); ax.legend(fontsize=8)
plt.tight_layout(); plt.show()"""),
md("""Experiment 1: uniform finishes at or near the top. Experiment 2: the teachers (D, TSCL) are ahead at 1M steps,
and uniform passes them by about 2M steps and finishes ahead.

## 4. What the teacher chose (experiment 1, seed 0)
Bin probabilities per training block. The original bandit teacher (D) collapses onto one or two hard bins. The tuned
teacher (D3) keeps a 30% uniform floor, so every bin keeps at least 3.3% of practice."""),
code("""P = pd.read_csv("data/exp1_teacher_probs.csv")
labels = [f"{n}x{n} p={p}" for n in (7, 9, 11) for p in (0.1, 0.2, 0.3)]
fig, axs = plt.subplots(1, 2, figsize=(13, 3.6), layout="constrained")
for ax, arm in zip(axs, ["D", "D3"]):
    M = P[P.arm == arm][[f"bin{i}" for i in range(9)]].to_numpy().T
    im = ax.imshow(M, aspect="auto", cmap="viridis", vmin=0, vmax=0.8, interpolation="nearest")
    ax.set(yticks=range(9), yticklabels=labels if arm == "D" else [], xlabel="training block", title=f"Teacher {arm}: bin probability")
fig.colorbar(im, ax=axs, fraction=0.02); plt.show()"""),
md("""## 5. Where the model works well and where it fails
Rollouts of the uniform student (experiment 1) on test mazes, with sampled actions (first evaluation seed).
Top: solved mazes. Bottom: failures that ran to the 128-step limit."""),
code("""name = "exp1_uniform_s0"; test = E1["test"]
res = evaluate(MODELS[name], test, E1["grid"], deterministic=False, record=True)
eff = np.where(res["success"], res["bfs"] / np.maximum(res["steps"], 1), 0)
good = [i for i in np.argsort(-eff) if res["n"][i] == 11][:2] + [i for i in np.argsort(-eff) if res["n"][i] == 9][:1]
good += [int(np.flatnonzero(res["success"] & (res["n"] == 11) & (eff < 0.5))[0])]
bad = list(np.flatnonzero(~res["success"])[[0, 5, 10, 15]])
fig, axs = plt.subplots(2, 4, figsize=(13, 6.6))
for ax, i in zip(axs[0], good):
    m = test[i]; draw_rollout(ax, m, path_of(res, i), f"solved in {res['steps'][i]} moves (shortest {m['bfs']})")
for ax, i in zip(axs[1], bad):
    m = test[i]; p = path_of(res, i)
    stuck = len({tuple(x) for x in p[-40:]})
    draw_rollout(ax, m, p, f"failed {m['n']}x{m['n']} p={m['p']}: last 40 steps on {stuck} cells")
plt.tight_layout(); plt.show()
print(f"sampled success on this pass: {res['success'].mean():.3f}; failures: {(~res['success']).sum()}")"""),
md("""The well-behaved runs walk close to the shortest path. The failures wander in dense regions or oscillate
between a few cells: the policy has no memory beyond the visit-count plane, so it can revisit the same dead end.

**Why argmax fails.** With deterministic actions the same student gets stuck almost immediately: a blocked move
leaves the observation nearly unchanged, so the top action repeats."""),
code("""det = evaluate(MODELS[name], test, E1["grid"], deterministic=True, record=True)
fails = np.flatnonzero(~det["success"])
stuck = np.mean([len({tuple(x) for x in path_of(det, i)[-20:]}) <= 2 for i in fails])
print(f"argmax success {det['success'].mean():.3f}; {stuck:.0%} of argmax failures spend their last 20 steps on 1 or 2 cells")
fig, axs = plt.subplots(1, 3, figsize=(10, 3.4))
for ax, i in zip(axs, fails[:3]):
    m = test[i]; draw_rollout(ax, m, path_of(det, i), f"argmax: {len({tuple(x) for x in path_of(det, i)})} distinct cells in 128 steps")
plt.tight_layout(); plt.show()"""),
md("""## 6. Same maze, different curricula
Uniform (A), bandit teacher (D) and tuned teacher (D3) on the same unseen 10x10 maze, sampled actions."""),
code("""gen = E1["gen"]
i = int(np.flatnonzero((np.array([m["n"] for m in gen]) == 10) & (np.array([m["p"] for m in gen]) == 0.2))[3])
fig, axs = plt.subplots(1, 3, figsize=(10, 3.6))
for ax, name in zip(axs, ["exp1_uniform_s0", "exp1_teacher_s0", "exp1_teacherD3_s0"]):
    r = evaluate(MODELS[name], [gen[i]], E1["grid"], deterministic=False, record=True)
    draw_rollout(ax, gen[i], path_of(r, 0), f"{name.split('_')[1]}: {'solved' if r['success'][0] else 'failed'} in {r['steps'][0]} moves")
plt.tight_layout(); plt.show()"""),
md("""## 7. Experiment 2: sparse reward, wider sizes, fixed training set
Uniform vs the bandit teacher on 450 test mazes and 180 unseen-size mazes (9, 13, 17)."""),
code("""size_rows = []
for name in ["exp2_uniform_s0", "exp2_teacher_s0"]:
    for split in ("test", "gen"):
        s = sampled_success(MODELS[name], E2[split], E2["grid"])
        assert np.allclose(s.round(3), REF[name][split]["samp"])
        n = np.array([m["n"] for m in E2[split]])
        for size in np.unique(n): size_rows.append(dict(model=name, size=size, success=s[n == size].mean()))
t = pd.DataFrame(size_rows).pivot(index="size", columns="model", values="success")
t["uniform - teacher"] = t["exp2_uniform_s0"] - t["exp2_teacher_s0"]; t"""),
code("""test2 = E2["test"]; res2 = evaluate(MODELS["exp2_uniform_s0"], test2, E2["grid"], record=True)
n2 = np.array([m["n"] for m in test2])
pick = [int(np.flatnonzero(res2["success"] & (n2 == 15))[0]), int(np.flatnonzero(res2["success"] & (n2 == 21))[0]),
        int(np.flatnonzero(~res2["success"] & (n2 == 21))[0])]
fig, axs = plt.subplots(1, 3, figsize=(11, 3.8))
for ax, i in zip(axs, pick):
    m = test2[i]; draw_rollout(ax, m, path_of(res2, i), f"{m['n']}x{m['n']} p={m['p']}: {'solved' if res2['success'][i] else 'failed'} in {res2['steps'][i]} moves")
plt.tight_layout(); plt.show()"""),
md("""## 8. Summary over 3 seeds (from the saved analysis)
Sampled success, mean over 3 seeds (`*_std` is the SD across seeds)."""),
code("""s1 = pd.read_csv("data/exp1_summary.csv")[["arm", "test_samp_mean", "test_samp_std", "gen_samp_mean", "gen_samp_std", "val_auc_mean"]]
s1["arm"] = s1.arm.map(NAMES); print("Experiment 1"); display(s1.set_index("arm"))
d3 = pd.read_csv("data/exp1_teacher_improvement_summary.csv")[["arm", "test_samp", "gen_samp", "val_auc"]]
print("Experiment 1, tuned teacher"); display(d3.set_index("arm"))
s2 = pd.read_csv("data/exp2_summary.csv")[["arm", "test_samp", "gen_samp", "train_samp", "gap", "val_auc"]]
s2["arm"] = s2.arm.map(NAMES); print("Experiment 2"); display(s2.set_index("arm"))
print(f"notebook run time: {time.time() - t0:.1f} s")"""),
md("""**Takeaway.** Uniform sampling matched or beat every adaptive teacher on final held-out success in both
settings. The teachers' one clear benefit was faster early learning in experiment 2."""),
]
nb = nbf.v4.new_notebook(cells=cells)
nb.metadata["kernelspec"] = dict(name="python3", display_name="Python 3", language="python")
nb.metadata["language_info"] = dict(name="python")
nbf.write(nb, "submission/project/project.ipynb")
print("wrote submission/project/project.ipynb")
