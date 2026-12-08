"""Draws the report figures that do not already exist in results/ (run from the repository root):
the system block diagram, sample mazes per bin, the teacher bin-probability heatmap and example rollouts.
Output: submission/report/figs/*.png"""
import os, sys
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

sys.path.insert(0, "submission/project/src")
from maze_demo import load_mazes, load_policy, evaluate, draw_rollout, path_of

OUT = "submission/report/figs"; os.makedirs(OUT, exist_ok=True)
DATA = "submission/project/data"


def box(ax, x, y, w, h, text, fc):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=fc, ec="#333", lw=1.2))
    ax.text(x, y, text, ha="center", va="center", fontsize=9.5, wrap=True)


def arrow(ax, a, b, text="", rad=0.0, off=(0, 0.13)):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=14, lw=1.3, color="#333",
                                 connectionstyle=f"arc3,rad={rad}"))
    if text:
        ax.text((a[0] + b[0]) / 2 + off[0], (a[1] + b[1]) / 2 + off[1], text, ha="center", va="center", fontsize=8.5,
                color="#333", style="italic")


def diagram():
    fig, ax = plt.subplots(figsize=(10.5, 3.9)); ax.set_xlim(0, 10.5); ax.set_ylim(0, 3.9); ax.axis("off")
    X, W = (1.35, 5.25, 9.15), 2.6
    box(ax, X[0], 2.9, W, 0.95, "Curriculum\nUniform / Fixed / Replay /\nBandit teacher / TSCL", "#fde9c9")
    box(ax, X[1], 2.9, W, 0.95, "16 maze environments\none maze per episode\n(bin or specific layout)", "#dbe9f6")
    box(ax, X[2], 2.9, W, 0.95, "PPO student (MLP 256x256)\none block = 16 x 512\n= 8,192 steps", "#d9f0d3")
    box(ax, X[2], 0.95, W, 0.95, "Probe (teachers only)\nrun set-aside probe mazes,\nsampled actions, no learning", "#ece0f3")
    box(ax, X[1], 0.95, W, 0.95, "Score per bin\nsuccess s, progress\nr = progress + 0.1c - 0.1z", "#ece0f3")
    box(ax, X[0], 0.95, W, 0.95, "Teacher update\nbandit: REINFORCE step\nTSCL: running average", "#ece0f3")
    e = W / 2 + 0.08
    arrow(ax, (X[0] + e, 2.9), (X[1] - e, 2.9), "bins")
    arrow(ax, (X[1] + e, 2.9), (X[2] - e, 2.9), "rollouts")
    arrow(ax, (X[2], 2.4), (X[2], 1.45), "pause learning", off=(0.75, 0))
    arrow(ax, (X[2] - e, 0.95), (X[1] + e, 0.95), "success")
    arrow(ax, (X[1] - e, 0.95), (X[0] + e, 0.95), "rewards")
    arrow(ax, (X[0], 1.45), (X[0], 2.4), "new bin\nprobabilities", off=(-0.75, 0))
    ax.text(5.25, 3.72, "Repeated for 980 blocks (8.03M PPO steps). Validation every 10 blocks; final test on held-out mazes.",
            ha="center", fontsize=9)
    fig.savefig(f"{OUT}/diagram.png", dpi=200, bbox_inches="tight"); plt.close(fig)


def mazes():
    E1, E2 = load_mazes(f"{DATA}/exp1_mazes.json"), load_mazes(f"{DATA}/exp2_mazes.json")
    fig, axs = plt.subplots(2, 6, figsize=(12, 4.6))
    row1 = [next(m for m in E1["test"] if m["n"] == n and m["p"] == p) for n, p in ((7, .1), (7, .3), (9, .2), (11, .1), (11, .3))]
    row1 += [next(m for m in E1["gen"] if m["n"] == 10 and m["p"] == .2)]
    row2 = [next(m for m in E2["test"] if m["n"] == n and m["p"] == p) for n, p in ((5, .1), (7, .2), (11, .3), (15, .1), (21, .3))]
    row2 += [next(m for m in E2["gen"] if m["n"] == 17 and m["p"] == .2)]
    for ax, m in zip(axs.flat, row1 + row2):
        tag = " (unseen)" if m["n"] in (8, 10, 9, 13, 17) else ""
        draw_rollout(ax, m, [m["start"]], f"{m['n']}x{m['n']} p={m['p']:.1f}{tag}\nshortest path {m['bfs']}")
    axs[0, 0].set_ylabel("Experiment 1", fontsize=10); axs[1, 0].set_ylabel("Experiment 2", fontsize=10)
    plt.tight_layout(); fig.savefig(f"{OUT}/mazes.png", dpi=170, bbox_inches="tight"); plt.close(fig)


def teacher_probs():
    P = pd.read_csv(f"{DATA}/exp1_teacher_probs.csv")
    labels = [f"{n}x{n} p={p}" for n in (7, 9, 11) for p in (0.1, 0.2, 0.3)]
    fig, axs = plt.subplots(1, 2, figsize=(11, 2.9), layout="constrained")
    for ax, arm, t in zip(axs, ["D", "D3"], ["Bandit teacher D (as specified)", "Tuned teacher D3 (30% uniform floor)"]):
        M = P[P.arm == arm][[f"bin{i}" for i in range(9)]].to_numpy().T
        im = ax.imshow(M, aspect="auto", cmap="viridis", vmin=0, vmax=0.8, interpolation="nearest")
        ax.set(yticks=range(9), yticklabels=labels if arm == "D" else [], xlabel="training block", title=t)
    fig.colorbar(im, ax=axs, fraction=0.025, label="bin probability")
    fig.savefig(f"{OUT}/teacher_probs.png", dpi=170); plt.close(fig)


def rollouts():
    E1 = load_mazes(f"{DATA}/exp1_mazes.json"); test = E1["test"]
    pol = load_policy("submission/project/models/exp1_uniform_s0.zip")
    samp = evaluate(pol, test, 11, deterministic=False, record=True)
    det = evaluate(pol, test, 11, deterministic=True, record=True)
    eff = np.where(samp["success"], samp["bfs"] / np.maximum(samp["steps"], 1), 0)
    good = [i for i in np.argsort(-eff) if samp["n"][i] == 11][0]
    bad = int(np.flatnonzero(~samp["success"])[15])
    stuck = int(np.flatnonzero(~det["success"])[1])
    fig, axs = plt.subplots(1, 3, figsize=(9.5, 3.4))
    draw_rollout(axs[0], test[good], path_of(samp, good), f"sampled: solved in {samp['steps'][good]} moves\n(shortest {test[good]['bfs']})")
    draw_rollout(axs[1], test[bad], path_of(samp, bad), "sampled: failed, circles among\na few cells until step 128")
    cells = len({tuple(x) for x in path_of(det, stuck)})
    draw_rollout(axs[2], test[stuck], path_of(det, stuck), f"argmax: stuck against a wall,\n{cells} cells visited in 128 steps")
    plt.tight_layout(); fig.savefig(f"{OUT}/rollouts.png", dpi=170, bbox_inches="tight"); plt.close(fig)


if __name__ == "__main__":
    diagram(); mazes(); teacher_probs(); rollouts()
    print(sorted(os.listdir(OUT)))
