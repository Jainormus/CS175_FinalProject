"""Small, self-contained helpers for project.ipynb: load the exported mazes and models, run the batched evaluator,
and draw rollouts. The environment rules and the evaluator are the same as in curriculum_mazes.py (experiment 1)
and exp2/env.py (experiment 2): 4 observation planes (walls, agent, goal, visit counts), 4 moves, a blocked move
leaves the agent in place, and each maze ends at the goal or at its step limit."""
import json
import numpy as np, torch
from stable_baselines3.common.policies import ActorCriticPolicy

MOVES = np.array([(-1, 0), (1, 0), (0, -1), (0, 1)])       # up, down, left, right
EVAL_SEED = 12345                                          # seed of the first sampled episode in the final evaluation


def load_mazes(path):
    """Returns the bank dict with walls as boolean arrays and start/goal as tuples."""
    with open(path) as f: d = json.load(f)
    for split in ("test", "gen"):
        for m in d[split]:
            m["walls"] = np.array([[c == "1" for c in row] for row in m["walls"]])
            m["start"], m["goal"] = tuple(m["start"]), tuple(m["goal"])
    return d


def load_policy(path):
    """Loads a trained student (SB3 policy weights, no optimizer state) on the CPU."""
    return ActorCriticPolicy.load(path, device="cpu")


def padded_walls(m, G):
    w = np.ones((G, G), bool); w[:m["n"], :m["n"]] = m["walls"]; return w


def encode_batch(W, pos, goal, visits, visit_scale=16):
    N, G = W.shape[0], W.shape[1]
    o = np.zeros((N, 4, G, G), np.float32); a = np.arange(N)
    o[:, 0] = W; o[a, 1, pos[:, 0], pos[:, 1]] = 1; o[a, 2, goal[:, 0], goal[:, 1]] = 1
    o[:, 3] = np.minimum(visits, visit_scale) / visit_scale
    return o.reshape(N, -1)


@torch.no_grad()
def logits_of(policy, obs):
    return policy.get_distribution(torch.as_tensor(obs)).distribution.logits.numpy()


def evaluate(policy, mazes, G, deterministic=False, seed=EVAL_SEED, record=False):
    """Runs every maze in parallel with one batched forward pass per step.
    Sampled actions use the Gumbel-max trick with a NumPy generator seeded by `seed`, as in the original runs."""
    N = len(mazes); rng = np.random.default_rng(seed)
    H = np.array([m["horizon"] for m in mazes])
    W = np.stack([padded_walls(m, G) for m in mazes])
    pos = np.array([m["start"] for m in mazes]); goal = np.array([m["goal"] for m in mazes])
    success, done, steps = np.zeros(N, bool), np.zeros(N, bool), np.zeros(N, int)
    visits = np.zeros((N, G, G), int); visits[np.arange(N), pos[:, 0], pos[:, 1]] = 1
    traj = [pos.copy()]
    for t in range(int(H.max())):
        done |= steps >= H
        act = np.flatnonzero(~done)
        if len(act) == 0: break
        logits = logits_of(policy, encode_batch(W[act], pos[act], goal[act], visits[act]))
        a = logits.argmax(1) if deterministic else (logits + rng.gumbel(size=logits.shape)).argmax(1)
        new = pos[act] + MOVES[a]
        ok = (new >= 0).all(1) & (new < G).all(1)
        ok[ok] = ~W[act[ok], new[ok, 0], new[ok, 1]]
        new[~ok] = pos[act][~ok]
        pos[act] = new; steps[act] += 1; visits[act, new[:, 0], new[:, 1]] += 1
        hit = (new == goal[act]).all(1)
        success[act[hit]] = done[act[hit]] = True
        if record: traj.append(pos.copy())
    out = dict(success=success, steps=steps, bin=np.array([m["bin"] for m in mazes]),
               bfs=np.array([m["bfs"] for m in mazes]), n=np.array([m["n"] for m in mazes]))
    if record: out["traj"] = np.stack(traj)
    return out


def sampled_success(policy, mazes, G, n_eps=5):
    """Per-maze success rate over n_eps sampled episodes (seeds EVAL_SEED + j, the same for every model)."""
    return np.mean([evaluate(policy, mazes, G, False, EVAL_SEED + j)["success"] for j in range(n_eps)], 0)


def draw_rollout(ax, m, path, title=""):
    """Draws a maze (walls dark), start (green), goal (red) and the agent's path (blue, darker = later)."""
    n = m["n"]
    ax.imshow(m["walls"], cmap="Greys", vmin=0, vmax=1.4)
    path = np.asarray(path)
    if len(path) > 1:
        ax.plot(path[:, 1], path[:, 0], "-", color="tab:blue", lw=1.5, alpha=0.8)
    ax.scatter([m["start"][1]], [m["start"][0]], c="tab:green", s=60, zorder=3)
    ax.scatter([m["goal"][1]], [m["goal"][0]], c="tab:red", marker="*", s=120, zorder=3)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_xlim(-0.5, n - 0.5); ax.set_ylim(n - 0.5, -0.5)
    ax.set_title(title, fontsize=9)


def path_of(res, i):
    """Trajectory of maze i from a recorded evaluation, cut at the end of its episode."""
    return res["traj"][: res["steps"][i] + 1, i]
