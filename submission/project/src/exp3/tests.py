"""Correctness checks (no training)."""
import glob, pickle
import numpy as np

from exp2.env import MazeEnv
from .students import make_model, evaluate, is_recurrent
from .curricula import Frontier


def env_rollout(ctx, model, m):
    """Reference: step the real env with the model's own predict (deterministic), carrying the LSTM state."""
    env = MazeEnv(ctx, seed=0); env.set_maze(m); obs, _ = env.reset()
    state, start, traj = None, np.ones(1, bool), [env.pos]
    for t in range(m["horizon"]):
        if is_recurrent(model): a, state = model.predict(obs[None], state=state, episode_start=start, deterministic=True); start = np.zeros(1, bool)
        else: a, _ = model.predict(obs[None], deterministic=True)
        obs, _, term, trunc, _ = env.step(int(a[0])); traj.append(env.pos)
        if term or trunc: break
    return traj, term, t + 1


def run_tests(ctx):
    cfg, B, NB = ctx.cfg, ctx.banks, ctx.NB
    # (1) the train/val/test/gen banks are the experiment 2 mazes (if experiment 2 banks are on disk)
    for p in glob.glob("exp2/results/banks_*.pkl"):
        with open(p, "rb") as f: b2 = pickle.load(f)
        if all(len(b2[k]) == len(B[k]) for k in ("train", "val", "test", "gen")):
            for k in ("train", "val", "test", "gen"):
                assert [m["hash"] for m in b2[k]] == [m["hash"] for m in B[k]], k
            print("banks identical to experiment 2:", p)
    # (2) the teacher probe bank is held out: disjoint from every other bank, n per training bin
    tp = B["tprobe"]; others = {m["hash"] for k in ("train", "val", "test", "gen") for m in B[k]}
    assert len({m["hash"] for m in tp}) == len(tp) and not ({m["hash"] for m in tp} & others)
    assert np.bincount([m["bin"] for m in tp], minlength=NB).tolist() == [cfg.n_tprobe_per_bin] * NB
    # (3) batched evaluator == env stepping with model.predict, for every student (untrained networks)
    envs = [MazeEnv(ctx, seed=i, idx=i) for i in range(cfg.n_envs)]
    sample = B["test"][::45] + B["gen"][::30]
    for st in cfg.students:
        model = make_model(st, cfg, envs, seed=0)
        ev = evaluate(ctx, model, sample, deterministic=True, record=True)
        for k, m in enumerate(sample):
            traj, term, n = env_rollout(ctx, model, m)
            assert term == ev["success"][k] and n == ev["steps"][k], (st, k)
            assert all(tuple(ev["traj"][t, k]) == traj[t] for t in range(n + 1)), (st, k)
        e1 = evaluate(ctx, model, sample, deterministic=False, seed=3, crn=True)
        e2 = evaluate(ctx, model, sample, deterministic=False, seed=3, crn=True)
        assert (e1["steps"] == e2["steps"]).all()                               # CRN probes are reproducible
        print(f"  {st}: evaluator == env on {len(sample)} mazes | params {sum(p.numel() for p in model.policy.parameters()):,}")
    # (4) frontier rule
    f =Frontier.__new__(Frontier); f.cfg = cfg; f.NB = 3
    p, inside = f.frontier(np.array([0.1, 0.5, 0.9])); assert inside and p.tolist() == [0, 1, 0]
    p, inside = f.frontier(np.array([0.0, 0.1, 0.95])); assert not inside and p.tolist() == [0, 1, 0]
    print("all tests passed | tprobe", len(tp), "held-out mazes")
