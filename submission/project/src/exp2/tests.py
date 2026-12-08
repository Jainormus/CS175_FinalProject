"""Correctness checks (no training)."""
import numpy as np

from .env import MazeEnv, evaluate, per_bin
from .mazes import bfs_actions, NPLANES


def run_tests(ctx):
    cfg, B, G, NB = ctx.cfg, ctx.banks, ctx.G, ctx.NB
    env = MazeEnv(ctx, seed=0)
    # (1) BFS agrees with env dynamics, sparse reward only at the goal, horizon per size
    for m in B["train"][::13] + B["gen"][::17]:
        env.set_maze(m); env.reset(); acts = bfs_actions(m)
        assert len(acts) == m["bfs"] and m["horizon"] == cfg.horizon(m["n"])
        for i, a in enumerate(acts):
            _, rew, term, trunc, _ = env.step(a)
            assert term == (i == len(acts) - 1) and not trunc
            assert rew == (cfg.goal_reward if term else 0.0)
    env.set_maze(B["train"][0]); env.reset()
    for t in range(B["train"][0]["horizon"]):
        _, rew, term, trunc, _ = env.step(0 if t % 2 else 1)
        if term: break
    assert term or (trunc and t + 1 == B["train"][0]["horizon"])
    # (2) banks are disjoint; the probe set is a subset of the training set; training only uses training levels
    held = [m for k in ("val", "test", "gen") for m in B[k]]
    train_h = {m["hash"] for m in B["train"]}
    assert len(train_h) == len(B["train"]) and not train_h & {m["hash"] for m in held}
    assert len({m["hash"] for m in held}) == len(held)
    assert {m["hash"] for m in B["probe"]} <= train_h and len(B["probe"]) == NB * cfg.n_probe_per_bin
    seen = set()
    for i in range(2000):
        env.set_bin(i % NB); env.reset(); seen.add(env.maze["hash"]); assert env.maze["bin"] == i % NB
    assert seen <= train_h
    assert all(m["bfs"] >= m["n"] - 1 for m in B["train"] + held)
    # (3) batched evaluator matches the env step by step
    R = np.random.default_rng(1).normal(size=(NPLANES * G * G, 4)).astype(np.float32)
    pol = lambda obs: obs @ R
    sample = B["train"][::20] + B["test"][::25] + B["gen"][::15]
    ev = evaluate(ctx, pol, sample, deterministic=True, record=True)
    for k, m in enumerate(sample):
        env.set_maze(m); obs, _ = env.reset()
        for t in range(m["horizon"]):
            assert tuple(ev["traj"][t, k]) == env.pos
            obs, _, term, trunc, _ = env.step(int(pol(obs[None]).argmax()))
            if term or trunc: break
        assert term == ev["success"][k] and t + 1 == ev["steps"][k], k
    # (4) random policy: per-bin success shows the intended spread (trivial bins high, largest near zero)
    rand = evaluate(ctx, lambda o: np.zeros((len(o), 4), np.float32), B["val"], deterministic=False, seed=0)
    rb = per_bin(rand, range(NB))
    print(f"all tests passed | evaluator==env on {len(sample)} mazes | random policy val success {rand['success'].mean():.3f}")
    for name, s, n in zip(ctx.bins.names, rb, [np.mean([m['bfs'] for m in B['train_by_bin'][b]]) for b in range(NB)]):
        print(f"  {name:12s} random success {s:.2f} | mean BFS length {n:.1f}")
