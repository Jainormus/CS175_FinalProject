"""Shared context, the training environment and the batched evaluator."""
import numpy as np, torch
import gymnasium as gym
from gymnasium import spaces
from stable_baselines3 import PPO

from .mazes import Bins, build_banks, encode_batch, padded_walls, MOVES, MOVES_ARR, NPLANES


class Context:
    """Everything derived from a config: bins and banks."""
    def __init__(self, cfg):
        self.cfg, self.bins = cfg, Bins(cfg)
        self.NB, self.G = self.bins.NB, cfg.grid
        self.banks = build_banks(cfg, self.bins)


class MazeEnv(gym.Env):
    """One maze per episode, always taken from the fixed training set.
    set_bin(b): the next episode uses a random training level of bin b. set_maze(m): force the next level.
    on_reset(env), if set, is called at the start of every reset so a curriculum can decide per episode."""
    def __init__(self, ctx, seed, idx=0):
        self.ctx, self.cfg, self.idx, self.G = ctx, ctx.cfg, idx, ctx.G
        self.observation_space = spaces.Box(0, 1, (NPLANES * self.G * self.G,), np.float32)
        self.action_space = spaces.Discrete(4)
        self.rng = np.random.default_rng(seed)
        self.bin, self._next, self.on_reset, self.tag, self.n_eps = 0, None, None, {}, 0

    def set_bin(self, b): self.bin = int(b)
    def set_maze(self, m): self._next = m

    def level_of_bin(self, b):
        lv = self.ctx.banks["train_by_bin"][b]
        return lv[int(self.rng.integers(len(lv)))]

    def _obs(self):
        return encode_batch(self.W[None], np.array([self.pos]), np.array([self.goal]), self.visits[None], self.cfg.visit_scale)[0]

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.tag = {}
        if self.on_reset: self.on_reset(self)
        if self._next is not None: self.maze, self._next = self._next, None
        else: self.maze = self.level_of_bin(self.bin)
        self.W, self.pos, self.goal, self.t = padded_walls(self.maze, self.G), self.maze["start"], self.maze["goal"], 0
        self.visits = np.zeros((self.G, self.G), int); self.visits[self.pos] = 1
        self.n_eps += 1
        self.ep = dict(uid=(self.idx, self.n_eps), maze=self.maze, **self.tag)
        return self._obs(), {}

    def step(self, a):
        r, c = self.pos[0] + MOVES[a][0], self.pos[1] + MOVES[a][1]
        moved = 0 <= r < self.G and 0 <= c < self.G and not self.W[r, c]
        if moved: self.pos = (r, c)
        self.t += 1; self.visits[self.pos] += 1
        term = self.pos == self.goal
        trunc = (not term) and self.t >= self.maze["horizon"]
        rew = self.cfg.goal_reward if term else (self.cfg.step_penalty if moved else self.cfg.bump_penalty)
        return self._obs(), rew, term, trunc, dict(ep=self.ep, success=term, steps=self.t)


@torch.no_grad()
def policy_logits(policy, obs):
    """policy is an SB3 model or any function obs -> logits."""
    if not isinstance(policy, PPO): return policy(obs)
    t = torch.as_tensor(obs, device=policy.policy.device)
    return policy.policy.get_distribution(t).distribution.logits.cpu().numpy()


def evaluate(ctx, policy, mazes, deterministic=True, seed=0, record=False, crn=False):
    """All mazes in parallel, one batched forward pass per step; each maze stops at its own horizon.
    crn=True pre-draws the sampling noise per (step, maze) so two probes with the same seed are paired."""
    cfg, G = ctx.cfg, ctx.G
    N = len(mazes); rng = np.random.default_rng(seed)
    H = np.array([m["horizon"] for m in mazes]); T = int(H.max())
    noise = rng.gumbel(size=(T, N, 4)) if crn and not deterministic else None
    W = np.stack([padded_walls(m, G) for m in mazes])
    pos = np.array([m["start"] for m in mazes]); goal = np.array([m["goal"] for m in mazes])
    success, done, steps = np.zeros(N, bool), np.zeros(N, bool), np.zeros(N, int)
    visits = np.zeros((N, G, G), int); visits[np.arange(N), pos[:, 0], pos[:, 1]] = 1
    traj = [pos.copy()] if record else None
    for t in range(T):
        done |= steps >= H
        act = np.flatnonzero(~done)
        if len(act) == 0: break
        logits = policy_logits(policy, encode_batch(W[act], pos[act], goal[act], visits[act], cfg.visit_scale))
        if deterministic: a = logits.argmax(1)
        else: a = (logits + (noise[t, act] if noise is not None else rng.gumbel(size=logits.shape))).argmax(1)
        new = pos[act] + MOVES_ARR[a]
        ok = (new >= 0).all(1) & (new < G).all(1)
        ok[ok] = ~W[act[ok], new[ok, 0], new[ok, 1]]
        new[~ok] = pos[act][~ok]
        pos[act] = new; steps[act] += 1; visits[act, new[:, 0], new[:, 1]] += 1
        hit = (new == goal[act]).all(1)
        success[act[hit]] = done[act[hit]] = True
        if record: traj.append(pos.copy())
    out = dict(success=success, steps=steps, bin=np.array([m["bin"] for m in mazes]), bfs=np.array([m["bfs"] for m in mazes]))
    if record: out["traj"] = np.stack(traj)
    return out


def per_bin(res, bins):
    return np.array([res["success"][res["bin"] == b].mean() if (res["bin"] == b).any() else np.nan for b in bins])
