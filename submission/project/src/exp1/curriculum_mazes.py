#!/usr/bin/env python
# coding: utf-8

# # Adaptive curricula for grid-maze PPO (CS 175 final project)
# 
# **Question.** Does an adaptive teacher that picks maze difficulty from student feedback improve
# success on unseen mazes, compared with uniform, fixed-schedule and replay curricula, under equal
# PPO step budgets?
# 
# **Observation.** 4 planes of 11x11 (walls, agent, goal, visit counts) = 484 values. The spec had 3 planes; the
# visit-count plane was added after the pilot (see Notes).
# 
# **Primary metric.** Sampled-action success (chosen after the pilot; deterministic success is secondary).
# 
# **Arms.** A Uniform, B Fixed schedule, C Replay (PLR-inspired), D Bandit teacher (proposed),
# E TSCL-average teacher. Every arm trains the same PPO student for 980 blocks of 8,192 steps (8,028,160 steps; 4x the spec budget, chosen after the pilot).
# 
# **How to run.** Run all cells top to bottom. Every run is saved to `results/runs/<config hash>/` as soon
# as it finishes and is skipped if its file already exists, so a kernel restart loses nothing.
# The environment variable `CL_STAGE` (tests, pilot, teacher, smoke, full) limits how far the
# training cells go; the default is `full`.
# 
# Notes on choices the spec left open are collected in the last markdown cell.

# In[ ]:


import os, time, json, pickle, hashlib, collections
from dataclasses import dataclass, field, asdict, replace
import numpy as np, pandas as pd, matplotlib.pyplot as plt, torch
import gymnasium as gym
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.callbacks import BaseCallback
from tqdm import tqdm
from IPython.display import display

@dataclass(frozen=True)
class Config:
    # run control (not part of the config hash)
    stage: str = os.environ.get("CL_STAGE", "tune")      # tests < pilot < teacher < smoke < full < tune
    root: str = "results"
    arms: tuple = ("A", "B", "C", "D", "E")
    seeds: tuple = (0, 1, 2)
    pilot_override: bool = False                         # set True to continue past a failed pilot gate
    primary: str = "sampled"                             # primary metric: "sampled" (chosen after the pilot) or "det"
    # environment
    sizes: tuple = (7, 9, 11)
    ps: tuple = (0.10, 0.20, 0.30)
    gen_sizes: tuple = (8, 10)
    grid: int = 11
    max_steps: int = 128
    goal_reward: float = 1.0
    step_penalty: float = -0.001
    bump_penalty: float = -0.01                          # step reward when the move hits a wall (added after pilot v2)
    visit_scale: int = 16                                # 4th obs plane: min(visits, scale) / scale for every cell
    # maze banks
    n_probe_per_bin: int = 100
    n_val_per_bin: int = 20
    n_test: int = 200
    n_gen_per_bin: int = 20
    bank_seeds: tuple = (("probe", 1_000_000), ("val", 2_000_000), ("test", 3_000_000), ("gen", 4_000_000))
    # PPO student
    n_envs: int = 16
    n_steps: int = 512
    batch_size: int = 1024
    n_epochs: int = 4
    lr: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    ent_coef: float = 0.01
    net_arch: tuple = (256, 256)
    device: str = "auto"                                 # resolved by the device benchmark in the pilot
    torch_threads: int = 4
    n_blocks: int = 980                                  # 4x the spec budget (245), chosen after the pilot
    bench_blocks: int = 8
    # evaluation
    val_every: int = 10
    n_sampled_eps: int = 5                               # sampled episodes per maze in the final evaluation
    eval_seed: int = 12345
    # arm B: fixed schedule
    fixed_blocks_per_stage: int = 108                    # 27 x 4, scaled with the budget
    # arm C: replay
    replay_prob: float = 0.5
    replay_temp: float = 0.1
    replay_staleness: float = 0.1
    replay_buffer_size: int = 1000
    # arms D and E: probe-based teachers
    teacher_eps: float = 0.1
    teacher_lr: float = 0.05
    baseline_decay: float = 0.9
    bonus_c: float = 0.1
    penalty_z: float = 0.1
    tscl_alpha: float = 0.3
    tscl_temp: float = 0.1
    tscl_update_all: bool = True                         # r is measured for every bin, so every bin average updates
    # teacher improvement (section 8). Hash-skipped: variant runs are keyed by their own params in the file name.
    # Every option absent = the frozen spec teacher D.
    teacher_variants: dict = field(default_factory=lambda: {
        "D1": dict(crn=True, progress_window=50),
        "D2": dict(crn=True, progress_window=50, adv_norm=True, ent_bonus=0.05, weight_decay=0.01),
        "D3": dict(crn=True, progress_window=50, adv_norm=True, ent_bonus=0.05, weight_decay=0.01, eps=0.3),
        "D4": dict(crn=True, progress_window=50, adv_norm=True, ent_bonus=0.05, weight_decay=0.01, per_episode=True),
    })
    tune_seed: int = 0                                   # variants are screened on this seed, by validation AUC only
    # pilot gate on final validation success
    gate_lo: float = 0.30
    gate_hi: float = 0.85

    @property
    def steps_per_block(self): return self.n_envs * self.n_steps

    def hash(self):
        skip = {"stage", "root", "arms", "seeds", "pilot_override", "primary", "n_sampled_eps", "teacher_variants", "tune_seed", "device", "torch_threads", "bench_blocks", "gate_lo", "gate_hi"}
        d = {k: v for k, v in asdict(self).items() if k not in skip}
        return hashlib.sha1(json.dumps(d, sort_keys=True, default=str).encode()).hexdigest()[:8]

cfg = Config()
STAGES = ["tests", "pilot", "teacher", "smoke", "full", "tune"]
reached = lambda s: STAGES.index(cfg.stage) >= STAGES.index(s)
os.makedirs(cfg.root, exist_ok=True)
G = cfg.grid
BINS = [(n, p) for n in cfg.sizes for p in cfg.ps]            # training bins 0..8, ordered by size then p
GEN_BINS = [(n, p) for n in cfg.gen_sizes for p in cfg.ps]    # generalization bins 9..14
ALL_BINS = BINS + GEN_BINS
NB = len(BINS)
BIN_NAMES = [f"{n}x{n} p={p:.1f}" for n, p in ALL_BINS]
print("stage:", cfg.stage, "| torch", torch.__version__, "| cuda:", torch.cuda.is_available())


# ## 1. Maze generator, environment, banks, batched evaluator

# In[ ]:


MOVES = ((-1, 0), (1, 0), (0, -1), (0, 1))          # up, down, left, right
MOVES_ARR = np.array(MOVES)

def bfs_dist(walls, start, goal):
    """Shortest path length from start to goal (-1 if unreachable). Only used to filter and score mazes."""
    n = len(walls); W = walls.tolist()
    dist = {start: 0}; q = collections.deque([start])
    while q:
        r, c = q.popleft()
        if (r, c) == goal: return dist[(r, c)]
        for dr, dc in MOVES:
            rr, cc = r + dr, c + dc
            if 0 <= rr < n and 0 <= cc < n and not W[rr][cc] and (rr, cc) not in dist:
                dist[(rr, cc)] = dist[(r, c)] + 1; q.append((rr, cc))
    return -1

def maze_hash(walls, start, goal):
    h = hashlib.sha1(bytes([walls.shape[0], *start, *goal])); h.update(np.packbits(walls).tobytes())
    return h.hexdigest()[:16]

def make_maze(n, p, seed, bin_id):
    """Deterministic in seed: resample walls/start/goal until BFS path length >= n-1."""
    rng = np.random.default_rng(seed)
    while True:
        walls = rng.random((n, n)) < p
        free = np.flatnonzero(~walls)
        if len(free) < 2: continue
        s, g = rng.choice(free, 2, replace=False)
        start, goal = divmod(int(s), n), divmod(int(g), n)
        L = bfs_dist(walls, start, goal)
        if L >= n - 1:
            return dict(n=n, p=p, bin=bin_id, walls=walls, start=start, goal=goal, bfs=L,
                        seed=int(seed), hash=maze_hash(walls, start, goal))

def padded_walls(m):
    w = np.ones((G, G), bool); w[:m["n"], :m["n"]] = m["walls"]; return w

NPLANES = 4

def encode_batch(W, pos, goal, visits):
    """W (N,G,G) bool, pos/goal (N,2), visits (N,G,G) int -> (N, 4*G*G) float32 with planes
    [walls, agent, goal, visit counts]. The visit plane changes every step, so a stuck agent sees a new obs."""
    N = len(W); o = np.zeros((N, NPLANES, G, G), np.float32); a = np.arange(N)
    o[:, 0] = W; o[a, 1, pos[:, 0], pos[:, 1]] = 1; o[a, 2, goal[:, 0], goal[:, 1]] = 1
    o[:, 3] = np.minimum(visits, cfg.visit_scale) / cfg.visit_scale
    return o.reshape(N, -1)

class MazeEnv(gym.Env):
    """One maze per episode. set_bin(b) chooses the bin for fresh mazes, set_maze(m) forces the next maze.
    on_reset(env), if set, is called at the start of every reset so a curriculum can decide per episode."""
    def __init__(self, cfg, bank_hashes, seed, idx=0):
        self.cfg, self.bank_hashes, self.idx = cfg, bank_hashes, idx
        self.observation_space = spaces.Box(0, 1, (NPLANES * G * G,), np.float32)
        self.action_space = spaces.Discrete(4)
        self.rng = np.random.default_rng(seed)
        self.bin, self._next, self.on_reset, self.tag, self.n_eps = 0, None, None, {}, 0

    def set_bin(self, b): self.bin = int(b)
    def set_maze(self, m): self._next = m

    def fresh_maze(self, b):
        n, p = BINS[b]
        while True:
            m = make_maze(n, p, int(self.rng.integers(10**9, 2**62)), b)
            if m["hash"] not in self.bank_hashes: return m

    def _obs(self):
        return encode_batch(self.W[None], np.array([self.pos]), np.array([self.goal]), self.visits[None])[0]

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.tag = {}
        if self.on_reset: self.on_reset(self)
        if self._next is not None: self.maze, self._next = self._next, None
        else: self.maze = self.fresh_maze(self.bin)
        self.W, self.pos, self.goal, self.t = padded_walls(self.maze), self.maze["start"], self.maze["goal"], 0
        self.visits = np.zeros((G, G), int); self.visits[self.pos] = 1
        self.n_eps += 1
        self.ep = dict(uid=(self.idx, self.n_eps), maze=self.maze, **self.tag)
        return self._obs(), {}

    def step(self, a):
        r, c = self.pos[0] + MOVES[a][0], self.pos[1] + MOVES[a][1]
        moved = 0 <= r < G and 0 <= c < G and not self.W[r, c]
        if moved: self.pos = (r, c)
        self.t += 1; self.visits[self.pos] += 1
        term = self.pos == self.goal
        trunc = (not term) and self.t >= self.cfg.max_steps
        rew = self.cfg.goal_reward if term else (self.cfg.step_penalty if moved else self.cfg.bump_penalty)
        return self._obs(), rew, term, trunc, dict(ep=self.ep, success=term, steps=self.t)


# In[ ]:


def build_banks(cfg):
    key = hashlib.sha1(json.dumps([cfg.sizes, cfg.ps, cfg.gen_sizes, cfg.n_probe_per_bin, cfg.n_val_per_bin,
                                   cfg.n_test, cfg.n_gen_per_bin, cfg.bank_seeds]).encode()).hexdigest()[:8]
    path = f"{cfg.root}/banks_{key}.pkl"
    if os.path.exists(path):
        with open(path, "rb") as f: return pickle.load(f)
    seeds, used, banks = dict(cfg.bank_seeds), set(), {}
    def gen(name, counts):                       # counts: list of (bin_id, count)
        out, seed = [], seeds[name]
        for b, k in counts:
            n, p = ALL_BINS[b]; got = 0
            while got < k:
                m = make_maze(n, p, seed, b); seed += 1
                if m["hash"] in used: continue
                used.add(m["hash"]); m["bank"] = name; out.append(m); got += 1
        return out
    per_test = [cfg.n_test // NB + (1 if b < cfg.n_test % NB else 0) for b in range(NB)]
    banks["probe"] = gen("probe", [(b, cfg.n_probe_per_bin) for b in range(NB)])
    banks["val"] = gen("val", [(b, cfg.n_val_per_bin) for b in range(NB)])
    banks["test"] = gen("test", list(zip(range(NB), per_test)))
    banks["gen"] = gen("gen", [(NB + b, cfg.n_gen_per_bin) for b in range(len(GEN_BINS))])
    with open(path, "wb") as f: pickle.dump(banks, f)
    return banks

BANKS = build_banks(cfg)
BANK_HASHES = frozenset(m["hash"] for bank in BANKS.values() for m in bank)
print({k: len(v) for k, v in BANKS.items()}, "| test per bin:",
      np.bincount([m["bin"] for m in BANKS["test"]]).tolist())


# In[ ]:


@torch.no_grad()
def policy_logits(policy, obs):
    """policy is an SB3 model or any function obs -> logits."""
    if not isinstance(policy, PPO): return policy(obs)
    t = torch.as_tensor(obs, device=policy.policy.device)
    return policy.policy.get_distribution(t).distribution.logits.cpu().numpy()

def evaluate(policy, mazes, deterministic=True, seed=0, record=False, crn=False):
    """Steps every maze in parallel with one batched forward pass per step.
    Returns per-maze success, steps (episode length), bins and BFS lengths.
    crn=True pre-draws the sampling noise per (step, maze), so a maze sees the same noise no matter when other
    mazes finish: two probes of similar policies with the same seed then differ only through the policy change."""
    N = len(mazes); rng = np.random.default_rng(seed)
    noise = rng.gumbel(size=(cfg.max_steps, N, 4)) if crn and not deterministic else None
    W = np.stack([padded_walls(m) for m in mazes])
    pos = np.array([m["start"] for m in mazes]); goal = np.array([m["goal"] for m in mazes])
    success, done, steps = np.zeros(N, bool), np.zeros(N, bool), np.zeros(N, int)
    visits = np.zeros((N, G, G), int); visits[np.arange(N), pos[:, 0], pos[:, 1]] = 1
    traj = [pos.copy()] if record else None
    for t in range(cfg.max_steps):
        act = np.flatnonzero(~done)
        if len(act) == 0: break
        logits = policy_logits(policy, encode_batch(W[act], pos[act], goal[act], visits[act]))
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
    out = dict(success=success, steps=steps, bin=np.array([m["bin"] for m in mazes]),
               bfs=np.array([m["bfs"] for m in mazes]))
    if record: out["traj"] = np.stack(traj)
    return out

def per_bin(res, bins):
    return np.array([res["success"][res["bin"] == b].mean() for b in bins])


# ### Tests: BFS agrees with env dynamics, banks are disjoint, evaluator matches env, random policy runs

# In[ ]:


def bfs_actions(m):
    """Test helper only: reconstruct one shortest action sequence."""
    n, W, prev = m["n"], m["walls"], {m["start"]: None}
    q = collections.deque([m["start"]])
    while q:
        cur = q.popleft()
        for a, (dr, dc) in enumerate(MOVES):
            nxt = (cur[0] + dr, cur[1] + dc)
            if 0 <= nxt[0] < n and 0 <= nxt[1] < n and not W[nxt] and nxt not in prev:
                prev[nxt] = (cur, a); q.append(nxt)
    acts, cur = [], m["goal"]
    while prev[cur] is not None: cur, a = prev[cur]; acts.append(a)
    return acts[::-1]

test_env = MazeEnv(cfg, BANK_HASHES, seed=0)
# (1) BFS agrees with env dynamics
for m in BANKS["val"][::9] + BANKS["gen"][::12]:
    test_env.set_maze(m); test_env.reset(); acts = bfs_actions(m)
    assert len(acts) == m["bfs"]
    for i, a in enumerate(acts):
        _, _, term, trunc, _ = test_env.step(a)
        assert term == (i == len(acts) - 1) and not trunc
# (2) banks are disjoint by seed and hash; fresh training mazes avoid every bank
all_m = [m for b in BANKS.values() for m in b]
assert len({m["hash"] for m in all_m}) == len(all_m) and len({m["seed"] for m in all_m}) == len(all_m)
for name, bank in BANKS.items():
    assert all(m["bfs"] >= m["n"] - 1 for m in bank), name
fresh = [test_env.fresh_maze(b % NB) for b in range(900)]
assert not any(m["hash"] in BANK_HASHES for m in fresh)
# (3) batched evaluator matches the env step by step (two fixed policies, deterministic actions)
def check_env_match(pol, mazes, ev):
    for k, m in enumerate(mazes):
        test_env.set_maze(m); obs, _ = test_env.reset()
        for t in range(cfg.max_steps):
            assert tuple(ev["traj"][t, k]) == test_env.pos and obs[3 * G * G:].sum() > 0
            obs, _, term, trunc, _ = test_env.step(int(pol(obs[None]).argmax()))
            if term or trunc: break
        assert term == ev["success"][k] and t + 1 == ev["steps"][k], k
R = np.random.default_rng(1).normal(size=(NPLANES * G * G, 4)).astype(np.float32)
def mixed(obs):    # test-only oracle (BFS from the decoded obs) on 2/3 of cells, random linear policy elsewhere
    out = obs @ R; o = obs.reshape(len(obs), NPLANES, G, G)
    for k in range(len(obs)):
        ag, gl = tuple(np.argwhere(o[k, 1])[0]), tuple(np.argwhere(o[k, 2])[0])
        if (ag[0] + ag[1]) % 3:
            out[k] = 0; out[k, bfs_actions(dict(n=G, walls=o[k, 0] > 0, start=ag, goal=gl))[0]] = 1
    return out
sample = BANKS["test"][::10] + BANKS["gen"][::10]
for pol in (lambda obs: obs @ R, mixed):
    ev = evaluate(pol, sample, deterministic=True, record=True)
    check_env_match(pol, sample, ev)
# (4) a random policy runs (uniform logits, sampled actions)
rand = evaluate(lambda o: np.zeros((len(o), 4), np.float32), BANKS["val"], deterministic=False, seed=0)
print(f"all tests passed | evaluator==env on {len(sample)} mazes x 2 policies, {int(ev['success'].sum())} successes with the mixed policy | "
      f"random policy val success {rand['success'].mean():.3f}")
print(pd.DataFrame({"bin": BIN_NAMES[:NB], "random success": per_bin(rand, range(NB)).round(2)}).T.to_string(header=False))


# ## 2. Student, curricula and the training loop
# 
# One block is one `learn(8192, reset_num_timesteps=False)` call. Curricula act through `set_bin`,
# `set_maze` and the per-episode `on_reset` hook. Episodes running at a block boundary finish on the
# maze they started with.

# In[ ]:


class Curriculum:
    needs_grid = False
    def __init__(self, cfg, envs, model, rng): self.cfg, self.envs, self.model, self.rng = cfg, envs, model, rng
    def setup(self): pass
    def before_block(self, t): pass
    def after_block(self, t): return {}
    def on_rollout_end(self, buf, grid): pass
    def overhead(self): return {}
    def restart_episodes(self):
        """Start fresh episodes in every env so the whole block uses the newly assigned bins. The cut episodes
        were already bootstrapped at the end of the previous rollout, so PPO treats them as truncated."""
        self.model._last_obs = self.model.env.reset()
        self.model._last_episode_starts = np.ones(self.cfg.n_envs, bool)

class Uniform(Curriculum):                       # A
    def setup(self):
        for e in self.envs: e.on_reset = lambda env: env.set_bin(self.rng.integers(NB))

class Fixed(Curriculum):                         # B: bins already ordered by size then p
    def before_block(self, t):
        stage = min(t // self.cfg.fixed_blocks_per_stage, NB - 1)
        for e in self.envs: e.set_bin(stage)
        if t > 0 and stage != min((t - 1) // self.cfg.fixed_blocks_per_stage, NB - 1): self.restart_episodes()
    def after_block(self, t): return dict(stage=min(t // self.cfg.fixed_blocks_per_stage, NB - 1))

class Replay(Curriculum):                        # C: PLR-inspired
    needs_grid = True
    def setup(self):
        self.buf, self.c, self.time = {}, 0, 0.0      # hash -> dict(maze, score, last)
        for e in self.envs: e.on_reset = self.choose
    def choose(self, env):
        t0 = time.perf_counter(); self.c += 1; cf = self.cfg
        if self.buf and self.rng.random() < cf.replay_prob:
            keys = list(self.buf); n = len(keys)
            score = np.array([self.buf[k]["score"] for k in keys]); last = np.array([self.buf[k]["last"] for k in keys])
            rank = np.empty(n); rank[np.argsort(-score, kind="stable")] = np.arange(1, n + 1)
            h = rank ** (-1 / cf.replay_temp); h /= h.sum()
            st = self.c - last; st = st / st.sum() if st.sum() > 0 else np.full(n, 1 / n)
            k = keys[self.rng.choice(n, p=(1 - cf.replay_staleness) * h + cf.replay_staleness * st)]
            self.buf[k]["last"] = self.c; env.set_maze(self.buf[k]["maze"]); env.tag = dict(replay=True, c=self.c)
        else:
            env.set_bin(self.rng.integers(NB)); env.tag = dict(replay=False, c=self.c)
        self.time += time.perf_counter() - t0
    def on_rollout_end(self, buf, grid):
        t0 = time.perf_counter(); adv = np.abs(buf.advantages); eps = {}
        for (i, j), ep in np.ndenumerate(grid): eps.setdefault(ep["uid"], (ep, []))[1].append(adv[i, j])
        for ep, a in sorted(eps.values(), key=lambda x: x[0]["c"]):     # latest episode per maze wins
            h = ep["maze"]["hash"]
            if h in self.buf: self.buf[h]["score"] = float(np.mean(a))
            else: self.buf[h] = dict(maze=ep["maze"], score=float(np.mean(a)), last=ep["c"])
        if len(self.buf) > self.cfg.replay_buffer_size:                  # evict lowest scores
            for k in sorted(self.buf, key=lambda k: self.buf[k]["score"])[:len(self.buf) - self.cfg.replay_buffer_size]:
                del self.buf[k]
        self.time += time.perf_counter() - t0
    def after_block(self, t):
        return dict(buffer=len(self.buf), mean_score=float(np.mean([v["score"] for v in self.buf.values()])))
    def overhead(self): return dict(replay_time=self.time)

class ProbeTeacher(Curriculum):                  # shared by D and E
    v = {}                                       # teacher-variant options (section 8); empty = the spec teacher
    def setup(self):
        self.probe_steps, self.probe_time = 0, 0.0
        self.s = self.probe(0); self.progress = np.zeros(NB); self.hist = [self.s]
    def probe(self, t):
        t0 = time.perf_counter(); crn = self.v.get("crn", False)
        seed = self.cfg.eval_seed * 1000 + (0 if crn else t) + 7919 * self.seed     # CRN: same seed every probe
        r = evaluate(self.model, BANKS["probe"], deterministic=False, seed=seed, crn=crn)
        self._last_steps = int(r["steps"].sum())
        self.probe_steps += self._last_steps; self.probe_time += time.perf_counter() - t0
        return per_bin(r, range(NB))
    def before_block(self, t):
        self.probs = self.policy_probs(t); self.probs = self.probs / self.probs.sum()   # float32 softmax -> exact sum 1
        if self.v.get("per_episode"):            # variant D4: every new episode draws its bin from the teacher
            self.ep_bins = []
            for e in self.envs: e.on_reset = self._pick_bin
            if t == 0: self.bins = np.array([], int)
            return
        self.bins = self.rng.choice(NB, self.cfg.n_envs, p=self.probs)
        for e, b in zip(self.envs, self.bins): e.set_bin(b)
        if t > 0: self.restart_episodes()
    def _pick_bin(self, env):
        b = int(self.rng.choice(NB, p=self.probs)); self.ep_bins.append(b); env.set_bin(b)
    def measured_progress(self, s_before, s_after):
        W = self.v.get("progress_window", 0)
        if not W or len(self.hist) < 3: return s_after - s_before
        H = np.array(self.hist[-W:]); x = np.arange(len(H)) - (len(H) - 1) / 2
        return (x[:, None] * (H - H.mean(0))).sum(0) / (x ** 2).sum() * (len(H) - 1)   # OLS change over the window
    def after_block(self, t):
        s_before, s_after = self.s, self.probe(t + 1)
        self.hist.append(s_after)
        if self.v.get("per_episode"): self.bins = np.array(self.ep_bins, int)
        prog = self.measured_progress(s_before, s_after)
        c = 4 * s_before * (1 - s_before); z = ((s_before == 0) & (s_after == 0)).astype(float)
        r = prog + self.cfg.bonus_c * c - self.cfg.penalty_z * z
        self.update(r)
        self.s, self.progress = s_after, prog
        return dict(probs=self.probs.copy(), bins=self.bins.copy(), s=s_after.copy(), r=r.copy(),
                    probe_steps=self._last_steps, **self.extra_log())
    def overhead(self): return dict(probe_steps=self.probe_steps, probe_time=self.probe_time)

class BanditTeacher(ProbeTeacher):               # D: linear softmax contextual bandit + REINFORCE
    def setup(self):
        self.w = torch.zeros(4, requires_grad=True); self.bias = torch.zeros(NB, requires_grad=True)
        wd = self.v.get("weight_decay", 0.0)
        self.opt = (torch.optim.AdamW([self.w, self.bias], lr=self.cfg.teacher_lr, weight_decay=wd) if wd
                    else torch.optim.Adam([self.w, self.bias], lr=self.cfg.teacher_lr))
        self.baseline, self.adv_sq, self.eps = 0.0, None, self.v.get("eps", self.cfg.teacher_eps)
        super().setup()
    def _probs(self, phi):
        return (1 - self.eps) * torch.softmax(phi @ self.w + self.bias, 0) + self.eps / NB
    def policy_probs(self, t):
        f = t / self.cfg.n_blocks; s, pr = torch.tensor(self.s, dtype=torch.float32), torch.tensor(self.progress, dtype=torch.float32)
        self.phi = torch.stack([s, pr, f * s, f * pr], 1)              # (9, 4), from the 19 features
        with torch.no_grad(): return self._probs(self.phi).numpy().astype(np.float64)
    def update(self, r):
        if len(self.bins) == 0: return
        rb = r[self.bins]; a = rb - self.baseline
        if self.v.get("adv_norm"):               # scale advantages by a running RMS so the step size tracks the signal
            m2 = float(np.mean(a ** 2)); self.adv_sq = m2 if self.adv_sq is None else 0.9 * self.adv_sq + 0.1 * m2
            a = a / (np.sqrt(self.adv_sq) + 1e-8)
        adv = torch.tensor(a, dtype=torch.float32); p = self._probs(self.phi)
        loss = -(torch.log(p[torch.as_tensor(self.bins)]) * adv).mean()
        if self.v.get("ent_bonus"): loss = loss + self.v["ent_bonus"] * (p * torch.log(p)).sum()   # minus beta * entropy
        self.opt.zero_grad(); loss.backward(); self.opt.step()
        self.baseline = self.cfg.baseline_decay * self.baseline + (1 - self.cfg.baseline_decay) * float(rb.mean())
    def extra_log(self): return dict(w=self.w.detach().numpy().copy(), bias=self.bias.detach().numpy().copy(), baseline=self.baseline)

class TSCLTeacher(ProbeTeacher):                 # E: per-bin running average of r
    def setup(self): self.avg = np.zeros(NB); super().setup()
    def policy_probs(self, t):
        z = self.avg / self.cfg.tscl_temp; e = np.exp(z - z.max())
        return (1 - self.cfg.teacher_eps) * e / e.sum() + self.cfg.teacher_eps / NB
    def update(self, r):
        upd = np.arange(NB) if self.cfg.tscl_update_all else np.unique(self.bins)
        self.avg[upd] = (1 - self.cfg.tscl_alpha) * self.avg[upd] + self.cfg.tscl_alpha * r[upd]
    def extra_log(self): return dict(avg=self.avg.copy())

ARMS = dict(A=Uniform, B=Fixed, C=Replay, D=BanditTeacher, E=TSCLTeacher)
ARM_NAMES = dict(A="Uniform", B="Fixed", C="Replay", D="Teacher", E="TSCL", **{k: f"Teacher {k}" for k in cfg.teacher_variants})

def make_curriculum(arm, cfg, envs, model, rng):
    if arm in cfg.teacher_variants:
        cur = BanditTeacher(cfg, envs, model, rng); cur.v = cfg.teacher_variants[arm]; return cur
    return ARMS[arm](cfg, envs, model, rng)

def arm_file(arm, cfg):
    """Variant runs carry a hash of their options, so editing a variant never reuses a stale result."""
    if arm not in cfg.teacher_variants: return arm
    return f"{arm}-{hashlib.sha1(json.dumps(cfg.teacher_variants[arm], sort_keys=True).encode()).hexdigest()[:6]}"


# In[ ]:


class TrainCallback(BaseCallback):
    """Records training episodes and, for the replay arm, which episode produced each rollout transition."""
    def __init__(self, cur):
        super().__init__(); self.cur, self.eps = cur, []
    def _on_rollout_start(self):
        if self.cur.needs_grid: self.grid = np.empty((self.cur.cfg.n_steps, self.cur.cfg.n_envs), object)
    def _on_step(self):
        pos = self.model.rollout_buffer.pos            # slot this transition will occupy
        for i, (info, d) in enumerate(zip(self.locals["infos"], self.locals["dones"])):
            if self.cur.needs_grid: self.grid[pos, i] = info["ep"]
            if d: self.eps.append((info["ep"]["maze"]["bin"], info["success"], info["steps"], info["ep"].get("replay", False)))
        return True
    def _on_rollout_end(self):
        self.cur.on_rollout_end(self.model.rollout_buffer, self.grid if self.cur.needs_grid else None)
    def pop(self):
        e = np.array(self.eps, dtype=float).reshape(-1, 4); self.eps = []
        return dict(train_eps=len(e), train_success=e[:, 1].mean() if len(e) else np.nan,
                    train_len=e[:, 2].mean() if len(e) else np.nan, replay_frac=e[:, 3].mean() if len(e) else np.nan,
                    bin_counts=np.bincount(e[:, 0].astype(int), minlength=NB))

def make_model(cfg, envs, seed, device):
    torch.manual_seed(seed); np.random.seed(seed)
    if cfg.torch_threads: torch.set_num_threads(cfg.torch_threads)
    return PPO("MlpPolicy", DummyVecEnv([lambda e=e: e for e in envs]), n_steps=cfg.n_steps, batch_size=cfg.batch_size,
               n_epochs=cfg.n_epochs, learning_rate=cfg.lr, gamma=cfg.gamma, gae_lambda=cfg.gae_lambda,
               clip_range=cfg.clip_range, ent_coef=cfg.ent_coef, seed=seed, device=device, verbose=0,
               policy_kwargs=dict(net_arch=dict(pi=list(cfg.net_arch), vf=list(cfg.net_arch))))

def validate(model, block):
    rd = evaluate(model, BANKS["val"], True); rs = evaluate(model, BANKS["val"], False, seed=cfg.eval_seed)
    return dict(block=block, ppo_steps=block * cfg.steps_per_block, success=rd["success"].mean(),
                success_sampled=rs["success"].mean(), per_bin=per_bin(rd, range(NB)), per_bin_sampled=per_bin(rs, range(NB)))

def final_eval(model, cfg):
    """Deterministic: one episode per maze. Sampled: n_sampled_eps episodes per maze with fixed seeds (same for every model)."""
    out = {}
    for split in ("test", "gen"):
        out[split, "det"] = evaluate(model, BANKS[split], True)
        out[split, "samp_all"] = [evaluate(model, BANKS[split], False, seed=cfg.eval_seed + j) for j in range(cfg.n_sampled_eps)]
        out[split, "samp"] = out[split, "samp_all"][0]
    return out

def samp_success(res, split):
    """Per-maze sampled success rate, averaged over the sampled episodes."""
    return np.mean([e["success"] for e in res["final"][split, "samp_all"]], 0)

def run_dir(cfg): return f"{cfg.root}/runs/{cfg.hash()}"

def run(arm, seed, cfg, save=True, desc=None):
    path = f"{run_dir(cfg)}/{arm_file(arm, cfg)}_s{seed}.pkl"
    if save and os.path.exists(path):
        with open(path, "rb") as f: res = pickle.load(f)
        if ("test", "samp_all") not in res["final"]:     # runs saved before the sampled-primary switch
            res["final"].update(final_eval(PPO.load(path.replace(".pkl", "_model.zip"), device="cpu"), cfg))
            with open(path + ".tmp", "wb") as f: pickle.dump(res, f)
            os.replace(path + ".tmp", path)
        return res
    n_blocks = cfg.n_blocks
    envs = [MazeEnv(cfg, BANK_HASHES, seed=10_000 * (seed + 1) + i, idx=i) for i in range(cfg.n_envs)]
    model = make_model(cfg, envs, seed, cfg.device)
    cur = make_curriculum(arm, cfg, envs, model, np.random.default_rng(seed + 777)); cur.seed = seed
    cb = TrainCallback(cur); t_start = time.time(); t_val = 0.0
    cur.setup()
    t0 = time.time(); val = [validate(model, 0)]; t_val += time.time() - t0
    blocks = []
    for t in tqdm(range(n_blocks), desc=desc or f"{arm} s{seed}", mininterval=30):
        cur.before_block(t)
        model.learn(cfg.steps_per_block, reset_num_timesteps=False, callback=cb)
        blocks.append(dict(block=t + 1, **cur.after_block(t), **cb.pop()))
        if (t + 1) % cfg.val_every == 0 or t + 1 == n_blocks:
            t0 = time.time(); val.append(validate(model, t + 1)); t_val += time.time() - t0
    wall = time.time() - t_start
    final = final_eval(model, cfg)
    res = dict(arm=arm, seed=seed, cfg=asdict(cfg), cfg_hash=cfg.hash(), ppo_steps=model.num_timesteps,
               wall=wall, val_time=t_val, val=val, blocks=blocks, final=final, **cur.overhead())
    if save:
        os.makedirs(run_dir(cfg), exist_ok=True)
        model.save(path.replace(".pkl", "_model.zip"))
        with open(path + ".tmp", "wb") as f: pickle.dump(res, f)
        os.replace(path + ".tmp", path)
    return res


# ## 3. Pilot: device benchmark, then arm A with one seed

# In[ ]:


def bench_device(cfg):
    path = f"{cfg.root}/device_bench.json"
    if os.path.exists(path):
        with open(path) as f: return json.load(f)
    out = {}
    for dev in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
        envs = [MazeEnv(cfg, BANK_HASHES, seed=i, idx=i) for i in range(cfg.n_envs)]
        model = make_model(cfg, envs, 0, dev); cur = Uniform(cfg, envs, model, np.random.default_rng(0)); cur.setup()
        model.learn(cfg.steps_per_block, reset_num_timesteps=False)          # warm-up block
        t0 = time.time()
        for _ in range(cfg.bench_blocks): model.learn(cfg.steps_per_block, reset_num_timesteps=False)
        out[dev] = (time.time() - t0) / cfg.bench_blocks
    with open(path, "w") as f: json.dump(out, f)
    return out

if reached("pilot"):
    bench = bench_device(cfg)
    best = min(bench, key=bench.get)
    print({k: f"{v:.2f} s/block" for k, v in bench.items()}, "-> using", best)
    cfg = replace(cfg, device=best)
print("config hash:", cfg.hash(), "| device:", cfg.device)


# In[ ]:


def val_frame(res):
    return pd.DataFrame([dict(arm=res["arm"], seed=res["seed"], block=v["block"], ppo_steps=v["ppo_steps"],
                              success=v["success"], success_sampled=v["success_sampled"],
                              primary=v["success_sampled"] if cfg.primary == "sampled" else v["success"]) for v in res["val"]])

def auc(res):
    v = val_frame(res); return float(np.trapezoid(v.primary, v.ppo_steps) / v.ppo_steps.iloc[-1])

if reached("pilot"):
    pilot = run("A", 0, cfg)
    v = val_frame(pilot); final_val = v.primary.iloc[-1]
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.plot(v.ppo_steps, v.success, label="deterministic"); ax.plot(v.ppo_steps, v.success_sampled, label="sampled")
    ax.set(xlabel="PPO steps", ylabel="validation success", title="Pilot: arm A, seed 0", ylim=(0, 1)); ax.legend(); plt.show()
    last = pilot["val"][-1]
    pb = pd.DataFrame({"bin": BIN_NAMES[:NB], "val success (det)": last["per_bin"].round(2),
                       "val success (sampled)": last.get("per_bin_sampled", np.full(NB, np.nan)).round(2)})
    print(pb.T.to_string(header=False))
    print(f"final val success ({cfg.primary}, primary) {final_val:.3f} | det {v.success.iloc[-1]:.3f} | AUC {auc(pilot):.3f} | wall {pilot['wall']/60:.1f} min "
          f"(validation {pilot['val_time']:.0f} s) | PPO steps {pilot['ppo_steps']:,}")
    gate_ok = cfg.gate_lo <= final_val <= cfg.gate_hi
    print("PILOT GATE", "PASSED" if gate_ok else f"FAILED: outside [{cfg.gate_lo}, {cfg.gate_hi}]; adjust settings before freezing")
    if not gate_ok and not cfg.pilot_override and reached("teacher"):
        raise RuntimeError("Pilot gate failed. Adjust settings or set pilot_override=True.")


# ## 4. Teacher loop: arm D, one seed

# In[ ]:


def teacher_plots(res, title):
    B = res["blocks"]; P = np.stack([b["probs"] for b in B]); Rw = np.stack([b["r"] for b in B]); S = np.stack([b["s"] for b in B])
    fig, axs = plt.subplots(1, 4 if "w" in B[0] else 3, figsize=(18, 3.6))
    for ax, M, name in zip(axs, [P, Rw, S], ["bin probability", "reward r[a]", "probe success s[a]"]):
        im = ax.imshow(M.T, aspect="auto", cmap="viridis", interpolation="nearest")
        ax.set(yticks=range(NB), yticklabels=BIN_NAMES[:NB], xlabel="block", title=name); plt.colorbar(im, ax=ax)
    if "w" in B[0]:
        Wt = np.stack([b["w"] for b in B])
        for k, lab in enumerate(["s", "progress", "f*s", "f*progress"]): axs[3].plot(Wt[:, k], label=lab)
        axs[3].set(xlabel="block", title="shared weights w"); axs[3].legend(fontsize=8)
    fig.suptitle(title); plt.tight_layout(); plt.show()

if reached("teacher"):
    resD = run("D", 0, cfg)
    teacher_plots(resD, "Arm D (bandit teacher), seed 0")
    print(f"final val sampled {resD['val'][-1]['success_sampled']:.3f}, det {resD['val'][-1]['success']:.3f} | wall {resD['wall']/60:.1f} min | "
          f"probe steps {resD['probe_steps']:,} ({resD['probe_steps']/resD['ppo_steps']:.1%} of PPO budget) | probe time {resD['probe_time']:.0f} s")
    print("final w:", resD["blocks"][-1]["w"].round(3), "| final bias:", resD["blocks"][-1]["bias"].round(2))


# ## 5. Smoke test: arms B, C and E with one seed

# In[ ]:


if reached("smoke"):
    for arm in ["B", "C", "E"]:
        r = run(arm, 0, cfg)
        extra = {k: (f"{r[k]:,}" if isinstance(r[k], int) else f"{r[k]:.0f} s") for k in ("probe_steps", "probe_time", "replay_time") if k in r}
        print(f"{arm} {ARM_NAMES[arm]:8s} final val sampled {r['val'][-1]['success_sampled']:.3f}, det {r['val'][-1]['success']:.3f} | AUC {auc(r):.3f} | wall {r['wall']/60:.1f} min | {extra}")
    teacher_plots(run("E", 0, cfg), "Arm E (TSCL average), seed 0")


# ## 6. Frozen config, 3 seeds per arm

# In[ ]:


if reached("full"):
    print("frozen config", cfg.hash()); print(json.dumps(asdict(cfg), default=str))
    for seed in cfg.seeds:
        for arm in cfg.arms: run(arm, seed, cfg)


# ## 7. Final evaluation and plots
# Uses every finished run for the frozen config hash, so it also works on partial results.

# In[ ]:


def load_runs(cfg, arms=None, seeds=None):
    out = []
    d = run_dir(cfg)
    for a in arms or cfg.arms:
        for s in seeds or cfg.seeds:
            p = f"{d}/{arm_file(a, cfg)}_s{s}.pkl"
            if os.path.exists(p):
                with open(p, "rb") as f: out.append(pickle.load(f))
    return out

def efficiency(evals):
    """BFS length / path length over all successful episodes in one evaluation or a list of them."""
    evals = evals if isinstance(evals, list) else [evals]
    e = np.concatenate([x["bfs"][x["success"]] / x["steps"][x["success"]] for x in evals])
    return float(e.mean()) if len(e) else np.nan

RUNS = load_runs(cfg)
rows = []
for r in RUNS:
    f = r["final"]
    rows.append(dict(arm=r["arm"], seed=r["seed"],
        test_samp=samp_success(r, "test").mean(), test_det=f["test", "det"]["success"].mean(),
        gen_samp=samp_success(r, "gen").mean(), gen_det=f["gen", "det"]["success"].mean(),
        eff_test=efficiency(f["test", "samp_all"]), eff_gen=efficiency(f["gen", "samp_all"]),
        eff_test_det=efficiency(f["test", "det"]), eff_gen_det=efficiency(f["gen", "det"]),
        val_final=r["val"][-1]["success_sampled" if cfg.primary == "sampled" else "success"], val_auc=auc(r), wall_min=r["wall"] / 60,
        probe_steps=r.get("probe_steps", 0), probe_time_s=r.get("probe_time", 0.0), replay_time_s=r.get("replay_time", 0.0)))
runs_df = pd.DataFrame(rows)
os.makedirs(f"{cfg.root}/figures", exist_ok=True)
if len(runs_df):
    runs_df.to_csv(f"{cfg.root}/runs_summary.csv", index=False)
    agg = runs_df.drop(columns="seed").groupby("arm").agg(["mean", "std"])
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    agg.insert(0, "n_seeds", runs_df.groupby("arm").size())
    agg.to_csv(f"{cfg.root}/arm_summary.csv")
    show = ["test_samp", "test_det", "gen_samp", "gen_det", "eff_test", "eff_gen", "eff_test_det", "val_auc", "wall_min", "probe_steps", "probe_time_s", "replay_time_s"]
    display(pd.DataFrame({c: agg[f"{c}_mean"].map("{:.3f}".format) + " ± " + agg[f"{c}_std"].fillna(0).map("{:.3f}".format) for c in show})
            .assign(n_seeds=agg.n_seeds).rename(index=ARM_NAMES))
    # success per bin (primary metric), mean over seeds
    def bin_rates(r, split, bins):
        if cfg.primary == "sampled": return per_bin(dict(success=samp_success(r, split), bin=r["final"][split, "det"]["bin"]), bins)
        return per_bin(r["final"][split, "det"], bins)
    pb = pd.DataFrame([dict(arm=r["arm"], seed=r["seed"], **dict(zip(BIN_NAMES[:NB], bin_rates(r, "test", range(NB)))),
                            **dict(zip(BIN_NAMES[NB:], bin_rates(r, "gen", range(NB, NB + len(GEN_BINS))))))
                       for r in RUNS])
    pb.to_csv(f"{cfg.root}/per_bin_success.csv", index=False)
    display(pb.drop(columns="seed").groupby("arm").mean().rename(index=ARM_NAMES).round(2))


# In[ ]:


COLORS = dict(A="tab:gray", B="tab:orange", C="tab:green", D="tab:blue", E="tab:purple",
              D1="tab:cyan", D2="navy", D3="tab:olive", D4="tab:red")
if len(runs_df):
    arms_here = [a for a in cfg.arms if a in set(runs_df.arm)]
    fig, axs = plt.subplots(1, 2, figsize=(13, 4))
    # Plot 1: validation success vs PPO steps
    V = pd.concat([val_frame(r) for r in RUNS])
    for a in arms_here:
        g = V[V.arm == a].groupby("ppo_steps").primary; m, s = g.mean(), g.std().fillna(0)
        axs[0].plot(m.index, m, color=COLORS[a], label=ARM_NAMES[a]); axs[0].fill_between(m.index, m - s, m + s, color=COLORS[a], alpha=0.2)
    axs[0].set(xlabel="PPO steps", ylabel=f"validation success ({cfg.primary})", title="1. Validation success (mean ± SD over seeds)"); axs[0].legend()
    # Plot 2: final test success per arm
    x = np.arange(len(arms_here)); wbar = 0.38
    for k, (col, lab) in enumerate([("test_samp", "sampled (primary)"), ("test_det", "deterministic")]):
        g = runs_df.groupby("arm")[col]
        axs[1].bar(x + (k - 0.5) * wbar, g.mean()[arms_here], wbar, yerr=g.std().fillna(0)[arms_here], capsize=3, label=lab,
                   color=[COLORS[a] for a in arms_here], alpha=1.0 if k == 0 else 0.5)
        for a_i, a in enumerate(arms_here):
            axs[1].scatter(np.full((runs_df.arm == a).sum(), x[a_i] + (k - 0.5) * wbar), runs_df[runs_df.arm == a][col], color="k", s=8, zorder=3)
    axs[1].set(xticks=x, xticklabels=[ARM_NAMES[a] for a in arms_here], ylabel="test success", title="2. Final test success (200 mazes)", ylim=(0, 1)); axs[1].legend()
    plt.tight_layout(); fig.savefig(f"{cfg.root}/figures/1_2_validation_and_test.png", dpi=150); plt.show()

    fig, axs = plt.subplots(1, 2, figsize=(13, 4))
    # Plot 3: success by maze size (8 and 10 unseen)
    sizes = sorted(cfg.sizes + cfg.gen_sizes)
    for a in arms_here:
        per_seed = []
        for r in [r for r in RUNS if r["arm"] == a]:
            succ = np.concatenate([samp_success(r, sp) if cfg.primary == "sampled" else r["final"][sp, "det"]["success"] for sp in ("test", "gen")])
            res = dict(success=succ, bin=np.concatenate([r["final"][sp, "det"]["bin"] for sp in ("test", "gen")]))
            n_of = np.array([ALL_BINS[b][0] for b in res["bin"]])
            per_seed.append([res["success"][n_of == n].mean() for n in sizes])
        P = np.array(per_seed)
        axs[0].errorbar(sizes, P.mean(0), yerr=P.std(0, ddof=1) if len(P) > 1 else None, marker="o", capsize=3, color=COLORS[a], label=ARM_NAMES[a])
    for n in cfg.gen_sizes: axs[0].axvspan(n - 0.3, n + 0.3, color="k", alpha=0.07)
    axs[0].set(xticks=sizes, xlabel="maze size (shaded = unseen in training)", ylabel=f"success ({cfg.primary})", title="3. Success by maze size", ylim=(0, 1)); axs[0].legend()
    # Plot 5: path efficiency
    for k, (col, lab) in enumerate([("eff_test", "test (sampled)"), ("eff_gen", "generalization (sampled)")]):
        g = runs_df.groupby("arm")[col]
        axs[1].bar(x + (k - 0.5) * wbar, g.mean()[arms_here], wbar, yerr=g.std().fillna(0)[arms_here], capsize=3, label=lab,
                   color=[COLORS[a] for a in arms_here], alpha=1.0 if k == 0 else 0.5)
    axs[1].set(xticks=x, xticklabels=[ARM_NAMES[a] for a in arms_here], ylabel="BFS length / path length", title="5. Path efficiency on successes", ylim=(0, 1.05)); axs[1].legend()
    plt.tight_layout(); fig.savefig(f"{cfg.root}/figures/3_5_size_and_efficiency.png", dpi=150); plt.show()

    # Plot 4: teacher bin probabilities over training (mean over seeds)
    tarms = [a for a in ("D", "E") if a in arms_here]
    if tarms:
        fig, axs = plt.subplots(1, len(tarms), figsize=(7 * len(tarms), 3.8), squeeze=False)
        for ax, a in zip(axs[0], tarms):
            P = np.mean([np.stack([b["probs"] for b in r["blocks"]]) for r in RUNS if r["arm"] == a], 0)
            im = ax.imshow(P.T, aspect="auto", cmap="viridis", interpolation="nearest", vmin=0)
            ax.set(yticks=range(NB), yticklabels=BIN_NAMES[:NB], xlabel="block", title=f"4. {ARM_NAMES[a]} bin probabilities"); plt.colorbar(im, ax=ax)
        plt.tight_layout(); fig.savefig(f"{cfg.root}/figures/4_teacher_probs.png", dpi=150); plt.show()


# ## 8. Improving the teacher (after the frozen comparison)
# 
# **Diagnosis of D.** The per-block probe progress is about 0.0005 while two probes of the *same* policy differ by
# about 0.043 (lag-1 autocorrelation of progress is about -0.5, the signature of differenced noise). So the reward is
# almost entirely the `0.1*c` bonus: the teacher learns "pick bins near 50% success", its weights grow without bound,
# its distribution collapses and the easy bins are starved. Common random numbers in probes cut the noise by only
# 10-25%, so the progress signal must also be averaged over time.
# 
# **Variants** (teacher only; same student, PPO budget, probes and evaluation), cumulative:
# - D1: CRN probes + progress = OLS fitted change over the last 50 probes (feature and reward).
# - D2: D1 + bounded teacher (advantage normalization, entropy bonus 0.05, AdamW weight decay 0.01).
# - D3: D2 + uniform floor 0.3 instead of 0.1.
# - D4: D2 + each episode draws its bin from the teacher (instead of one bin per env per block).
# 
# **Selection rule, fixed before running:** highest sampled validation AUC on seed `tune_seed`; test and
# generalization numbers are not used. The chosen variant then runs on all seeds. Only D received this tuning.

# In[ ]:


def teacher_diag(res):
    """Mechanism diagnostics from the block logs of a probe-based teacher run."""
    B = res["blocks"]; S = np.stack([b["s"] for b in B]); P = np.stack([b["probs"] for b in B])
    raw = np.diff(S, axis=0)
    ac = np.nanmean([np.corrcoef(raw[:-1, a], raw[1:, a])[0, 1] for a in range(NB)])
    ent = -(P * np.log(P)).sum(1); cnt = np.stack([b["bin_counts"] for b in B]).sum(0); share = cnt / cnt.sum()
    return dict(arm=res["arm"], seed=res["seed"], val_auc=auc(res), val_final=val_frame(res).primary.iloc[-1],
                entropy_last300=ent[-300:].mean(), maxprob_last300=P[-300:].max(1).mean(),
                min_bin_share=share.min(), easy_share=share[[0, 1, 3]].mean(), probe_ac=ac,
                w_abs_end=float(np.abs(B[-1]["w"]).max()) if "w" in B[0] else np.nan)

if reached("tune"):
    screen = [run(a, cfg.tune_seed, cfg) for a in cfg.teacher_variants]
    base = load_runs(cfg, ["A", "D", "E"], [cfg.tune_seed])
    diag = pd.DataFrame([teacher_diag(r) if r["arm"] in ("D", "E") or r["arm"] in cfg.teacher_variants else
                         dict(arm=r["arm"], seed=r["seed"], val_auc=auc(r), val_final=val_frame(r).primary.iloc[-1]) for r in base + screen])
    print(f"Screening on seed {cfg.tune_seed} (validation only; uniform entropy = {np.log(NB):.2f}, uniform bin share = {1/NB:.3f})")
    display(diag.set_index("arm").drop(columns="seed").round(3))
    choice_path = f"{run_dir(cfg)}/teacher_choice.json"
    if os.path.exists(choice_path):
        with open(choice_path) as f: CHOSEN = json.load(f)["chosen"]
    else:
        CHOSEN = max(cfg.teacher_variants, key=lambda a: auc(next(r for r in screen if r["arm"] == a)))
        with open(choice_path, "w") as f:
            json.dump(dict(chosen=CHOSEN, rule="max sampled val AUC on tune_seed",
                           val_auc={r["arm"]: auc(r) for r in screen}), f, indent=1)
    print("chosen variant:", CHOSEN, cfg.teacher_variants[CHOSEN])


# In[ ]:


if reached("tune"):
    for sd in cfg.seeds: run(CHOSEN, sd, cfg)
    arms_cmp = list(cfg.arms) + [CHOSEN]
    R = load_runs(cfg, arms_cmp)
    rows = [dict(arm=r["arm"], seed=r["seed"], test_samp=samp_success(r, "test").mean(), gen_samp=samp_success(r, "gen").mean(),
                 test_det=r["final"]["test", "det"]["success"].mean(), gen_det=r["final"]["gen", "det"]["success"].mean(),
                 eff_test=efficiency(r["final"]["test", "samp_all"]), val_auc=auc(r), wall_min=r["wall"] / 60,
                 probe_steps=r.get("probe_steps", 0)) for r in R]
    cmp_df = pd.DataFrame(rows); cmp_df.to_csv(f"{cfg.root}/teacher_improvement_runs.csv", index=False)
    g = cmp_df.drop(columns="seed").groupby("arm"); m, sd_ = g.mean(), g.std().fillna(0)
    tab = (m.map("{:.3f}".format) + " ± " + sd_.map("{:.3f}".format)).assign(n_seeds=g.size()).reindex(arms_cmp).rename(index=ARM_NAMES)
    tab.to_csv(f"{cfg.root}/teacher_improvement_summary.csv"); display(tab)
    pair = cmp_df.pivot(index="seed", columns="arm")
    for met in ("test_samp", "gen_samp", "val_auc"):
        print(f"{met}: {CHOSEN} - A per seed {(pair[met][CHOSEN] - pair[met]['A']).round(3).tolist()} | "
              f"{CHOSEN} - D per seed {(pair[met][CHOSEN] - pair[met]['D']).round(3).tolist()}")
    display(pd.DataFrame([teacher_diag(r) for r in R if r["arm"] in ("D", "E", CHOSEN)]).groupby("arm").mean().drop(columns="seed").round(3))
    fig, axs = plt.subplots(1, 3, figsize=(19, 4))
    V = pd.concat([val_frame(r) for r in R])
    for a in ["A", "D", "E", CHOSEN]:
        gg = V[V.arm == a].groupby("ppo_steps").primary; mm, ss = gg.mean(), gg.std().fillna(0)
        axs[0].plot(mm.index, mm, color=COLORS[a], label=ARM_NAMES[a]); axs[0].fill_between(mm.index, mm - ss, mm + ss, color=COLORS[a], alpha=0.2)
    axs[0].set(xlabel="PPO steps", ylabel="validation success (sampled)", title="Validation success, improved teacher"); axs[0].legend()
    for ax, a in zip(axs[1:], ["D", CHOSEN]):
        P = np.mean([np.stack([b["probs"] for b in r["blocks"]]) for r in R if r["arm"] == a], 0)
        im = ax.imshow(P.T, aspect="auto", cmap="viridis", interpolation="nearest", vmin=0)
        ax.set(yticks=range(NB), yticklabels=BIN_NAMES[:NB], xlabel="block", title=f"{ARM_NAMES[a]} bin probabilities"); plt.colorbar(im, ax=ax)
    plt.tight_layout(); fig.savefig(f"{cfg.root}/figures/6_teacher_improvement.png", dpi=150); plt.show()


# ## Notes on choices the spec left open
# 
# - **Pilot change 1: observation.** With the spec's 3 planes, arm A reached 0.54 sampled but only 0.03 deterministic
#   validation success: 90% of deterministic failures pushed into a wall forever, because a blocked move leaves the obs
#   unchanged and argmax repeats. A previous-position or last-action feature would not fix this (a second blocked move
#   again gives an identical obs), so a 4th plane holds per-cell visit counts this episode, min(count, 16) / 16.
# - **Pilot change 2: budget.** 980 blocks instead of 245 (sampled success was still rising at 2M steps). Arm B scales
#   its stages to 108 blocks each (27 x 4); the last 8 blocks stay on the hardest bin.
# - **Pilot change 3: wall-bump penalty.** With the visit plane, deterministic success was still only 0.17 (sampled 0.70):
#   the trained policy kept its argmax on a wall move, since sampled rollouts escape by chance. A move into a wall now
#   gives -0.01 instead of -0.001.
# - **Pilot change 4: primary metric.** After three tries deterministic validation success stayed at 0.20 (sampled 0.76):
#   the memoryless policy stays uncertain (top action about 0.6), so argmax is a poor summary of it. The primary metric is
#   now sampled-action success: validation curves, AUC and the gate use one sampled episode per maze; the final evaluation
#   averages 5 sampled episodes per maze with fixed seeds, identical for every model. Deterministic is reported as secondary.
#   Path efficiency is computed on sampled successes (deterministic efficiency is also in the table).
# - **Probe and validation sets.** Teachers probe on all 900 probe mazes and validation uses all 180 validation mazes.
# - **Test split.** 200 test mazes over 9 bins: 23 in bins 0 and 1, 22 in the others.
# - **Reward.** The goal step gives +1 (no step penalty on that step); every other step gives -0.001, or -0.01 if the move hit a wall.
# - **Validation** runs at block 0 and every 10 blocks (the last is block 980), with deterministic and sampled actions (sampled is primary).
#   AUC is the trapezoid area under validation success over PPO steps, divided by total steps.
# - **Block boundaries.** `learn` does not reset the envs. When a curriculum assigns new bins (B at a stage change, D and E
#   every block) all envs start fresh episodes, so the whole block is spent on the assigned bins. A and C pick per episode.
# - **Replay buffer** is capped at `replay_buffer_size` mazes; when full, the lowest-scoring mazes are evicted. Scores use
#   GAE advantages from the rollout buffer for the transitions of each maze's latest episode in that rollout.
#   Staleness is the number of episodes since a maze was last chosen.
# - **TSCL average (E).** r is measured for every bin each block, so all 9 running averages update (`tscl_update_all=True`).
# - **Teacher baseline** starts at 0 (no bias correction) and is updated after each REINFORCE step with the mean reward of the 16 sampled bins.
# - **Overhead.** Probe episodes do not count toward the PPO budget; their steps and time are recorded per run.
#   Wall-clock includes probes and validation; validation time is also reported separately.
