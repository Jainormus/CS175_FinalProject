"""Maze generation, bins, observation encoding and the fixed maze banks."""
import collections, hashlib, json, os, pickle
import numpy as np

MOVES = ((-1, 0), (1, 0), (0, -1), (0, 1))      # up, down, left, right
MOVES_ARR = np.array(MOVES)
NPLANES = 4                                      # walls, agent, goal, visit counts


class Bins:
    """Training bins 0..NB-1 (ordered by size then p, so also by difficulty), then generalization bins."""
    def __init__(self, cfg):
        self.train = [(n, p) for n in cfg.sizes for p in cfg.ps]
        self.gen = [(n, p) for n in cfg.gen_sizes for p in cfg.ps]
        self.all = self.train + self.gen
        self.NB = len(self.train)
        self.names = [f"{n}x{n} p={p:.1f}" for n, p in self.all]


def bfs_dist(walls, start, goal):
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


def bfs_actions(m):
    """One shortest action sequence (tests only)."""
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


def maze_hash(walls, start, goal):
    h = hashlib.sha1(bytes([walls.shape[0], *start, *goal])); h.update(np.packbits(walls).tobytes())
    return h.hexdigest()[:16]


def make_maze(n, p, seed, bin_id, horizon):
    """Deterministic in seed: resample until the BFS path length is at least n-1 (as in experiment 1)."""
    rng = np.random.default_rng(seed)
    while True:
        walls = rng.random((n, n)) < p
        free = np.flatnonzero(~walls)
        if len(free) < 2: continue
        s, g = rng.choice(free, 2, replace=False)
        start, goal = divmod(int(s), n), divmod(int(g), n)
        L = bfs_dist(walls, start, goal)
        if L >= n - 1:
            return dict(n=n, p=p, bin=bin_id, walls=walls, start=start, goal=goal, bfs=L, horizon=horizon,
                        seed=int(seed), hash=maze_hash(walls, start, goal))


def padded_walls(m, G):
    w = np.ones((G, G), bool); w[:m["n"], :m["n"]] = m["walls"]; return w


def encode_batch(W, pos, goal, visits, visit_scale):
    N, G = W.shape[0], W.shape[1]
    o = np.zeros((N, NPLANES, G, G), np.float32); a = np.arange(N)
    o[:, 0] = W; o[a, 1, pos[:, 0], pos[:, 1]] = 1; o[a, 2, goal[:, 0], goal[:, 1]] = 1
    o[:, 3] = np.minimum(visits, visit_scale) / visit_scale
    return o.reshape(N, -1)


def build_banks(cfg, bins):
    """train: the only mazes the student ever trains on (teachers probe a subset of them).
    val/test/gen: held out. All banks are disjoint by hash. Cached by the parameters that define them."""
    key = hashlib.sha1(json.dumps([cfg.sizes, cfg.ps, cfg.gen_sizes, cfg.horizon_mult, cfg.n_train_per_bin,
                                   cfg.n_val_per_bin, cfg.n_test_per_bin, cfg.n_gen_per_bin, cfg.bank_seeds]).encode()).hexdigest()[:8]
    root = getattr(cfg, "bank_root", "") or cfg.root
    path = f"{root}/banks_{key}.pkl"
    if os.path.exists(path):
        with open(path, "rb") as f: return pickle.load(f)
    seeds, used, banks = dict(cfg.bank_seeds), set(), {}

    def gen(name, counts):
        out, seed = [], seeds[name]
        for b, k in counts:
            n, p = bins.all[b]; got = 0
            while got < k:
                m = make_maze(n, p, seed, b, cfg.horizon(n)); seed += 1
                if m["hash"] in used: continue
                used.add(m["hash"]); m["bank"] = name; out.append(m); got += 1
        return out

    NB = bins.NB
    banks["train"] = gen("train", [(b, cfg.n_train_per_bin) for b in range(NB)])
    banks["val"] = gen("val", [(b, cfg.n_val_per_bin) for b in range(NB)])
    banks["test"] = gen("test", [(b, cfg.n_test_per_bin) for b in range(NB)])
    banks["gen"] = gen("gen", [(NB + b, cfg.n_gen_per_bin) for b in range(len(bins.gen))])
    by_bin = [[m for m in banks["train"] if m["bin"] == b] for b in range(NB)]
    banks["train_by_bin"] = by_bin
    banks["probe"] = [m for b in range(NB) for m in by_bin[b][:cfg.n_probe_per_bin]]
    os.makedirs(root, exist_ok=True)
    with open(path + ".tmp", "wb") as f: pickle.dump(banks, f)
    os.replace(path + ".tmp", path)
    return banks
