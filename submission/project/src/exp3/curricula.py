"""Shared context (experiment 2 banks + the held-out teacher probe bank) and the two curricula."""
import hashlib, json, os, pickle, time
import numpy as np

from exp2.mazes import Bins, build_banks, make_maze
from exp2.env import per_bin
from .students import evaluate


class Context:
    """Bins and banks. train/val/test/gen/probe are the experiment 2 banks (same seeds, so the same mazes);
    tprobe is new: 20 held-out mazes per training bin, disjoint from every other bank, used only by the teacher."""
    def __init__(self, cfg):
        self.cfg, self.bins = cfg, Bins(cfg)
        self.NB, self.G = self.bins.NB, cfg.grid
        self.banks = build_banks(cfg, self.bins)
        self.banks["tprobe"] = self._tprobe()
        fp = self.fingerprint()
        if cfg.expected_bank_fingerprint and fp != cfg.expected_bank_fingerprint:
            raise RuntimeError(f"maze banks differ from the reference ({fp} != {cfg.expected_bank_fingerprint})")

    def fingerprint(self):
        h = hashlib.sha1()
        for k in ("train", "val", "test", "gen", "probe", "tprobe"):
            for m in self.banks[k]: h.update(m["hash"].encode())
        return h.hexdigest()[:12]

    def _tprobe(self):
        cfg = self.cfg
        key = hashlib.sha1(json.dumps([cfg.sizes, cfg.ps, cfg.horizon_mult, cfg.n_tprobe_per_bin, cfg.tprobe_seed]).encode()).hexdigest()[:8]
        root = cfg.bank_root or cfg.root
        path = f"{root}/tprobe_{key}.pkl"
        if os.path.exists(path):
            with open(path, "rb") as f: return pickle.load(f)
        used = {m["hash"] for k in ("train", "val", "test", "gen") for m in self.banks[k]}
        out, seed = [], cfg.tprobe_seed
        for b in range(self.NB):
            n, p = self.bins.train[b]; got = 0
            while got < cfg.n_tprobe_per_bin:
                m = make_maze(n, p, seed, b, cfg.horizon(n)); seed += 1
                if m["hash"] in used: continue
                used.add(m["hash"]); m["bank"] = "tprobe"; out.append(m); got += 1
        os.makedirs(root, exist_ok=True)
        with open(path + ".tmp", "wb") as f: pickle.dump(out, f)
        os.replace(path + ".tmp", path)
        return out


class Curriculum:
    needs_grid = False                            # (interface used by exp2.train.TrainCallback)
    def __init__(self, ctx, envs, model, rng, seed):
        self.ctx, self.cfg, self.NB = ctx, ctx.cfg, ctx.NB
        self.envs, self.model, self.rng, self.seed = envs, model, rng, seed
    def setup(self): pass
    def before_block(self, t): pass
    def after_block(self, t): return {}
    def on_rollout_end(self, buf, grid): pass
    def overhead(self): return {}


class Uniform(Curriculum):                        # U: every episode draws a bin uniformly, then a training level
    def setup(self):
        for e in self.envs: e.on_reset = lambda env: env.set_bin(self.rng.integers(self.NB))


class Frontier(Curriculum):
    """F: every episode draws its bin from  uniform_mix * uniform + (1 - uniform_mix) * frontier,
    where frontier is uniform over the bins whose smoothed held-out probe success is in [lo, hi]. If no bin is in
    the range, frontier is uniform over the bins closest to it. The probe is the held-out tprobe bank (never trained
    on), sampled actions with common random numbers (same noise every probe), every probe_every blocks."""
    def setup(self):
        self.probe_steps, self.probe_time, self.n_probes = 0, 0.0, 0
        self.s = self.probe(); self.raw = self.s.copy(); self.set_probs()
        for e in self.envs: e.on_reset = self.pick

    def probe(self):
        t0 = time.perf_counter()
        r = evaluate(self.ctx, self.model, self.ctx.banks["tprobe"], deterministic=False,
                     seed=self.cfg.eval_seed * 1000 + 7919 * self.seed, crn=True)
        self.probe_steps += int(r["steps"].sum()); self.probe_time += time.perf_counter() - t0; self.n_probes += 1
        return per_bin(r, range(self.NB))

    def frontier(self, s):
        lo, hi = self.cfg.frontier_lo, self.cfg.frontier_hi
        d = np.maximum.reduce([lo - s, np.zeros_like(s), s - hi])        # distance to [lo, hi], 0 inside
        f = (d <= d.min() + 1e-12).astype(float)
        return f / f.sum(), bool(d.min() == 0)

    def set_probs(self):
        f, self.in_range = self.frontier(self.s)
        m = self.cfg.uniform_mix
        self.probs = m / self.NB + (1 - m) * f; self.probs /= self.probs.sum()

    def pick(self, env): env.set_bin(int(self.rng.choice(self.NB, p=self.probs)))

    def after_block(self, t):
        if (t + 1) % self.cfg.probe_every == 0:
            self.raw = self.probe(); a = self.cfg.probe_ema
            self.s = (1 - a) * self.s + a * self.raw; self.set_probs()
        return dict(probs=self.probs.copy(), s=self.s.copy(), raw=self.raw.copy(), in_range=self.in_range)

    def overhead(self): return dict(probe_steps=self.probe_steps, probe_time=self.probe_time, n_probes=self.n_probes)


CURRICULA = dict(U=Uniform, F=Frontier)
