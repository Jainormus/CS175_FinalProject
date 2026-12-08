"""The six arms. Logic is the experiment 1 code, generalized to any number of bins and to a finite level set.
A curriculum acts through env.set_bin (random training level of that bin), env.set_maze (a specific level) and the
per-episode env.on_reset hook."""
import time
import numpy as np, torch

from .env import evaluate, per_bin


class Curriculum:
    needs_grid = False
    v = {}                                        # teacher-variant options (empty = spec teacher)

    def __init__(self, ctx, envs, model, rng, seed):
        self.ctx, self.cfg, self.NB = ctx, ctx.cfg, ctx.NB
        self.envs, self.model, self.rng, self.seed = envs, model, rng, seed
    def setup(self): pass
    def before_block(self, t): pass
    def after_block(self, t): return {}
    def on_rollout_end(self, buf, grid): pass
    def overhead(self): return {}
    def restart_episodes(self):
        """Fresh episodes in every env so the whole block uses the newly assigned bins."""
        self.model._last_obs = self.model.env.reset()
        self.model._last_episode_starts = np.ones(self.cfg.n_envs, bool)


class Uniform(Curriculum):                        # A: uniform over bins, then uniform over that bin's levels
    def setup(self):
        for e in self.envs: e.on_reset = lambda env: env.set_bin(self.rng.integers(self.NB))


class Fixed(Curriculum):                          # B: bins in order of size then p
    def stage(self, t): return min(t // self.cfg.fixed_blocks_per_stage, self.NB - 1)
    def before_block(self, t):
        for e in self.envs: e.set_bin(self.stage(t))
        if t > 0 and self.stage(t) != self.stage(t - 1): self.restart_episodes()
    def after_block(self, t): return dict(stage=self.stage(t))


class Replay(Curriculum):                         # C: PLR-inspired, over the finite training levels
    needs_grid = True
    def setup(self):
        self.buf, self.c, self.time = {}, 0, 0.0  # hash -> dict(maze, score, last)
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
            env.set_bin(self.rng.integers(self.NB)); env.tag = dict(replay=False, c=self.c)
        self.time += time.perf_counter() - t0
    def on_rollout_end(self, buf, grid):
        t0 = time.perf_counter(); adv = np.abs(buf.advantages); eps = {}
        for (i, j), ep in np.ndenumerate(grid): eps.setdefault(ep["uid"], (ep, []))[1].append(adv[i, j])
        for ep, a in sorted(eps.values(), key=lambda x: x[0]["c"]):     # latest episode per level wins
            h = ep["maze"]["hash"]
            if h in self.buf: self.buf[h]["score"] = float(np.mean(a))
            else: self.buf[h] = dict(maze=ep["maze"], score=float(np.mean(a)), last=ep["c"])
        if len(self.buf) > self.cfg.replay_buffer_size:
            for k in sorted(self.buf, key=lambda k: self.buf[k]["score"])[:len(self.buf) - self.cfg.replay_buffer_size]:
                del self.buf[k]
        self.time += time.perf_counter() - t0
    def after_block(self, t):
        return dict(buffer=len(self.buf), mean_score=float(np.mean([v["score"] for v in self.buf.values()])) if self.buf else np.nan)
    def overhead(self): return dict(replay_time=self.time)


class ProbeTeacher(Curriculum):                   # shared by D, E and D3; probes a subset of the training levels
    def setup(self):
        self.probe_steps, self.probe_time = 0, 0.0
        self.s = self.probe(0); self.progress = np.zeros(self.NB); self.hist = [self.s]
    def probe(self, t):
        t0 = time.perf_counter(); crn = self.v.get("crn", False)
        seed = self.cfg.eval_seed * 1000 + (0 if crn else t) + 7919 * self.seed
        r = evaluate(self.ctx, self.model, self.ctx.banks["probe"], deterministic=False, seed=seed, crn=crn)
        self._last_steps = int(r["steps"].sum())
        self.probe_steps += self._last_steps; self.probe_time += time.perf_counter() - t0
        return per_bin(r, range(self.NB))
    def before_block(self, t):
        self.probs = self.policy_probs(t); self.probs = self.probs / self.probs.sum()
        if self.v.get("per_episode"):
            self.ep_bins = []
            for e in self.envs: e.on_reset = self._pick_bin
            if t == 0: self.bins = np.array([], int)
            return
        self.bins = self.rng.choice(self.NB, self.cfg.n_envs, p=self.probs)
        for e, b in zip(self.envs, self.bins): e.set_bin(b)
        if t > 0: self.restart_episodes()
    def _pick_bin(self, env):
        b = int(self.rng.choice(self.NB, p=self.probs)); self.ep_bins.append(b); env.set_bin(b)
    def measured_progress(self, s_before, s_after):
        W = self.v.get("progress_window", 0)
        if not W or len(self.hist) < 3: return s_after - s_before
        H = np.array(self.hist[-W:]); x = np.arange(len(H)) - (len(H) - 1) / 2
        return (x[:, None] * (H - H.mean(0))).sum(0) / (x ** 2).sum() * (len(H) - 1)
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


class BanditTeacher(ProbeTeacher):                # D (and D3 with options): linear softmax bandit + REINFORCE
    def setup(self):
        self.w = torch.zeros(4, requires_grad=True); self.bias = torch.zeros(self.NB, requires_grad=True)
        wd = self.v.get("weight_decay", 0.0)
        self.opt = (torch.optim.AdamW([self.w, self.bias], lr=self.cfg.teacher_lr, weight_decay=wd) if wd
                    else torch.optim.Adam([self.w, self.bias], lr=self.cfg.teacher_lr))
        self.baseline, self.adv_sq, self.eps = 0.0, None, self.v.get("eps", self.cfg.teacher_eps)
        super().setup()
    def _probs(self, phi):
        return (1 - self.eps) * torch.softmax(phi @ self.w + self.bias, 0) + self.eps / self.NB
    def policy_probs(self, t):
        f = t / self.cfg.n_blocks
        s, pr = torch.tensor(self.s, dtype=torch.float32), torch.tensor(self.progress, dtype=torch.float32)
        self.phi = torch.stack([s, pr, f * s, f * pr], 1)
        with torch.no_grad(): return self._probs(self.phi).numpy().astype(np.float64)
    def update(self, r):
        if len(self.bins) == 0: return
        rb = r[self.bins]; a = rb - self.baseline
        if self.v.get("adv_norm"):
            m2 = float(np.mean(a ** 2)); self.adv_sq = m2 if self.adv_sq is None else 0.9 * self.adv_sq + 0.1 * m2
            a = a / (np.sqrt(self.adv_sq) + 1e-8)
        adv = torch.tensor(a, dtype=torch.float32); p = self._probs(self.phi)
        loss = -(torch.log(p[torch.as_tensor(self.bins)]) * adv).mean()
        if self.v.get("ent_bonus"): loss = loss + self.v["ent_bonus"] * (p * torch.log(p)).sum()
        self.opt.zero_grad(); loss.backward(); self.opt.step()
        self.baseline = self.cfg.baseline_decay * self.baseline + (1 - self.cfg.baseline_decay) * float(rb.mean())
    def extra_log(self): return dict(w=self.w.detach().numpy().copy(), bias=self.bias.detach().numpy().copy(), baseline=self.baseline)


class TSCLTeacher(ProbeTeacher):                  # E: per-bin running average of r
    def setup(self): self.avg = np.zeros(self.NB); super().setup()
    def policy_probs(self, t):
        z = self.avg / self.cfg.tscl_temp; e = np.exp(z - z.max())
        return (1 - self.cfg.teacher_eps) * e / e.sum() + self.cfg.teacher_eps / self.NB
    def update(self, r):
        upd = np.arange(self.NB) if self.cfg.tscl_update_all else np.unique(self.bins)
        self.avg[upd] = (1 - self.cfg.tscl_alpha) * self.avg[upd] + self.cfg.tscl_alpha * r[upd]
    def extra_log(self): return dict(avg=self.avg.copy())


ARMS = dict(A=Uniform, B=Fixed, C=Replay, D=BanditTeacher, E=TSCLTeacher)


def make_curriculum(arm, ctx, envs, model, rng, seed):
    if arm in ctx.cfg.teacher_variants:
        cur = BanditTeacher(ctx, envs, model, rng, seed); cur.v = ctx.cfg.teacher_variants[arm]; return cur
    return ARMS[arm](ctx, envs, model, rng, seed)
