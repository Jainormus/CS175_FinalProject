"""Training loop, per-run caching and final evaluation."""
import os, time, json, pickle, hashlib
from dataclasses import asdict
import numpy as np, torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.callbacks import BaseCallback
from tqdm import tqdm

from .env import MazeEnv, evaluate, per_bin
from .curricula import make_curriculum


class TrainCallback(BaseCallback):
    """Records training episodes and, for the replay arm, which episode produced each rollout transition."""
    def __init__(self, cur):
        super().__init__(); self.cur, self.eps = cur, []
    def _on_rollout_start(self):
        if self.cur.needs_grid: self.grid = np.empty((self.cur.cfg.n_steps, self.cur.cfg.n_envs), object)
    def _on_step(self):
        pos = self.model.rollout_buffer.pos
        for i, (info, d) in enumerate(zip(self.locals["infos"], self.locals["dones"])):
            if self.cur.needs_grid: self.grid[pos, i] = info["ep"]
            if d: self.eps.append((info["ep"]["maze"]["bin"], info["success"], info["steps"], info["ep"].get("replay", False)))
        return True
    def _on_rollout_end(self):
        self.cur.on_rollout_end(self.model.rollout_buffer, self.grid if self.cur.needs_grid else None)
    def pop(self, NB):
        e = np.array(self.eps, dtype=float).reshape(-1, 4); self.eps = []
        b = e[:, 0].astype(int)
        return dict(train_eps=len(e), train_success=e[:, 1].mean() if len(e) else np.nan,
                    train_len=e[:, 2].mean() if len(e) else np.nan, replay_frac=e[:, 3].mean() if len(e) else np.nan,
                    bin_counts=np.bincount(b, minlength=NB), bin_succ=np.bincount(b, weights=e[:, 1], minlength=NB),
                    bin_steps=np.bincount(b, weights=e[:, 2], minlength=NB))


def make_model(cfg, envs, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    if cfg.torch_threads: torch.set_num_threads(cfg.torch_threads)
    return PPO("MlpPolicy", DummyVecEnv([lambda e=e: e for e in envs]), n_steps=cfg.n_steps, batch_size=cfg.batch_size,
               n_epochs=cfg.n_epochs, learning_rate=cfg.lr, gamma=cfg.gamma, gae_lambda=cfg.gae_lambda,
               clip_range=cfg.clip_range, ent_coef=cfg.ent_coef, seed=seed, device=cfg.device, verbose=0,
               policy_kwargs=dict(net_arch=dict(pi=list(cfg.net_arch), vf=list(cfg.net_arch))))


def validate(ctx, model, block):
    """Held-out validation (sampled is primary) plus sampled success on the probe subset of the training levels,
    so the generalization gap (train levels vs held-out) can be tracked over training."""
    cfg, B, NB = ctx.cfg, ctx.banks, ctx.NB
    rd = evaluate(ctx, model, B["val"], True); rs = evaluate(ctx, model, B["val"], False, seed=cfg.eval_seed)
    rt = evaluate(ctx, model, B["probe"], False, seed=cfg.eval_seed + 1)
    return dict(block=block, ppo_steps=block * cfg.steps_per_block, success=rd["success"].mean(),
                success_sampled=rs["success"].mean(), train_levels_sampled=rt["success"].mean(),
                per_bin=per_bin(rd, range(NB)), per_bin_sampled=per_bin(rs, range(NB)),
                per_bin_train_levels=per_bin(rt, range(NB)))


def final_eval(ctx, model):
    """Deterministic: one episode per maze. Sampled: n_sampled_eps episodes per maze with fixed seeds.
    'train' is all training levels, so the generalization gap can be measured."""
    cfg, out = ctx.cfg, {}
    for split in ("train", "test", "gen"):
        out[split, "det"] = evaluate(ctx, model, ctx.banks[split], True)
        out[split, "samp_all"] = [evaluate(ctx, model, ctx.banks[split], False, seed=cfg.eval_seed + j) for j in range(cfg.n_sampled_eps)]
    return out


def run_dir(cfg): return f"{cfg.root}/runs/{cfg.hash()}"


def arm_file(arm, cfg):
    if arm not in cfg.teacher_variants: return arm
    return f"{arm}-{hashlib.sha1(json.dumps(cfg.teacher_variants[arm], sort_keys=True).encode()).hexdigest()[:6]}"


def run_path(arm, seed, cfg): return f"{run_dir(cfg)}/{arm_file(arm, cfg)}_s{seed}.pkl"


def run(ctx, arm, seed, save=True, n_blocks=None):
    """Train one arm with one seed. Saved as soon as it finishes; skipped if the file already exists.
    n_blocks overrides the budget for smoke tests (and then nothing is saved)."""
    cfg = ctx.cfg; path = run_path(arm, seed, cfg)
    if n_blocks is not None: save = False
    if save and os.path.exists(path):
        with open(path, "rb") as f: return pickle.load(f)
    n_blocks = n_blocks or cfg.n_blocks
    envs = [MazeEnv(ctx, seed=10_000 * (seed + 1) + i, idx=i) for i in range(cfg.n_envs)]
    model = make_model(cfg, envs, seed)
    cur = make_curriculum(arm, ctx, envs, model, np.random.default_rng(seed + 777), seed)
    cb = TrainCallback(cur); t_start = time.time(); t_val = 0.0
    cur.setup()
    t0 = time.time(); val = [validate(ctx, model, 0)]; t_val += time.time() - t0
    blocks = []
    for t in tqdm(range(n_blocks), desc=f"{arm} s{seed}", mininterval=30):
        cur.before_block(t)
        model.learn(cfg.steps_per_block, reset_num_timesteps=False, callback=cb)
        blocks.append(dict(block=t + 1, **cur.after_block(t), **cb.pop(ctx.NB)))
        if (t + 1) % cfg.val_every == 0 or t + 1 == n_blocks:
            t0 = time.time(); val.append(validate(ctx, model, t + 1)); t_val += time.time() - t0
    wall = time.time() - t_start
    res = dict(arm=arm, seed=seed, cfg=asdict(cfg), cfg_hash=cfg.hash(), ppo_steps=model.num_timesteps,
               wall=wall, val_time=t_val, val=val, blocks=blocks, final=final_eval(ctx, model), **cur.overhead())
    if save:
        os.makedirs(run_dir(cfg), exist_ok=True)
        model.save(path.replace(".pkl", "_model.zip"))
        with open(path + ".tmp", "wb") as f: pickle.dump(res, f)
        os.replace(path + ".tmp", path)
    return res


def load_runs(cfg, arms=None, seeds=None):
    out = []
    for a in arms or cfg.arms:
        for s in seeds or cfg.seeds:
            p = run_path(a, s, cfg)
            if os.path.exists(p):
                with open(p, "rb") as f: out.append(pickle.load(f))
    return out
