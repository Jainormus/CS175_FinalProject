"""Training loop with a 1M-step checkpoint, per-run caching, validation and final evaluation.
Every run saves two models: <run>_model_1M.zip (at the checkpoint) and <run>_model.zip (end of training)."""
import os, time, pickle
from dataclasses import asdict
import numpy as np
from tqdm import tqdm

from exp2.env import MazeEnv, per_bin
from exp2.train import TrainCallback
from .students import make_model, evaluate
from .curricula import CURRICULA


def validate(ctx, model, block):
    """Held-out validation (sampled is primary) and sampled success on the training-level probe subset."""
    cfg, B, NB = ctx.cfg, ctx.banks, ctx.NB
    rd = evaluate(ctx, model, B["val"], True); rs = evaluate(ctx, model, B["val"], False, seed=cfg.eval_seed)
    rt = evaluate(ctx, model, B["probe"], False, seed=cfg.eval_seed + 1)
    return dict(block=block, ppo_steps=block * cfg.steps_per_block, success=rd["success"].mean(),
                success_sampled=rs["success"].mean(), train_levels_sampled=rt["success"].mean(),
                per_bin=per_bin(rd, range(NB)), per_bin_sampled=per_bin(rs, range(NB)),
                per_bin_train_levels=per_bin(rt, range(NB)))


def final_eval(ctx, model):
    """Train levels, test and gen: one deterministic episode and n_sampled_eps sampled episodes per maze."""
    cfg, out = ctx.cfg, {}
    for split in ("train", "test", "gen"):
        out[split, "det"] = evaluate(ctx, model, ctx.banks[split], True)
        out[split, "samp_all"] = [evaluate(ctx, model, ctx.banks[split], False, seed=cfg.eval_seed + j) for j in range(cfg.n_sampled_eps)]
    return out


def run_dir(cfg): return f"{cfg.root}/runs/{cfg.hash()}"
def run_name(student, cur): return f"{student}-{cur}"
def run_path(student, cur, seed, cfg): return f"{run_dir(cfg)}/{run_name(student, cur)}_s{seed}.pkl"


def save_pickle(obj, path):
    with open(path + ".tmp", "wb") as f: pickle.dump(obj, f)
    os.replace(path + ".tmp", path)


def run(ctx, student, cur_name, seed, save=True, n_blocks=None):
    """One student x curriculum x seed. Skipped if saved. n_blocks overrides the budget (smoke tests, not saved)."""
    cfg = ctx.cfg; path = run_path(student, cur_name, seed, cfg)
    if n_blocks is not None: save = False
    if save and os.path.exists(path):
        with open(path, "rb") as f: return pickle.load(f)
    n_blocks = n_blocks or cfg.n_blocks; ckpt = cfg.checkpoint_block
    if save: os.makedirs(run_dir(cfg), exist_ok=True)
    envs = [MazeEnv(ctx, seed=10_000 * (seed + 1) + i, idx=i) for i in range(cfg.n_envs)]
    model = make_model(student, cfg, envs, seed)
    cur = CURRICULA[cur_name](ctx, envs, model, np.random.default_rng(seed + 777), seed)
    cb = TrainCallback(cur); t_start = time.time(); t_val = 0.0
    cur.setup()
    t0 = time.time(); val = [validate(ctx, model, 0)]; t_val += time.time() - t0
    blocks, at_ckpt = [], None
    for t in tqdm(range(n_blocks), desc=f"{run_name(student, cur_name)} s{seed}", mininterval=30):
        cur.before_block(t)
        model.learn(cfg.steps_per_block, reset_num_timesteps=False, callback=cb)
        blocks.append(dict(block=t + 1, **cur.after_block(t), **cb.pop(ctx.NB)))
        if (t + 1) % cfg.val_every == 0 or t + 1 in (n_blocks, ckpt):
            t0 = time.time(); val.append(validate(ctx, model, t + 1)); t_val += time.time() - t0
        if t + 1 == ckpt:                          # small-budget checkpoint: full evaluation + saved model
            at_ckpt = dict(block=ckpt, ppo_steps=model.num_timesteps, wall=time.time() - t_start,
                           final=final_eval(ctx, model), **cur.overhead())
            if save: model.save(path.replace(".pkl", "_model_1M.zip"))
    wall = time.time() - t_start
    res = dict(student=student, curriculum=cur_name, seed=seed, cfg=asdict(cfg), cfg_hash=cfg.hash(),
               ppo_steps=model.num_timesteps, wall=wall, val_time=t_val, val=val, blocks=blocks,
               final=final_eval(ctx, model), ckpt=at_ckpt, **cur.overhead())
    if save:
        model.save(path.replace(".pkl", "_model.zip"))
        save_pickle(res, path)
    return res


def load_runs(cfg):
    out = []
    for st in cfg.students:
        for c in cfg.curricula:
            for s in cfg.seeds:
                p = run_path(st, c, s, cfg)
                if os.path.exists(p):
                    with open(p, "rb") as f: out.append(pickle.load(f))
    return out
