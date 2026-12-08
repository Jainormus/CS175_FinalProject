"""Tables and figures for experiment 2. Works on partial results (whatever runs exist)."""
import os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .config import ARM_NAMES, COLORS
from .env import per_bin
from .train import load_runs


def samp_success(res, split):
    """Per-maze sampled success, averaged over the sampled episodes."""
    return np.mean([e["success"] for e in res["final"][split, "samp_all"]], 0)


def efficiency(evals):
    e = np.concatenate([x["bfs"][x["success"]] / x["steps"][x["success"]] for x in evals])
    return float(e.mean()) if len(e) else np.nan


def val_frame(res, primary="sampled"):
    return pd.DataFrame([dict(arm=res["arm"], seed=res["seed"], block=v["block"], ppo_steps=v["ppo_steps"],
                              success=v["success"], success_sampled=v["success_sampled"],
                              train_levels=v["train_levels_sampled"],
                              primary=v["success_sampled"] if primary == "sampled" else v["success"]) for v in res["val"]])


def auc(res, primary="sampled"):
    v = val_frame(res, primary); return float(np.trapezoid(v.primary, v.ppo_steps) / v.ppo_steps.iloc[-1])


def wasted_share(res, hi=0.95, lo=0.02):
    """Share of PPO steps spent on bins that were already mastered (training-level success >= hi) or still unsolved
    (<= lo), judged by the most recent validation-time measurement on the training levels. Same rule for every arm."""
    val = res["val"]; k = 0; mastered = unsolved = total = 0.0
    for b in res["blocks"]:
        while k + 1 < len(val) and val[k + 1]["block"] < b["block"]: k += 1
        s = val[k]["per_bin_train_levels"]; steps = b["bin_steps"]
        mastered += steps[s >= hi].sum(); unsolved += steps[s <= lo].sum(); total += steps.sum()
    return mastered / total, unsolved / total


def run_row(r, ctx):
    f = r["final"]; m, u = wasted_share(r)
    return dict(arm=r["arm"], seed=r["seed"],
                test_samp=samp_success(r, "test").mean(), gen_samp=samp_success(r, "gen").mean(),
                train_samp=samp_success(r, "train").mean(),
                gap=samp_success(r, "train").mean() - samp_success(r, "test").mean(),
                test_det=f["test", "det"]["success"].mean(), gen_det=f["gen", "det"]["success"].mean(),
                eff_test=efficiency(f["test", "samp_all"]), val_auc=auc(r, ctx.cfg.primary),
                val_final=val_frame(r).primary.iloc[-1], steps_on_mastered=m, steps_on_unsolved=u,
                wall_min=r["wall"] / 60, probe_steps=r.get("probe_steps", 0))


def bin_rates(r, split, bins):
    return per_bin(dict(success=samp_success(r, split), bin=r["final"][split, "det"]["bin"]), bins)


def analyze(ctx, show=False):
    cfg, NB, names = ctx.cfg, ctx.NB, ctx.bins.names
    out = cfg.root; fig_dir = f"{out}/figures"; os.makedirs(fig_dir, exist_ok=True)
    R = load_runs(cfg)
    if not R: print("no finished runs"); return None
    df = pd.DataFrame([run_row(r, ctx) for r in R]); df.to_csv(f"{out}/runs_summary.csv", index=False)
    arms = [a for a in cfg.arms if a in set(df.arm)]
    g = df.drop(columns="seed").groupby("arm"); m, s = g.mean(), g.std().fillna(0)
    tab = (m.map("{:.3f}".format) + " ± " + s.map("{:.3f}".format)).assign(n_seeds=g.size()).reindex(arms)
    tab.to_csv(f"{out}/arm_summary.csv"); print(tab.rename(index=ARM_NAMES).to_string())

    # paired differences vs uniform (same env and init seeds across arms)
    if "A" in arms:
        pv = df.pivot(index="seed", columns="arm"); rows = []
        for a in arms:
            if a == "A": continue
            for met in ("test_samp", "gen_samp", "val_auc"):
                d = (pv[met][a] - pv[met]["A"]).dropna()
                rows.append(dict(arm=a, metric=met, mean=d.mean(), per_seed=d.round(3).tolist()))
        pd.DataFrame(rows).to_csv(f"{out}/paired_vs_uniform.csv", index=False)

    pb = pd.DataFrame([dict(arm=r["arm"], seed=r["seed"], **dict(zip(names[:NB], bin_rates(r, "test", range(NB)))),
                            **dict(zip(names[NB:], bin_rates(r, "gen", range(NB, len(names)))))) for r in R])
    pb.to_csv(f"{out}/per_bin_success.csv", index=False)

    # figure 1: validation curves (held-out) and training-level curves
    V = pd.concat([val_frame(r) for r in R])
    fig, axs = plt.subplots(1, 3, figsize=(19, 4))
    for col, ax, title in [("primary", axs[0], "1a. Held-out validation success"), ("train_levels", axs[1], "1b. Success on training levels")]:
        for a in arms:
            gg = V[V.arm == a].groupby("ppo_steps")[col]; mm, ss = gg.mean(), gg.std().fillna(0)
            ax.plot(mm.index, mm, color=COLORS[a], label=ARM_NAMES[a]); ax.fill_between(mm.index, mm - ss, mm + ss, color=COLORS[a], alpha=0.2)
        ax.set(xlabel="PPO steps", ylabel="success (sampled)", title=title, ylim=(0, 1)); ax.legend(fontsize=8)
    x = np.arange(len(arms)); wbar = 0.27
    for k, (col, lab) in enumerate([("train_samp", "train levels"), ("test_samp", "test"), ("gen_samp", "gen (unseen sizes)")]):
        gg = df.groupby("arm")[col]
        axs[2].bar(x + (k - 1) * wbar, gg.mean()[arms], wbar, yerr=gg.std().fillna(0)[arms], capsize=3, label=lab, alpha=[0.45, 1, 0.7][k],
                   color=[COLORS[a] for a in arms])
    axs[2].set(xticks=x, xticklabels=[ARM_NAMES[a] for a in arms], ylabel="success (sampled)", title="2. Final success", ylim=(0, 1)); axs[2].legend(fontsize=8)
    plt.tight_layout(); fig.savefig(f"{fig_dir}/1_2_curves_and_final.png", dpi=150); plt.show() if show else plt.close(fig)

    # figure 2: success by size, and where the steps went
    sizes = sorted(cfg.sizes + cfg.gen_sizes)
    fig, axs = plt.subplots(1, 2, figsize=(14, 4))
    for a in arms:
        P = []
        for r in [r for r in R if r["arm"] == a]:
            succ = np.concatenate([samp_success(r, sp) for sp in ("test", "gen")])
            bins = np.concatenate([r["final"][sp, "det"]["bin"] for sp in ("test", "gen")])
            n_of = np.array([ctx.bins.all[b][0] for b in bins]); P.append([succ[n_of == n].mean() for n in sizes])
        P = np.array(P)
        axs[0].errorbar(sizes, P.mean(0), yerr=P.std(0, ddof=1) if len(P) > 1 else None, marker="o", capsize=3, color=COLORS[a], label=ARM_NAMES[a])
    for n in cfg.gen_sizes: axs[0].axvspan(n - 0.4, n + 0.4, color="k", alpha=0.07)
    axs[0].set(xticks=sizes, xlabel="maze size (shaded = unseen)", ylabel="success (sampled)", title="3. Success by maze size", ylim=(0, 1)); axs[0].legend(fontsize=8)
    for k, (col, lab) in enumerate([("steps_on_mastered", "on mastered bins"), ("steps_on_unsolved", "on unsolved bins")]):
        gg = df.groupby("arm")[col]
        axs[1].bar(x + (k - 0.5) * 0.4, gg.mean()[arms], 0.4, yerr=gg.std().fillna(0)[arms], capsize=3, label=lab,
                   color=[COLORS[a] for a in arms], alpha=1.0 if k == 0 else 0.5, hatch=None if k == 0 else "//")
    axs[1].set(xticks=x, xticklabels=[ARM_NAMES[a] for a in arms], ylabel="share of PPO steps", title="4. Steps spent on mastered / unsolved bins"); axs[1].legend(fontsize=8)
    plt.tight_layout(); fig.savefig(f"{fig_dir}/3_4_size_and_waste.png", dpi=150); plt.show() if show else plt.close(fig)

    # figure 3: bin share of training steps over time, per arm (mean over seeds)
    fig, axs = plt.subplots(1, len(arms), figsize=(4.2 * len(arms), 4), squeeze=False)
    for ax, a in zip(axs[0], arms):
        P = np.mean([np.stack([b["bin_steps"] / max(b["bin_steps"].sum(), 1) for b in r["blocks"]]) for r in R if r["arm"] == a], 0)
        k = 10; P = P[: len(P) // k * k].reshape(-1, k, NB).mean(1)          # 10-block averages
        im = ax.imshow(P.T, aspect="auto", cmap="viridis", interpolation="nearest", vmin=0, extent=(0, len(P) * k, NB - 0.5, -0.5))
        ax.set(yticks=range(NB), yticklabels=names[:NB] if a == arms[0] else [], xlabel="block", title=ARM_NAMES[a])
    fig.colorbar(im, ax=axs[0].tolist(), shrink=0.8, label="share of PPO steps")
    fig.suptitle("5. Where each curriculum spends its PPO steps"); fig.savefig(f"{fig_dir}/5_step_share.png", dpi=150, bbox_inches="tight")
    plt.show() if show else plt.close(fig)
    return df
