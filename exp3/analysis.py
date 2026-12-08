"""Tables and figures for experiment 3. Works on partial results."""
import os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .config import STUDENT_NAMES, CURRICULUM_NAMES, COLORS, STYLES
from .train import load_runs


def samp_success(final, split):
    return np.mean([e["success"] for e in final[split, "samp_all"]], 0)


def val_frame(r):
    return pd.DataFrame([dict(student=r["student"], curriculum=r["curriculum"], seed=r["seed"], block=v["block"],
                              ppo_steps=v["ppo_steps"], val=v["success_sampled"], val_det=v["success"],
                              train_levels=v["train_levels_sampled"]) for v in r["val"]])


def auc_upto(r, block):
    v = val_frame(r); v = v[v.block <= block]
    return float(np.trapezoid(v.val, v.ppo_steps) / v.ppo_steps.iloc[-1])


def rows_for(r):
    """One row per checkpoint (1M and full)."""
    out = []
    for budget, f, probe in [("1M", r["ckpt"]["final"] if r.get("ckpt") else None, (r.get("ckpt") or {}).get("probe_steps", 0)),
                             ("full", r["final"], r.get("probe_steps", 0))]:
        if f is None: continue
        blk = r["ckpt"]["block"] if budget == "1M" else r["blocks"][-1]["block"]
        tr, te, ge = samp_success(f, "train").mean(), samp_success(f, "test").mean(), samp_success(f, "gen").mean()
        out.append(dict(student=r["student"], curriculum=r["curriculum"], seed=r["seed"], budget=budget,
                        test_samp=te, gen_samp=ge, train_samp=tr, gap=tr - te,
                        test_det=f["test", "det"]["success"].mean(), gen_det=f["gen", "det"]["success"].mean(),
                        val_auc=auc_upto(r, blk), probe_steps=probe, wall_min=r["wall"] / 60))
    return out


def analyze(ctx, show=False):
    cfg, NB, names = ctx.cfg, ctx.NB, ctx.bins.names
    out = cfg.root; fig_dir = f"{out}/figures"; os.makedirs(fig_dir, exist_ok=True)
    R = load_runs(cfg)
    if not R: print("no finished runs"); return None
    df = pd.DataFrame([row for r in R for row in rows_for(r)]); df.to_csv(f"{out}/runs_summary.csv", index=False)
    keys = ["budget", "student", "curriculum"]
    g = df.drop(columns="seed").groupby(keys); m, s = g.mean(), g.std().fillna(0)
    tab = (m.map("{:.3f}".format) + " ± " + s.map("{:.3f}".format)).assign(n_seeds=g.size())
    tab.to_csv(f"{out}/summary.csv"); print(tab.to_string())

    # primary comparison: frontier minus uniform, per student and budget, paired by seed
    rows = []
    for (b, st), d in df.groupby(["budget", "student"]):
        pv = d.pivot(index="seed", columns="curriculum")
        if "U" not in pv["test_samp"] or "F" not in pv["test_samp"]: continue
        for met in ("test_samp", "gen_samp", "val_auc", "gap"):
            diff = (pv[met]["F"] - pv[met]["U"]).dropna()
            rows.append(dict(budget=b, student=st, metric=met, mean=diff.mean(), n=len(diff),
                             n_positive=int((diff > 0).sum()), per_seed=diff.round(3).tolist()))
    paired = pd.DataFrame(rows); paired.to_csv(f"{out}/paired_F_minus_U.csv", index=False)
    if len(paired): print(paired.to_string(index=False))

    students = [st for st in cfg.students if st in set(df.student)]
    # figure 1: validation curves per student, U vs F, with the 1M checkpoint marked
    V = pd.concat([val_frame(r) for r in R])
    fig, axs = plt.subplots(1, len(students), figsize=(6 * len(students), 4), squeeze=False)
    for ax, st in zip(axs[0], students):
        for c in cfg.curricula:
            gg = V[(V.student == st) & (V.curriculum == c)].groupby("ppo_steps").val
            if not len(gg): continue
            mm, ss = gg.mean(), gg.std().fillna(0)
            ax.plot(mm.index, mm, color=COLORS[c], label=CURRICULUM_NAMES[c]); ax.fill_between(mm.index, mm - ss, mm + ss, color=COLORS[c], alpha=0.2)
        ax.axvline(cfg.checkpoint_block * cfg.steps_per_block, color="k", ls=":", lw=1)
        ax.set(xlabel="PPO steps (dotted = 1M checkpoint)", ylabel="held-out val success (sampled)", title=f"1. {STUDENT_NAMES[st]} student", ylim=(0, 1)); ax.legend()
    plt.tight_layout(); fig.savefig(f"{fig_dir}/1_val_curves.png", dpi=150); plt.show() if show else plt.close(fig)

    # figure 2: test success at 1M and full, every student x curriculum
    fig, axs = plt.subplots(1, 2, figsize=(14, 4))
    for ax, b in zip(axs, ("1M", "full")):
        d = df[df.budget == b]; x = np.arange(len(students))
        for k, c in enumerate(cfg.curricula):
            gg = d[d.curriculum == c].groupby("student").test_samp
            mean = gg.mean().reindex(students); sd = gg.std().reindex(students).fillna(0)
            ax.bar(x + (k - 0.5) * 0.38, mean, 0.38, yerr=sd, capsize=3, color=COLORS[c], label=CURRICULUM_NAMES[c])
            for i, st in enumerate(students):
                pts = d[(d.curriculum == c) & (d.student == st)].test_samp
                ax.scatter(np.full(len(pts), x[i] + (k - 0.5) * 0.38), pts, color="k", s=8, zorder=3)
        ax.set(xticks=x, xticklabels=[STUDENT_NAMES[s_] for s_ in students], ylabel="test success (sampled)",
               title=f"2. Test success at {'1M steps' if b == '1M' else 'the full budget (8M)'}", ylim=(0, 1)); ax.legend()
    plt.tight_layout(); fig.savefig(f"{fig_dir}/2_test_1M_vs_full.png", dpi=150); plt.show() if show else plt.close(fig)

    # figure 3: success by maze size at the full budget
    sizes = sorted(cfg.sizes + cfg.gen_sizes)
    fig, ax = plt.subplots(figsize=(8, 4))
    for st in students:
        for c in cfg.curricula:
            P = []
            for r in [r for r in R if r["student"] == st and r["curriculum"] == c]:
                succ = np.concatenate([samp_success(r["final"], sp) for sp in ("test", "gen")])
                bins = np.concatenate([r["final"][sp, "det"]["bin"] for sp in ("test", "gen")])
                n_of = np.array([ctx.bins.all[b][0] for b in bins]); P.append([succ[n_of == n].mean() for n in sizes])
            if P:
                ax.plot(sizes, np.mean(P, 0), ls=STYLES[st], marker="o", color=COLORS[c], label=f"{STUDENT_NAMES[st]} {CURRICULUM_NAMES[c]}")
    for n in cfg.gen_sizes: ax.axvspan(n - 0.4, n + 0.4, color="k", alpha=0.07)
    ax.set(xticks=sizes, xlabel="maze size (shaded = unseen)", ylabel="success (sampled)", title="3. Success by size, full budget", ylim=(0, 1)); ax.legend(fontsize=7)
    plt.tight_layout(); fig.savefig(f"{fig_dir}/3_size.png", dpi=150); plt.show() if show else plt.close(fig)

    # figure 4: frontier teacher bin probabilities over training (mean over seeds), per student
    tst = [st for st in students if any(r["curriculum"] == "F" and r["student"] == st for r in R)]
    if tst:
        fig, axs = plt.subplots(1, len(tst), figsize=(6 * len(tst), 4), squeeze=False)
        for ax, st in zip(axs[0], tst):
            P = np.mean([np.stack([b["probs"] for b in r["blocks"]]) for r in R if r["curriculum"] == "F" and r["student"] == st], 0)
            im = ax.imshow(P.T, aspect="auto", cmap="viridis", interpolation="nearest", vmin=0)
            ax.set(yticks=range(NB), yticklabels=names[:NB], xlabel="block", title=f"4. Frontier probs, {STUDENT_NAMES[st]}"); plt.colorbar(im, ax=ax)
        plt.tight_layout(); fig.savefig(f"{fig_dir}/4_frontier_probs.png", dpi=150); plt.show() if show else plt.close(fig)
    return df
