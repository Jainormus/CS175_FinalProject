"""Export the small data files and models used by submission/project/project.ipynb.

Run from the repository root:  .venv/Scripts/python.exe submission/tools/export_demo_assets.py
Reads the full run pickles and models (kept on disk, not in git) and writes:
  project/data/exp{1,2}_mazes.json        test and unseen-size maze banks (walls as strings)
  project/data/exp{1,2}_val_curves.csv    sampled validation success over training, every run
  project/data/exp1_teacher_probs.csv     bin probabilities of teachers D and D3 (seed 0) per block
  project/data/exp{1,2}_summary.csv       mean and SD per arm (copied from the analysis outputs)
  project/data/reference_results.json     saved per-maze final results of the exported models
  project/models/*.zip                    policy weights only (SB3 ActorCriticPolicy.save, no optimizer state)
"""
import json, os, pickle, shutil, sys
import numpy as np, pandas as pd
from stable_baselines3 import PPO

OUT = "submission/project"
EXP1_RUNS, EXP2_RUNS = "results/runs/c39164a1", "exp2/results/runs/64cbde6a"
EXP1_BANKS, EXP2_BANKS = "results/banks_4c6f445d.pkl", "exp2/results/banks_2b69ce27.pkl"
MODELS = {  # exported name -> (run dir, run file stem)
    "exp1_uniform_s0": (EXP1_RUNS, "A_s0"),
    "exp1_teacher_s0": (EXP1_RUNS, "D_s0"),
    "exp1_teacherD3_s0": (EXP1_RUNS, "D3-efa970_s0"),
    "exp2_uniform_s0": (EXP2_RUNS, "A_s0"),
    "exp2_teacher_s0": (EXP2_RUNS, "D_s0"),
}
ARM_FROM_STEM = lambda stem: stem.split("_s")[0].split("-")[0]


def maze_json(m, horizon):
    return dict(n=int(m["n"]), p=float(m["p"]), bin=int(m["bin"]), start=list(map(int, m["start"])),
                goal=list(map(int, m["goal"])), bfs=int(m["bfs"]), horizon=int(horizon),
                walls=["".join("1" if x else "0" for x in row) for row in m["walls"]])


def export_mazes():
    b1 = pickle.load(open(EXP1_BANKS, "rb"))
    b2 = pickle.load(open(EXP2_BANKS, "rb"))
    e1 = dict(grid=11, visit_scale=16, sizes=[7, 9, 11], gen_sizes=[8, 10], ps=[0.1, 0.2, 0.3],
              test=[maze_json(m, 128) for m in b1["test"]], gen=[maze_json(m, 128) for m in b1["gen"]])
    e2 = dict(grid=21, visit_scale=16, sizes=[5, 7, 11, 15, 21], gen_sizes=[9, 13, 17], ps=[0.1, 0.2, 0.3],
              test=[maze_json(m, m["horizon"]) for m in b2["test"]], gen=[maze_json(m, m["horizon"]) for m in b2["gen"]])
    for name, d in (("exp1", e1), ("exp2", e2)):
        with open(f"{OUT}/data/{name}_mazes.json", "w") as f: json.dump(d, f, separators=(",", ":"))


def export_runs():
    rows1, rows2, ref = [], [], {}
    for d, rows in ((EXP1_RUNS, rows1), (EXP2_RUNS, rows2)):
        for fn in sorted(os.listdir(d)):
            if not fn.endswith(".pkl"): continue
            r = pickle.load(open(f"{d}/{fn}", "rb"))
            for v in r["val"]:
                rows.append(dict(arm=r["arm"], seed=r["seed"], ppo_steps=v["ppo_steps"], val_success=v["success_sampled"]))
    pd.DataFrame(rows1).to_csv(f"{OUT}/data/exp1_val_curves.csv", index=False)
    pd.DataFrame(rows2).to_csv(f"{OUT}/data/exp2_val_curves.csv", index=False)

    probs = []
    for stem in ("D_s0", "D3-efa970_s0"):
        r = pickle.load(open(f"{EXP1_RUNS}/{stem}.pkl", "rb"))
        for b in r["blocks"]:
            probs.append(dict(arm=ARM_FROM_STEM(stem), block=b["block"], **{f"bin{i}": float(x) for i, x in enumerate(b["probs"])}))
    pd.DataFrame(probs).round(4).to_csv(f"{OUT}/data/exp1_teacher_probs.csv", index=False)

    for name, (d, stem) in MODELS.items():
        r = pickle.load(open(f"{d}/{stem}.pkl", "rb"))
        ref[name] = {split: dict(det=r["final"][split, "det"]["success"].astype(int).tolist(),
                                 samp=np.mean([e["success"] for e in r["final"][split, "samp_all"]], 0).round(3).tolist())
                     for split in ("test", "gen")}
    with open(f"{OUT}/data/reference_results.json", "w") as f: json.dump(ref, f, separators=(",", ":"))

    shutil.copy("results/arm_summary.csv", f"{OUT}/data/exp1_summary.csv")
    shutil.copy("results/teacher_improvement_summary.csv", f"{OUT}/data/exp1_teacher_improvement_summary.csv")
    shutil.copy("exp2/results/arm_summary.csv", f"{OUT}/data/exp2_summary.csv")


def export_models():
    for name, (d, stem) in MODELS.items():
        model = PPO.load(f"{d}/{stem}_model.zip", device="cpu")
        model.policy.save(f"{OUT}/models/{name}.zip")


if __name__ == "__main__":
    os.makedirs(f"{OUT}/data", exist_ok=True); os.makedirs(f"{OUT}/models", exist_ok=True)
    export_mazes(); export_runs(); export_models()
    for sub in ("data", "models"):
        for fn in sorted(os.listdir(f"{OUT}/{sub}")):
            print(f"{sub}/{fn}: {os.path.getsize(f'{OUT}/{sub}/{fn}') / 1e6:.2f} MB")
    sys.exit(0)
