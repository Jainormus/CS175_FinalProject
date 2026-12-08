"""Command-line entry point for experiment 3. Run from the project root (or the unzipped Colab bundle):

    python -m exp3.run_experiment tests                     # correctness checks, no training
    python -m exp3.run_experiment bench                     # s/block per student on cpu and cuda (3 blocks each)
    python -m exp3.run_experiment smoke                     # 3 blocks of every student x curriculum, nothing saved
    python -m exp3.run_experiment full                      # every student x curriculum x seed, skips finished runs
    python -m exp3.run_experiment full --students lstm --seeds 1 --threads 2 --no-analyze   # one local worker
    python -m exp3.run_experiment plan --num-shards 6       # how the 18 runs split over 6 machines
    python -m exp3.run_experiment full --shard 2 --num-shards 6 --device cuda --root /content/drive/MyDrive/cs175/exp3/results --no-analyze
    python -m exp3.run_experiment analyze                   # tables and figures from whatever runs exist

Options: --students mlp cnn lstm, --curricula U F, --seeds 0 1 2, --threads N, --device cpu|cuda,
--root DIR (where runs are saved), --bank-root DIR (where maze banks are cached), --runs NAME ... (explicit jobs,
for example lstm-F_s0 cnn-U_s2).
Each finished run is saved to <root>/runs/<config hash>/ with both models (1M checkpoint and final).
"""
import argparse, json, os, time
from dataclasses import asdict, replace

from .config import Config


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["tests", "bench", "smoke", "plan", "full", "analyze"])
    ap.add_argument("--students", nargs="*"); ap.add_argument("--curricula", nargs="*")
    ap.add_argument("--seeds", nargs="*", type=int); ap.add_argument("--threads", type=int)
    ap.add_argument("--device", choices=["cpu", "cuda"]); ap.add_argument("--no-analyze", action="store_true")
    ap.add_argument("--root"); ap.add_argument("--bank-root")
    ap.add_argument("--shard", type=int); ap.add_argument("--num-shards", type=int); ap.add_argument("--runs", nargs="*")
    a = ap.parse_args()
    cfg = Config()
    if a.students: cfg = replace(cfg, students=tuple(a.students))
    if a.curricula: cfg = replace(cfg, curricula=tuple(a.curricula))
    if a.seeds: cfg = replace(cfg, seeds=tuple(a.seeds))
    if a.threads: cfg = replace(cfg, torch_threads=a.threads)
    if a.device: cfg = replace(cfg, device=a.device, student_device=())
    if a.root: cfg = replace(cfg, root=a.root)
    if a.bank_root: cfg = replace(cfg, bank_root=a.bank_root)

    from .jobs import all_jobs, plan, print_plan, parse_job, job_name
    from .train import run_path
    if a.stage == "plan":
        print_plan(cfg, a.num_shards or 1, done=lambda j: os.path.exists(run_path(*j, cfg))); return

    from .curricula import Context
    ctx = Context(cfg)
    print(f"config hash {cfg.hash()} | bank fingerprint {ctx.fingerprint()} | {ctx.NB} bins | checkpoint block "
          f"{cfg.checkpoint_block} | banks:", {k: len(v) for k, v in ctx.banks.items() if k != "train_by_bin"})

    if a.stage == "tests":
        from .tests import run_tests; run_tests(ctx); return
    from .train import run
    if a.stage == "bench":
        import torch
        out = {}
        for dev in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            c = Context.__new__(Context); c.__dict__.update(ctx.__dict__); c.cfg = replace(cfg, device=dev, student_device=())
            for st in cfg.students:
                t0 = time.time(); run(c, st, "U", 0, n_blocks=3)
                out[f"{st}/{dev}"] = round((time.time() - t0) / 3, 2)
                print(st, dev, out[f"{st}/{dev}"], "s/block (includes one validation and the final evaluation)")
        with open(f"{cfg.root}/bench.json", "w") as f: json.dump(out, f, indent=1)
        return
    if a.stage == "smoke":
        for st in cfg.students:
            for c in cfg.curricula:
                r = run(ctx, st, c, 0, n_blocks=3)
                print(f"{st}-{c} ok | train eps {sum(b['train_eps'] for b in r['blocks'])} | val {r['val'][-1]['success_sampled']:.3f}")
        return
    if a.stage == "full":
        if a.runs: jobs = [parse_job(n) for n in a.runs]
        elif a.shard is not None: jobs = plan(cfg, a.num_shards)[0][a.shard]
        else: jobs = all_jobs(cfg)
        print("jobs:", [job_name(j) for j in jobs]); print(json.dumps(asdict(cfg), default=str))
        for j in jobs:
            t0 = time.time(); run(ctx, *j)
            print(f"finished {job_name(j)} in {(time.time() - t0) / 60:.1f} min", flush=True)
        if a.no_analyze: return
    from .analysis import analyze
    analyze(ctx)


if __name__ == "__main__":
    main()
