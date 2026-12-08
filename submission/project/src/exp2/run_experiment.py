"""Command-line entry point for experiment 2. Run from the project root with the venv python:

    python -m exp2.run_experiment tests              # correctness checks, no training (about a minute)
    python -m exp2.run_experiment smoke              # 3 blocks of every arm, nothing saved
    python -m exp2.run_experiment pilot              # arm A, seed 0, full budget, prints the sanity range check
    python -m exp2.run_experiment full               # every arm x seed (skips finished runs)
    python -m exp2.run_experiment full --arms D E --seeds 0
    python -m exp2.run_experiment analyze            # tables and figures from whatever runs exist
    python -m exp2.run_experiment full --seeds 1 --threads 2 --no-analyze   # one parallel worker per seed

Each finished run is saved to exp2/results/runs/<config hash>/ and skipped on the next call, so an interrupted
`full` loses at most the run in progress.
"""
import argparse, json
from dataclasses import asdict, replace

from .config import Config, ARM_NAMES


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["tests", "smoke", "pilot", "full", "analyze"])
    ap.add_argument("--arms", nargs="*"); ap.add_argument("--seeds", nargs="*", type=int)
    ap.add_argument("--threads", type=int, help="torch threads per process (not part of the config hash)")
    ap.add_argument("--no-analyze", action="store_true", help="skip the analysis after `full` (for parallel workers)")
    a = ap.parse_args()
    cfg = Config()
    if a.arms: cfg = replace(cfg, arms=tuple(a.arms))
    if a.seeds is not None and len(a.seeds): cfg = replace(cfg, seeds=tuple(a.seeds))
    if a.threads: cfg = replace(cfg, torch_threads=a.threads)

    from .env import Context
    ctx = Context(cfg)
    print(f"config hash {cfg.hash()} | {ctx.NB} training bins | banks:",
          {k: len(v) for k, v in ctx.banks.items() if k != "train_by_bin"})

    if a.stage == "tests":
        from .tests import run_tests; run_tests(ctx); return
    from .train import run
    if a.stage == "smoke":
        for arm in cfg.arms:
            r = run(ctx, arm, 0, n_blocks=3)
            print(f"{arm} ok | train eps {sum(b['train_eps'] for b in r['blocks'])} | val {r['val'][-1]['success_sampled']:.3f}")
        return
    if a.stage == "pilot":
        from .analysis import val_frame, auc
        r = run(ctx, "A", 0); v = val_frame(r); fv = v.primary.iloc[-1]
        print(f"pilot A s0: final val {fv:.3f} | train levels {v.train_levels.iloc[-1]:.3f} | AUC {auc(r):.3f} | wall {r['wall']/60:.1f} min")
        print("per-bin val (sampled):", dict(zip(ctx.bins.names, r["val"][-1]["per_bin_sampled"].round(2))))
        ok = cfg.gate_lo <= fv <= cfg.gate_hi
        print("PILOT RANGE", "OK" if ok else f"OUTSIDE [{cfg.gate_lo}, {cfg.gate_hi}]: review before running `full`")
        return
    if a.stage == "full":
        print(json.dumps(asdict(cfg), default=str))
        for seed in cfg.seeds:
            for arm in cfg.arms: run(ctx, arm, seed)
        if a.no_analyze: return
    from .analysis import analyze
    analyze(ctx)


if __name__ == "__main__":
    main()
