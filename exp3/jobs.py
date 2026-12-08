"""Splitting the 18 runs across machines (for example several Google Colab instances).

Every run is one (student, curriculum, seed) job. Jobs are assigned to shards with the longest-processing-time rule
using measured costs, so shards finish at about the same time. The assignment is deterministic: every machine
computes the same plan, and shard k always gets the same jobs for a given number of shards.
"""

# relative cost per run, from `bench` on an RTX 5060 (s/block of pure training; the frontier adds probes, ~5%)
COST = dict(mlp=1.35, cnn=1.5, lstm=7.0)
CUR_EXTRA = dict(U=1.0, F=1.05)


def all_jobs(cfg):
    return [(st, c, s) for st in cfg.students for c in cfg.curricula for s in cfg.seeds]


def job_name(job): st, c, s = job; return f"{st}-{c}_s{s}"


def parse_job(name):
    left, s = name.rsplit("_s", 1); st, c = left.split("-"); return (st, c, int(s))


def cost(job): st, c, _ = job; return COST[st] * CUR_EXTRA[c]


def plan(cfg, n_shards):
    """Longest-processing-time assignment: biggest jobs first, each to the currently lightest shard."""
    shards = [[] for _ in range(n_shards)]; load = [0.0] * n_shards
    for job in sorted(all_jobs(cfg), key=lambda j: (-cost(j), job_name(j))):
        k = min(range(n_shards), key=lambda i: (load[i], i)); shards[k].append(job); load[k] += cost(job)
    return shards, load


def print_plan(cfg, n_shards, done=lambda job: False):
    shards, load = plan(cfg, n_shards)
    hours = lambda c: c * cfg.n_blocks / 3600 * 1.15          # + validation and final evaluations, about 15%
    print(f"{len(all_jobs(cfg))} runs over {n_shards} shards (estimated hours on an RTX 5060-class GPU):")
    for k, (jobs, l) in enumerate(zip(shards, load)):
        tags = ", ".join(job_name(j) + (" (done)" if done(j) else "") for j in jobs)
        print(f"  shard {k}: ~{hours(l):.1f} h | {tags}")
    print(f"wall-clock is about the largest shard: ~{hours(max(load)):.1f} h")
    return shards
