"""Experiment 2 configuration. Every parameter lives here.

Experiment 2 keeps the student, the PPO budget and the five curricula of experiment 1, and changes the task
distribution in the three ways that should give an adaptive teacher room to help:
  1. bins that uniform sampling wastes steps on: trivial 5x5 mazes and very large 15x15 / 21x21 mazes,
  2. a fixed, finite set of training mazes (levels), so choosing which levels to revisit matters,
  3. sparse reward: +1 at the goal, 0 otherwise (no step or wall-bump penalty).
The teachers are not tuned for this setting: D and E are the experiment 1 spec teachers and D3 is the variant
already chosen in experiment 1, run with its options unchanged.
"""
import hashlib, json
from dataclasses import dataclass, field, asdict


@dataclass(frozen=True)
class Config:
    # run control (not part of the config hash)
    root: str = "exp2/results"
    arms: tuple = ("A", "B", "C", "D", "E", "D3")
    seeds: tuple = (0, 1, 2)
    device: str = "cpu"                          # experiment 1 benchmark: cpu 0.71 s/block, cuda 0.97 s/block
    torch_threads: int = 4
    primary: str = "sampled"                     # sampled-action success is primary (as in experiment 1)
    n_sampled_eps: int = 5                       # sampled episodes per maze in the final evaluation
    gate_lo: float = 0.15                        # pilot sanity range for arm A final validation success
    gate_hi: float = 0.85

    # environment: change 1, wider difficulty range
    sizes: tuple = (5, 7, 11, 15, 21)            # 5x5 is trivial, 15x15 and 21x21 are near-unsolvable early
    ps: tuple = (0.10, 0.20, 0.30)
    gen_sizes: tuple = (9, 13, 17)               # never trained on
    grid: int = 21                               # observation is padded to the largest size
    horizon_mult: int = 6                        # episode limit = horizon_mult * n steps (5x5: 30, 21x21: 126)
    # change 3: sparse reward
    goal_reward: float = 1.0
    step_penalty: float = 0.0
    bump_penalty: float = 0.0
    visit_scale: int = 16                        # 4th obs plane, as in experiment 1

    # change 2: fixed finite training set
    n_train_per_bin: int = 40                    # 15 bins x 40 = 600 training levels; nothing else is ever trained on
    n_probe_per_bin: int = 20                    # teachers probe the first 20 training levels of each bin
    n_val_per_bin: int = 20                      # held-out, used for validation curves and the pilot gate
    n_test_per_bin: int = 30                     # held-out, final evaluation
    n_gen_per_bin: int = 20                      # held-out unseen sizes, final evaluation
    bank_seeds: tuple = (("train", 11_000_000), ("val", 12_000_000), ("test", 13_000_000), ("gen", 14_000_000))

    # PPO student (identical to experiment 1)
    n_envs: int = 16
    n_steps: int = 512
    batch_size: int = 1024
    n_epochs: int = 4
    lr: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    ent_coef: float = 0.01
    net_arch: tuple = (256, 256)
    n_blocks: int = 980                          # 980 x 8,192 = 8,028,160 PPO steps, as in experiment 1

    # evaluation
    val_every: int = 10
    eval_seed: int = 12345

    # arm B: fixed schedule over the 15 bins ordered by size then p
    fixed_blocks_per_stage: int = 65             # 15 x 65 = 975; the last 5 blocks stay on the hardest bin
    # arm C: replay (PLR-inspired), now over training levels
    replay_prob: float = 0.5
    replay_temp: float = 0.1
    replay_staleness: float = 0.1
    replay_buffer_size: int = 1000
    # arms D and E: probe-based teachers (experiment 1 spec values)
    teacher_eps: float = 0.1
    teacher_lr: float = 0.05
    baseline_decay: float = 0.9
    bonus_c: float = 0.1
    penalty_z: float = 0.1
    tscl_alpha: float = 0.3
    tscl_temp: float = 0.1
    tscl_update_all: bool = True
    # pre-registered teacher variant from experiment 1 (not re-tuned here)
    teacher_variants: dict = field(default_factory=lambda: {
        "D3": dict(crn=True, progress_window=50, adv_norm=True, ent_bonus=0.05, weight_decay=0.01, eps=0.3),
    })

    @property
    def steps_per_block(self): return self.n_envs * self.n_steps

    def horizon(self, n): return self.horizon_mult * n

    def hash(self):
        skip = {"root", "arms", "seeds", "device", "torch_threads", "primary", "n_sampled_eps", "gate_lo", "gate_hi",
                "teacher_variants"}
        d = {k: v for k, v in asdict(self).items() if k not in skip}
        return hashlib.sha1(json.dumps(d, sort_keys=True, default=str).encode()).hexdigest()[:8]


ARM_NAMES = dict(A="Uniform", B="Fixed", C="Replay", D="Teacher", E="TSCL", D3="Teacher D3")
COLORS = dict(A="tab:gray", B="tab:orange", C="tab:green", D="tab:blue", E="tab:purple", D3="tab:olive")
