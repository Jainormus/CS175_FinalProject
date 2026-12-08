"""Experiment 3 configuration. Every parameter lives here.

Experiment 3 tests the most promising combination from the experiment 1 and 2 lessons:
  - a stronger student: a CNN encoder (feedforward PPO) or a CNN encoder + LSTM memory (RecurrentPPO),
  - a frontier teacher: probes HELD-OUT mazes, targets bins with success in [0.2, 0.8], and always mixes in 50%
    uniform sampling (each episode draws its bin from the mixture),
  - compared with uniform at 1M PPO steps and at the full budget.
The task distribution is the experiment 2 setting (15 bins, 600 fixed training levels, sparse reward). The train,
val, test and gen banks are regenerated from the same seeds, so they are the same mazes as in experiment 2.
"""
import hashlib, json
from dataclasses import dataclass, asdict


@dataclass(frozen=True)
class Config:
    # run control (not part of the config hash)
    root: str = "exp3/results"                   # runs are saved under <root>/runs/<hash>/
    bank_root: str = ""                          # where maze banks are cached (default: root); local disk on Colab
    students: tuple = ("mlp", "cnn", "lstm")      # mlp = the experiment 1/2 student, kept as the reference
    curricula: tuple = ("U", "F")                # U = uniform, F = frontier teacher
    seeds: tuple = (0, 1, 2)
    device: str = "cpu"                          # per-student override in student_device (set after `bench`)
    student_device: tuple = (("cnn", "cuda"), ("lstm", "cuda"))   # from `bench`: cnn 1.5 vs 11.3 s/block, lstm 7.0 on cuda
    torch_threads: int = 2
    n_sampled_eps: int = 5

    # environment: the experiment 2 setting, unchanged
    sizes: tuple = (5, 7, 11, 15, 21)
    ps: tuple = (0.10, 0.20, 0.30)
    gen_sizes: tuple = (9, 13, 17)
    grid: int = 21
    horizon_mult: int = 6
    goal_reward: float = 1.0
    step_penalty: float = 0.0
    bump_penalty: float = 0.0
    visit_scale: int = 16
    n_train_per_bin: int = 40
    n_probe_per_bin: int = 20                    # (experiment 2 teachers' training-level probe; unused here)
    n_val_per_bin: int = 20
    n_test_per_bin: int = 30
    n_gen_per_bin: int = 20
    bank_seeds: tuple = (("train", 11_000_000), ("val", 12_000_000), ("test", 13_000_000), ("gen", 14_000_000))
    # new: held-out teacher probe bank, disjoint from every other bank
    n_tprobe_per_bin: int = 20
    tprobe_seed: int = 15_000_000

    # PPO (same as experiments 1 and 2 except the network)
    n_envs: int = 16
    n_steps: int = 512
    batch_size: int = 1024
    n_epochs: int = 4
    lr: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    ent_coef: float = 0.01
    n_blocks: int = 980                          # 8,028,160 PPO steps
    checkpoint_steps: int = 1_000_000            # "small budget" checkpoint: block 123 (1,007,616 steps)

    # students
    mlp_arch: tuple = (256, 256)
    cnn_channels: tuple = (32, 64, 64)           # 3x3 convs; the 2nd has stride 2 (21x21 -> 11x11)
    cnn_features: int = 256
    head_arch: tuple = (128,)                    # policy and value heads on top of the CNN (and LSTM)
    lstm_hidden: int = 128

    # evaluation
    val_every: int = 10
    eval_seed: int = 12345

    # frontier teacher (F)
    uniform_mix: float = 0.5                     # share of episodes drawn uniformly over bins
    frontier_lo: float = 0.2
    frontier_hi: float = 0.8
    probe_every: int = 5                         # probe the held-out bank every 5 blocks
    probe_ema: float = 0.3                       # s <- (1 - a) s + a * probe, smooths probe noise (20 mazes per bin)

    @property
    def steps_per_block(self): return self.n_envs * self.n_steps

    @property
    def checkpoint_block(self): return -(-self.checkpoint_steps // self.steps_per_block)

    def horizon(self, n): return self.horizon_mult * n

    # sha1 over the hashes of every maze in every bank, computed on the machine that ran experiments 2 and 3 locally;
    # remote workers check it so they provably train and evaluate on the same mazes
    expected_bank_fingerprint: str = "4f79a51c6cfe"

    def device_for(self, student): return dict(self.student_device).get(student, self.device)

    def hash(self):
        skip = {"root", "bank_root", "expected_bank_fingerprint", "students", "curricula", "seeds", "device", "student_device", "torch_threads", "n_sampled_eps"}
        d = {k: v for k, v in asdict(self).items() if k not in skip}
        return hashlib.sha1(json.dumps(d, sort_keys=True, default=str).encode()).hexdigest()[:8]


STUDENT_NAMES = dict(mlp="MLP", cnn="CNN", lstm="CNN+LSTM")
CURRICULUM_NAMES = dict(U="Uniform", F="Frontier teacher")
COLORS = dict(U="tab:gray", F="tab:red")
STYLES = dict(mlp=":", cnn="--", lstm="-")
