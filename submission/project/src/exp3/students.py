"""Students: MLP (experiments 1/2), CNN (feedforward PPO) and CNN + LSTM (RecurrentPPO), plus a batched evaluator
that works for all three (it carries the LSTM state per maze)."""
import numpy as np, torch, torch.nn as nn
from stable_baselines3 import PPO
from stable_baselines3.common.base_class import BaseAlgorithm
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.common.vec_env import DummyVecEnv
from sb3_contrib import RecurrentPPO

from exp2.mazes import encode_batch, padded_walls, MOVES_ARR, NPLANES


class MazeCNN(BaseFeaturesExtractor):
    """Reads the 4 flattened planes back as a (4, G, G) image. Translation-invariant convs should transfer
    across maze sizes better than an MLP on the flat vector."""
    def __init__(self, observation_space, grid=21, channels=(32, 64, 64), features=256):
        super().__init__(observation_space, features)
        self.grid = grid; c1, c2, c3 = channels
        self.conv = nn.Sequential(
            nn.Conv2d(NPLANES, c1, 3, padding=1), nn.ReLU(),
            nn.Conv2d(c1, c2, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(c2, c3, 3, padding=1), nn.ReLU(), nn.Flatten())
        with torch.no_grad(): n = self.conv(torch.zeros(1, NPLANES, grid, grid)).shape[1]
        self.fc = nn.Sequential(nn.Linear(n, features), nn.ReLU())

    def forward(self, obs):
        return self.fc(self.conv(obs.view(-1, NPLANES, self.grid, self.grid)))


def is_recurrent(policy): return isinstance(policy, RecurrentPPO)


def make_model(student, cfg, envs, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    if cfg.torch_threads: torch.set_num_threads(cfg.torch_threads)
    venv = DummyVecEnv([lambda e=e: e for e in envs])
    common = dict(n_steps=cfg.n_steps, batch_size=cfg.batch_size, n_epochs=cfg.n_epochs, learning_rate=cfg.lr,
                  gamma=cfg.gamma, gae_lambda=cfg.gae_lambda, clip_range=cfg.clip_range, ent_coef=cfg.ent_coef,
                  seed=seed, device=cfg.device_for(student), verbose=0)
    cnn = dict(features_extractor_class=MazeCNN,
               features_extractor_kwargs=dict(grid=cfg.grid, channels=tuple(cfg.cnn_channels), features=cfg.cnn_features),
               net_arch=dict(pi=list(cfg.head_arch), vf=list(cfg.head_arch)))
    if student == "mlp":
        return PPO("MlpPolicy", venv, policy_kwargs=dict(net_arch=dict(pi=list(cfg.mlp_arch), vf=list(cfg.mlp_arch))), **common)
    if student == "cnn":
        return PPO("MlpPolicy", venv, policy_kwargs=cnn, **common)
    if student == "lstm":
        return RecurrentPPO("MlpLstmPolicy", venv, policy_kwargs=dict(**cnn, lstm_hidden_size=cfg.lstm_hidden), **common)
    raise ValueError(student)


def load_model(student, path, device="cpu"):
    return (RecurrentPPO if student == "lstm" else PPO).load(path, device=device)


@torch.no_grad()
def evaluate(ctx, policy, mazes, deterministic=True, seed=0, record=False, crn=False):
    """All mazes in parallel, one batched forward pass per step, each maze stops at its own horizon.
    policy: an SB3 PPO / RecurrentPPO model or any function obs -> logits (tests).
    For RecurrentPPO the LSTM state is kept per maze and every maze is stepped each step (finished mazes are
    ignored), so the state of a maze never depends on when other mazes finish."""
    cfg, G = ctx.cfg, ctx.G
    N = len(mazes); rng = np.random.default_rng(seed)
    H = np.array([m["horizon"] for m in mazes]); T = int(H.max())
    noise = rng.gumbel(size=(T, N, 4)) if crn and not deterministic else None
    W = np.stack([padded_walls(m, G) for m in mazes])
    pos = np.array([m["start"] for m in mazes]); goal = np.array([m["goal"] for m in mazes])
    success, done, steps = np.zeros(N, bool), np.zeros(N, bool), np.zeros(N, int)
    visits = np.zeros((N, G, G), int); visits[np.arange(N), pos[:, 0], pos[:, 1]] = 1
    traj = [pos.copy()] if record else None
    rec = is_recurrent(policy)
    if rec:
        pol = policy.policy; L, Hs = pol.lstm_actor.num_layers, pol.lstm_actor.hidden_size
        state = (torch.zeros(L, N, Hs, device=pol.device), torch.zeros(L, N, Hs, device=pol.device))
        starts = torch.ones(N, device=pol.device)
    for t in range(T):
        done |= steps >= H
        act = np.flatnonzero(~done)
        if len(act) == 0: break
        if rec:
            obs = torch.as_tensor(encode_batch(W, pos, goal, visits, cfg.visit_scale), device=pol.device)
            dist, state = pol.get_distribution(obs, state, starts); starts = torch.zeros(N, device=pol.device)
            logits = dist.distribution.logits.cpu().numpy()[act]
        else:
            obs = encode_batch(W[act], pos[act], goal[act], visits[act], cfg.visit_scale)
            if isinstance(policy, BaseAlgorithm):
                logits = policy.policy.get_distribution(torch.as_tensor(obs, device=policy.policy.device)).distribution.logits.cpu().numpy()
            else:
                logits = policy(obs)
        if deterministic: a = logits.argmax(1)
        else: a = (logits + (noise[t, act] if noise is not None else rng.gumbel(size=logits.shape))).argmax(1)
        new = pos[act] + MOVES_ARR[a]
        ok = (new >= 0).all(1) & (new < G).all(1)
        ok[ok] = ~W[act[ok], new[ok, 0], new[ok, 1]]
        new[~ok] = pos[act][~ok]
        pos[act] = new; steps[act] += 1; visits[act, new[:, 0], new[:, 1]] += 1
        hit = (new == goal[act]).all(1)
        success[act[hit]] = done[act[hit]] = True
        if record: traj.append(pos.copy())
    out = dict(success=success, steps=steps, bin=np.array([m["bin"] for m in mazes]), bfs=np.array([m["bfs"] for m in mazes]))
    if record: out["traj"] = np.stack(traj)
    return out
