"""GPU-accelerated vectorized trainer for CS224 Super Mario Bros: DDQN Baseline vs Lightweight E3B & Ablations.

Architecture for RTX 2080 Ti acceleration:
- 16 threaded FastMarioEnv workers (C++ native smb_step releases the Python GIL).
  Env-only, this workstation (Dec 2026): 1 env ~235 steps/s; N=8 or 16 ~1,200-1,400 steps/s (~5-6x, not linear in N).
  End-to-end training on Ibex is 550-740 steps/s versus ~86 for the single-env loop.
- Asynchronous CPU-GPU double-pipelining: GPU runs FP16 Tensor Core DDQN + IDM gradient steps WHILE
  CPU threads step the NES emulators concurrently.
- GPU-resident uint8 replay buffer (zero PCIe copy on sampling; 50k transitions ~1.0 GB VRAM).
- GPU-vectorized FP32 E3B inverse covariance tracker (all N envs updated in one torch.bmm call).
- Checkpoints save unmodified MarioQNet.online via agent.save_policy(), 100% compatible with verify.py.

Examples:
    # DDQN Baseline (500k steps in ~7-8 min on RTX 2080 Ti)
    CUDA_VISIBLE_DEVICES=1 python vec_experiment.py --method ddqn --seed 2 --total-steps 500000

    # Lightweight E3B (Full: IDM + Episodic Elliptical Bonus)
    CUDA_VISIBLE_DEVICES=1 python vec_experiment.py --method e3b --e3b-mode e3b --beta 0.5 --seed 2 --total-steps 500000

    # Ablations (Paper Fig. 6): random / nonepisodic / q_encoder
    CUDA_VISIBLE_DEVICES=1 python vec_experiment.py --method e3b --e3b-mode random --beta 0.5 --seed 2 --total-steps 500000
"""
from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import torch
import torch.nn.functional as F

from agent import ACTIONS, save_policy
from ddqn import AgentConfig, MarioQNet, ddqn_target_from_q_values
from e3b import E3BConfig, LightweightQNet, VALID_E3B_MODES, VecE3BModule
from mario_env import DEVICE, StageTracker, current_life, make_env, play_game, seed_everything


class GPUVecReplayBuffer:
    """Zero-copy GPU-resident uint8 replay buffer for fast batched training on CUDA."""

    def __init__(
        self,
        capacity: int,
        state_dim: tuple[int, int, int],
        device: str | torch.device,
        store_int_rewards: bool = False,
        store_steps: bool = False,
    ):
        self.capacity = int(capacity)
        self.device = torch.device(device)
        self.store_int_rewards = bool(store_int_rewards)
        self.store_steps = bool(store_steps)
        c, h, w = state_dim
        self.states = torch.empty((self.capacity, c, h, w), dtype=torch.uint8, device=self.device)
        self.next_states = torch.empty((self.capacity, c, h, w), dtype=torch.uint8, device=self.device)
        self.prev_actions = torch.empty((self.capacity,), dtype=torch.int64, device=self.device)
        self.actions = torch.empty((self.capacity,), dtype=torch.int64, device=self.device)
        self.rewards = torch.empty((self.capacity,), dtype=torch.float32, device=self.device)
        self.int_rewards = (
            torch.empty((self.capacity,), dtype=torch.float32, device=self.device)
            if self.store_int_rewards
            else None
        )
        self.birth_steps = (
            torch.empty((self.capacity,), dtype=torch.int64, device=self.device)
            if self.store_steps
            else None
        )
        self.dones = torch.empty((self.capacity,), dtype=torch.float32, device=self.device)
        self.cursor = 0
        self.count = 0

    def __len__(self) -> int:
        return self.count

    @torch.no_grad()
    def add_batch(
        self,
        states: torch.Tensor,
        prev_actions: torch.Tensor,
        actions: torch.Tensor,
        rewards: torch.Tensor,
        next_states: torch.Tensor,
        dones: torch.Tensor,
        int_rewards: torch.Tensor | None = None,
        birth_step: int | None = None,
    ) -> None:
        n = states.shape[0]
        if self.cursor + n <= self.capacity:
            sl = slice(self.cursor, self.cursor + n)
            self.states[sl].copy_(states)
            self.next_states[sl].copy_(next_states)
            self.prev_actions[sl].copy_(prev_actions)
            self.actions[sl].copy_(actions)
            self.rewards[sl].copy_(rewards)
            self.dones[sl].copy_(dones)
            if self.int_rewards is not None and int_rewards is not None:
                self.int_rewards[sl].copy_(int_rewards)
            if self.birth_steps is not None and birth_step is not None:
                self.birth_steps[sl].fill_(int(birth_step))
        else:
            idx = (torch.arange(n, device=self.device) + self.cursor) % self.capacity
            self.states[idx] = states
            self.next_states[idx] = next_states
            self.prev_actions[idx] = prev_actions
            self.actions[idx] = actions
            self.rewards[idx] = rewards
            self.dones[idx] = dones
            if self.int_rewards is not None and int_rewards is not None:
                self.int_rewards[idx] = int_rewards
            if self.birth_steps is not None and birth_step is not None:
                self.birth_steps[idx] = int(birth_step)
        self.cursor = (self.cursor + n) % self.capacity
        self.count = min(self.count + n, self.capacity)

    def sample(self, batch_size: int) -> tuple[torch.Tensor, ...]:
        idx = torch.randint(0, self.count, (batch_size,), device=self.device)
        out: list[torch.Tensor] = [
            self.states[idx],
            self.prev_actions[idx],
            self.actions[idx],
            self.rewards[idx],
            self.next_states[idx],
            self.dones[idx],
        ]
        if self.int_rewards is not None:
            out.append(self.int_rewards[idx])
        if self.birth_steps is not None:
            out.append(self.birth_steps[idx])
        return tuple(out)


class ThreadedMarioVecEnv:
    """N parallel FastMarioEnv workers stepped concurrently across threads (GIL released in C++)."""

    def __init__(
        self,
        num_envs: int,
        start: str,
        one_stage: bool,
        actions: list,
        train_stages: list[str] | None = None,
        reward_mode: str = "default",
        sparse_milestone_px: int = 1000,
    ):
        self.num_envs = int(num_envs)
        self.reward_mode = str(reward_mode)
        self.sparse_milestone_px = int(sparse_milestone_px)
        stages = train_stages if train_stages else [start]
        self.worker_stages = [stages[i % len(stages)] for i in range(self.num_envs)]
        self.envs = [
            make_env(start=self.worker_stages[i], one_stage=one_stage, actions=actions)
            for i in range(self.num_envs)
        ]
        self.pool = ThreadPoolExecutor(max_workers=self.num_envs)
        self.trackers: list[StageTracker] = []
        self.milestone_k = np.zeros(self.num_envs, dtype=np.int64)
        self.ep_ext_rets = np.zeros(self.num_envs, dtype=np.float64)
        self.ep_lens = np.zeros(self.num_envs, dtype=np.int64)
        self._futures = None

    def reset(self) -> np.ndarray:
        obs_list = []
        self.trackers = []
        for i, env in enumerate(self.envs):
            obs, info = env.reset()
            obs_list.append(np.asarray(obs))
            self.trackers.append(StageTracker(info))
            self.milestone_k[i] = 0
            self.ep_ext_rets[i] = 0.0
            self.ep_lens[i] = 0
        return np.stack(obs_list, axis=0)

    def _step_one(self, idx: int, action: int):
        env = self.envs[idx]
        life_before = current_life(env)
        prev_stage = self.trackers[idx].stage
        prev_cleared = self.trackers[idx].cleared
        obs, raw_reward, terminated, truncated, info = env.step(int(action))
        trans_next = np.asarray(obs)
        life_after = current_life(env)
        life_lost = life_after != life_before and (life_after == 255 or life_after < life_before)
        ep_done = bool(terminated or truncated)
        td_done = bool(terminated or life_lost)

        self.trackers[idx].update(info)
        cleared_delta = max(0, int(self.trackers[idx].cleared) - prev_cleared)
        if self.trackers[idx].stage != prev_stage:
            self.milestone_k[idx] = 0

        # Exact single-fire death indicator (avoids double-firing on 3rd-life terminal frame where life_after==255)
        died_event = bool(life_lost or (terminated and life_after != 255 and cleared_delta == 0))

        # Training-only reward shaping ablations (evaluation envs remain 100% unmodified)
        if self.reward_mode == "default":
            train_reward = float(raw_reward)
        elif self.reward_mode == "sparse":
            new_k = int(self.trackers[idx].max_x) // self.sparse_milestone_px
            milestone_delta = max(0, new_k - int(self.milestone_k[idx]))
            if new_k > self.milestone_k[idx]:
                self.milestone_k[idx] = new_k
            train_reward = (
                50.0 * milestone_delta
                + 150.0 * cleared_delta
                - (5.0 if died_event else 0.0)
            )
        elif self.reward_mode == "clip":
            train_reward = float(np.clip(float(raw_reward) / 10.0, -2.5, 2.5))
        elif self.reward_mode == "death_pen":
            train_reward = float(raw_reward) - (65.0 if died_event else 0.0) + 50.0 * cleared_delta
        else:
            raise ValueError(f"Unknown reward_mode: {self.reward_mode}")

        # Always log raw environment extrinsic return for cross-ablation comparability
        self.ep_ext_rets[idx] += float(raw_reward)
        self.ep_lens[idx] += 1

        finished = None
        if ep_done:
            finished = (
                idx,
                int(self.trackers[idx].max_x),
                int(self.trackers[idx].cleared),
                float(self.ep_ext_rets[idx]),
                int(self.ep_lens[idx]),
            )
            reset_obs, reset_info = env.reset()
            actor_next = np.asarray(reset_obs)
            self.trackers[idx] = StageTracker(reset_info)
            self.milestone_k[idx] = 0
            self.ep_ext_rets[idx] = 0.0
            self.ep_lens[idx] = 0
        else:
            actor_next = trans_next

        return trans_next, actor_next, float(train_reward), ep_done, td_done, bool(life_lost), finished

    def step_async(self, actions: np.ndarray) -> None:
        self._futures = [self.pool.submit(self._step_one, i, int(actions[i])) for i in range(self.num_envs)]

    def step_wait(self):
        results = [f.result() for f in self._futures]
        self._futures = None
        trans_next = np.stack([r[0] for r in results], axis=0)
        actor_next = np.stack([r[1] for r in results], axis=0)
        rewards = np.array([r[2] for r in results], dtype=np.float32)
        ep_dones = np.array([r[3] for r in results], dtype=bool)
        td_dones = np.array([r[4] for r in results], dtype=np.float32)
        life_lost = np.array([r[5] for r in results], dtype=bool)
        finished = [r[6] for r in results if r[6] is not None]
        return trans_next, actor_next, rewards, ep_dones, td_dones, life_lost, finished

    def close(self) -> None:
        self.pool.shutdown(wait=True)
        for env in self.envs:
            env.close()


class FastGreedyPolicy:
    """Greedy evaluation wrapper over MarioQNet compatible with play_game / evaluate_stage."""

    def __init__(self, net: MarioQNet, actions: list, device: torch.device):
        self.net = net
        self.actions = actions
        self.device = device
        self.prev_action = 0

    def reset(self) -> None:
        self.prev_action = 0

    @torch.no_grad()
    def act(self, obs: np.ndarray) -> int:
        s_t = torch.as_tensor(obs, device=self.device).unsqueeze(0)
        pa_t = torch.tensor([self.prev_action], dtype=torch.long, device=self.device)
        a = int(self.net(s_t, pa_t, model="online").argmax(dim=1).item())
        self.prev_action = a
        return a


class _SaveAdapter:
    """Minimal adapter so agent.save_policy() saves checkpoints identical to DDQNAgent."""

    def __init__(self, state_dim, action_dim, cfg: AgentConfig, net: MarioQNet):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.cfg = cfg
        self.net = net


@torch.no_grad()
def evaluate_stage(
    policy,
    actions,
    stage: str,
    one_stage: bool = True,
    max_steps: int = 3000,
    stall_limit: int = 200,
) -> dict:
    env = make_env(start=stage, one_stage=one_stage, actions=actions, shaped=False)
    try:
        obs, info = env.reset()
        policy.reset()
        tracker = StageTracker(info)
        steps, done = 0, False
        best_progress = (tracker.stage, tracker.max_x)
        stall = 0
        while not done and not tracker.finished and steps < max_steps:
            action = int(policy.act(np.asarray(obs)))
            obs, _reward, terminated, truncated, info = env.step(action)
            done = bool(terminated or truncated)
            tracker.update(info)
            steps += 1
            prog = (tracker.stage, tracker.max_x)
            if prog > best_progress:
                best_progress = prog
                stall = 0
            else:
                stall += 1
                if stall_limit > 0 and stall >= stall_limit:
                    break
        return {
            "x_pos": int(tracker.max_x),
            "flag_get": int(tracker.cleared > 0 or bool(info.get("flag_get", False))),
            "stages_cleared": int(tracker.cleared),
            "last_stage": tracker.stage_name(),
            "steps": int(steps),
            "game_score": int(info.get("score", 0)),
        }
    finally:
        env.close()


@torch.no_grad()
def evaluate_full_fast(policy, actions, stall_limit: int = 250) -> dict:
    """Equivalent to play_game for deterministic greedy policies, terminating early if stuck."""
    env = make_env(actions=actions, shaped=False)
    try:
        obs, info = env.reset()
        policy.reset()
        tracker = StageTracker(info)
        steps, done = 0, False
        best_progress = (tracker.stage, tracker.max_x)
        stall = 0
        while not done and not tracker.finished:
            action = int(policy.act(np.asarray(obs)))
            obs, _reward, terminated, truncated, info = env.step(action)
            done = bool(terminated or truncated)
            tracker.update(info)
            steps += 1
            prog = (tracker.stage, tracker.max_x)
            if prog > best_progress:
                best_progress = prog
                stall = 0
            else:
                stall += 1
                if stall_limit > 0 and stall >= stall_limit:
                    break
        return {
            "stages_cleared": int(tracker.cleared),
            "game_score": int(info["score"]),
            "last_stage": tracker.stage_name(),
            "max_x": int(tracker.max_x),
            "steps": int(steps),
        }
    finally:
        env.close()


@torch.no_grad()
def run_all_evals(net: MarioQNet, actions: list, device: torch.device, exact_full: bool = False) -> dict:
    was_training = net.training
    net.eval()
    try:
        policy = FastGreedyPolicy(net, actions, device)
        full = play_game(policy, actions) if exact_full else evaluate_full_fast(policy, actions)
        s13 = evaluate_stage(policy, actions, "1-3", one_stage=True)
        s21 = evaluate_stage(policy, actions, "2-1", one_stage=True)
        s31 = evaluate_stage(policy, actions, "3-1", one_stage=True)
        s11 = evaluate_stage(policy, actions, "1-1", one_stage=True)
    finally:
        if was_training:
            net.train()
    return {
        "stages_cleared": int(full["stages_cleared"]),
        "game_score": int(full["game_score"]),
        "last_stage": full["last_stage"],
        "max_x": int(full["max_x"]),
        "full_steps": int(full["steps"]),
        "heldout_1_3_x": int(s13["x_pos"]),
        "heldout_1_3_flag": int(s13["flag_get"]),
        "heldout_2_1_x": int(s21["x_pos"]),
        "heldout_2_1_flag": int(s21["flag_get"]),
        "heldout_3_1_x": int(s31["x_pos"]),
        "heldout_3_1_flag": int(s31["flag_get"]),
        "stage_1_1_x": int(s11["x_pos"]),
        "stage_1_1_flag": int(s11["flag_get"]),
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="GPU-accelerated vectorized DDQN vs Lightweight E3B on Mario")
    p.add_argument("--method", choices=("ddqn", "e3b"), required=True)
    p.add_argument("--e3b-mode", choices=VALID_E3B_MODES, default="e3b")
    p.add_argument("--seed", type=int, default=2)
    p.add_argument("--device", default=None)
    p.add_argument("--num-envs", type=int, default=16)
    p.add_argument("--total-steps", type=int, default=500_000)
    p.add_argument("--eval-every", type=int, default=50_000)
    p.add_argument("--snapshot-every", type=int, default=0)
    p.add_argument("--start", default="1-1")
    p.add_argument("--train-stages", nargs="+", default=None,
                   help="Optional list of stages distributed across parallel envs for CMDP multi-stage training")
    p.add_argument("--one-stage", action="store_true")
    p.add_argument("--init", default=None, help="Optional DDQN checkpoint (e.g. pretrained.pt)")

    # DDQN hyperparams (tuned for RTX 2080 Ti N=16 vectorized collection)
    p.add_argument("--gamma", type=float, default=0.90)
    p.add_argument("--lr", type=float, default=2.5e-4)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--buffer-capacity", type=int, default=50_000)
    p.add_argument("--min-buffer-size", type=int, default=5_000)
    p.add_argument("--updates-per-tick", type=int, default=1,
                   help="Gradient updates executed per N-env step tick (overlapped with CPU env step)")
    p.add_argument("--sync-every", type=int, default=250, help="Target network sync cadence in gradient updates")
    p.add_argument("--eps-start", type=float, default=None)
    p.add_argument("--eps-end", type=float, default=0.05)
    p.add_argument("--eps-decay", type=float, default=0.99996)
    p.add_argument("--grad-clip", type=float, default=10.0)

    # E3B hyperparams (Henaff et al., NeurIPS 2022)
    p.add_argument("--embed-dim", type=int, default=128)
    p.add_argument("--ridge", type=float, default=0.1)
    p.add_argument("--beta", type=float, default=0.5)
    p.add_argument("--idm-lr", type=float, default=3e-4)
    p.add_argument("--idm-hidden", type=int, default=256)
    p.add_argument("--idm-weight-decay", type=float, default=1e-4)
    p.add_argument("--idm-update-every", type=int, default=1)
    p.add_argument("--no-normalize-bonus", action="store_true")
    p.add_argument("--l2-normalize-embed", action="store_true")
    p.add_argument("--bonus-clip", type=float, default=None)
    p.add_argument("--no-reset-on-life-loss", action="store_true")
    p.add_argument("--seed-init-state", action="store_true")
    p.add_argument("--beta-warmup-steps", type=int, default=0,
                   help="Linearly ramp effective E3B beta from 0 -> beta over initial steps (IDM warmup)")
    p.add_argument("--beta-end", type=float, default=None,
                   help="If set, linearly anneal effective E3B beta from beta -> beta_end after warmup")
    p.add_argument("--decoupled-q", action="store_true",
                   help="Train Q_ext purely on extrinsic reward and a separate lightweight Q_int on E3B bonuses; "
                        "act via argmax_a [Q_ext + beta(t) * Q_int] during training, pure Q_ext at eval")
    p.add_argument("--gamma-int", type=float, default=0.90, help="Discount factor for decoupled Q_int")
    p.add_argument("--hybrid-rew-beta", type=float, default=0.0,
                   help="Hybrid mode (with --decoupled-q): also add small annealed beta_rew * b_t into Q_ext reward")
    p.add_argument("--hybrid-rew-beta-end", type=float, default=0.05,
                   help="Final annealed value of hybrid-rew-beta at total_steps")

    # Training-only reward & replay ablations (never alter evaluation)
    p.add_argument("--reward-mode", choices=("default", "sparse", "clip", "death_pen"), default="default",
                   help="Training-only reward shaping mode (evaluation always uses unmodified play_game)")
    p.add_argument("--sparse-milestone-px", type=int, default=1000,
                   help="Distance interval (px) for --reward-mode sparse milestones")
    p.add_argument("--replay-int-tau", type=float, default=0.0,
                   help="If >0, store stationary r_ext and unit r_int separately and weight replayed r_int by "
                        "beta(t) * exp(-age / tau) to eliminate off-policy intrinsic staleness")

    # Output
    p.add_argument("--run-name", default=None)
    p.add_argument("--out-dir", default="runs")
    return p.parse_args()


def resolve_run_dir(args: argparse.Namespace) -> Path:
    if args.run_name:
        tag = args.run_name
    elif args.method == "ddqn":
        tag = "ddqn"
    else:
        tag = "e3b" if args.e3b_mode == "e3b" else f"e3b_{args.e3b_mode}"
    path = Path(args.out_dir) / tag / f"seed{args.seed}"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _safe_mean(vals: list[float]) -> float | None:
    return float(np.mean(vals)) if vals else None


def main() -> None:
    args = parse_args()
    device = torch.device(args.device or DEVICE)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    seed_everything(args.seed)
    rng = np.random.default_rng(args.seed)
    run_dir = resolve_run_dir(args)

    eps_start = args.eps_start if args.eps_start is not None else (0.1 if args.init else 1.0)
    use_amp = False  # Pure FP32 + fused Adam is ~38% faster than FP16 GradScaler on 2080 Ti for 3-layer CNN

    actions = [list(a) for a in ACTIONS]
    state_dim = (4, 64, 84)
    action_dim = len(actions)

    ddqn_cfg = AgentConfig(
        gamma=args.gamma,
        lr=args.lr,
        batch_size=args.batch_size,
        buffer_capacity=args.buffer_capacity,
        min_buffer_size=args.min_buffer_size,
        learn_every=1,
        sync_every=args.sync_every,
        eps_start=eps_start,
        eps_end=args.eps_end,
        eps_decay=args.eps_decay,
        grad_clip=args.grad_clip,
        device=str(device),
    )

    net = MarioQNet(state_dim, action_dim).to(device)
    if args.init:
        loaded = torch.load(Path(args.init), map_location=device, weights_only=True)
        net.online.load_state_dict(loaded["online_state_dict"])
        net.target.load_state_dict(net.online.state_dict())
        actions = [list(a) for a in loaded["actions"]]

    optimizer = torch.optim.Adam(net.online.parameters(), lr=args.lr, fused=(device.type == "cuda"))
    decoupled_q = bool(args.decoupled_q and args.method == "e3b")
    replay_fresh_int = bool(args.replay_int_tau > 0.0 and args.method == "e3b" and not decoupled_q)
    buffer = GPUVecReplayBuffer(
        args.buffer_capacity,
        state_dim,
        device,
        store_int_rewards=(decoupled_q or replay_fresh_int),
        store_steps=replay_fresh_int,
    )
    saver = _SaveAdapter(state_dim, action_dim, ddqn_cfg, net)

    q_int_net: LightweightQNet | None = None
    optimizer_q_int: torch.optim.Optimizer | None = None
    if decoupled_q:
        q_int_net = LightweightQNet(state_dim, action_dim).to(device)
        optimizer_q_int = torch.optim.Adam(
            q_int_net.online.parameters(), lr=args.lr, fused=(device.type == "cuda")
        )

    e3b_cfg = None
    e3b: VecE3BModule | None = None
    if args.method == "e3b":
        # When using a schedule, decoupled Q_int, or fresh intrinsic replay, compute unit-scale
        # normalized bonus inside VecE3BModule (beta=1.0) and apply scheduled beta(t) in the loop.
        use_external_beta = (
            (args.beta_warmup_steps > 0)
            or (args.beta_end is not None)
            or decoupled_q
            or replay_fresh_int
        )
        e3b_cfg = E3BConfig(
            mode=args.e3b_mode,
            embed_dim=args.embed_dim,
            ridge=args.ridge,
            beta=1.0 if use_external_beta else args.beta,
            idm_lr=args.idm_lr,
            idm_hidden=args.idm_hidden,
            idm_weight_decay=args.idm_weight_decay,
            idm_update_every=args.idm_update_every,
            normalize_bonus=not args.no_normalize_bonus,
            l2_normalize_embed=args.l2_normalize_embed,
            bonus_clip=args.bonus_clip,
            reset_on_life_loss=not args.no_reset_on_life_loss,
            seed_initial_state=args.seed_init_state,
            device=str(device),
        )
        e3b = VecE3BModule(state_dim, action_dim, args.num_envs, e3b_cfg, q_branch=net.online)
    else:
        use_external_beta = False

    (run_dir / "config.json").write_text(
        json.dumps(
            {
                "args": vars(args),
                "ddqn_cfg": vars(ddqn_cfg),
                "e3b_cfg": vars(e3b_cfg) if e3b_cfg is not None else None,
                "device": str(device),
                "amp": use_amp,
            },
            indent=2,
        )
    )

    vec_env = ThreadedMarioVecEnv(
        args.num_envs,
        args.start,
        args.one_stage,
        actions,
        train_stages=args.train_stages,
        reward_mode=args.reward_mode,
        sparse_milestone_px=args.sparse_milestone_px,
    )
    states_np = vec_env.reset()
    prev_actions_np = np.zeros(args.num_envs, dtype=np.int64)
    states_gpu = torch.from_numpy(states_np).to(device)
    if e3b is not None:
        e3b.reset_envs(None, initial_states=states_gpu, use_amp=False)

    ep_int_rets = torch.zeros(args.num_envs, dtype=torch.float32, device=device)
    win_ep_max_x: list[int] = []
    win_ep_stages: list[int] = []
    win_ep_ext_ret: list[float] = []
    win_ep_int_ret: list[float] = []
    win_ep_len: list[int] = []

    # Accumulate scalar metrics as GPU tensors to avoid per-tick CPU-GPU sync stalls!
    acc_loss = torch.zeros((), device=device)
    acc_q = torch.zeros((), device=device)
    acc_q_cnt = 0
    acc_idm_loss = torch.zeros((), device=device)
    acc_idm_acc = torch.zeros((), device=device)
    acc_idm_cnt = 0
    acc_raw_b = torch.zeros((), device=device)
    acc_raw_b_max = torch.zeros((), device=device)
    acc_sc_b = torch.zeros((), device=device)
    acc_phi_n = torch.zeros((), device=device)
    acc_q_int = torch.zeros((), device=device)
    acc_b_cnt = 0
    last_bonus_std_t: torch.Tensor | None = None

    num_updates = 0
    env_steps = 0
    next_eval_step = args.eval_every
    next_snap_step = args.snapshot_every if args.snapshot_every > 0 else args.total_steps + 1
    best_score = (-1, -1, -1, -1)

    def epsilon_at(step: int) -> float:
        return float(max(args.eps_end, eps_start * (args.eps_decay ** max(0, step))))

    def beta_at(step: int) -> float:
        b0 = float(args.beta)
        w = max(0, int(args.beta_warmup_steps))
        if w > 0 and step < w:
            return b0 * (step / float(w))
        if args.beta_end is not None:
            b1 = float(args.beta_end)
            span = max(1, args.total_steps - w)
            frac = min(1.0, max(0.0, (step - w) / float(span)))
            return b0 + frac * (b1 - b0)
        return b0

    def hybrid_rew_beta_at(step: int) -> float:
        b0 = float(args.hybrid_rew_beta)
        if b0 <= 0.0:
            return 0.0
        w = max(0, int(args.beta_warmup_steps))
        if w > 0 and step < w:
            return b0 * (step / float(w))
        b1 = float(args.hybrid_rew_beta_end)
        span = max(1, args.total_steps - w)
        frac = min(1.0, max(0.0, (step - w) / float(span)))
        return b0 + frac * (b1 - b0)

    def run_gpu_updates() -> None:
        nonlocal num_updates, acc_q_cnt, acc_idm_cnt
        if len(buffer) < max(args.min_buffer_size, args.batch_size):
            return
        for _ in range(args.updates_per_tick):
            sample = buffer.sample(args.batch_size)
            if replay_fresh_int:
                bs, bpa, ba, br_ext, bns, bd, br_int, b_birth = sample
                cur_beta_q = beta_at(env_steps)
                age = (env_steps - b_birth).clamp_(min=0).float()
                w_fresh = torch.exp(-age / float(args.replay_int_tau))
                br = br_ext + (cur_beta_q * w_fresh) * br_int
            elif decoupled_q:
                bs, bpa, ba, br, bns, bd, br_int = sample
            else:
                bs, bpa, ba, br, bns, bd = sample
                br_int = None

            q_all = net(bs, bpa, model="online")
            q_est = q_all.gather(1, ba.unsqueeze(1)).squeeze(1)
            with torch.no_grad():
                nq_online = net(bns, ba, model="online")
                nq_target = net(bns, ba, model="target")
                td_tgt = ddqn_target_from_q_values(br, bd, args.gamma, nq_online, nq_target)
            loss_q = F.smooth_l1_loss(q_est, td_tgt)

            optimizer.zero_grad(set_to_none=True)
            loss_q.backward()
            torch.nn.utils.clip_grad_norm_(net.online.parameters(), args.grad_clip)
            optimizer.step()

            if q_int_net is not None and optimizer_q_int is not None and br_int is not None:
                qi_all = q_int_net(bs, bpa, model="online")
                qi_est = qi_all.gather(1, ba.unsqueeze(1)).squeeze(1)
                with torch.no_grad():
                    nqi_online = q_int_net(bns, ba, model="online")
                    nqi_target = q_int_net(bns, ba, model="target")
                    td_tgt_i = ddqn_target_from_q_values(br_int, bd, args.gamma_int, nqi_online, nqi_target)
                loss_qi = F.smooth_l1_loss(qi_est, td_tgt_i)
                optimizer_q_int.zero_grad(set_to_none=True)
                loss_qi.backward()
                torch.nn.utils.clip_grad_norm_(q_int_net.online.parameters(), args.grad_clip)
                optimizer_q_int.step()
                acc_q_int.add_(qi_est.detach().mean())

            num_updates += 1
            if num_updates % args.sync_every == 0:
                net.target.load_state_dict(net.online.state_dict())
                if q_int_net is not None:
                    q_int_net.target.load_state_dict(q_int_net.online.state_dict())

            acc_loss.add_(loss_q.detach())
            acc_q.add_(q_est.detach().mean())
            acc_q_cnt += 1

            if e3b is not None:
                idm_res = e3b.update_idm(bs, ba, bns, use_amp=False)
                if idm_res is not None:
                    acc_idm_loss.add_(idm_res[0])
                    acc_idm_acc.add_(idm_res[1])
                    acc_idm_cnt += 1

    metrics_path = run_dir / "metrics.jsonl"
    with metrics_path.open("w") as fp:
        ev0 = run_all_evals(net, actions, device)
        fp.write(json.dumps({"env_steps": 0, **ev0, "eps": epsilon_at(0), "fps": 0.0}) + "\n")
        fp.flush()
        print(
            f"[{run_dir.parent.name}/s{args.seed} step {0:>7}] "
            f"stages={ev0['stages_cleared']} last={ev0['last_stage']} max_x={ev0['max_x']:>4} "
            f"1-3_x={ev0['heldout_1_3_x']:>4} 2-1_x={ev0['heldout_2_1_x']:>4} 1-1_x={ev0['stage_1_1_x']:>4}",
            flush=True,
        )

        t_win = time.perf_counter()
        last_eval_step = 0

        while env_steps < args.total_steps:
            # 1. Batched GPU epsilon-greedy action selection (combining Q_ext + beta(t)*Q_int if decoupled)
            eps = epsilon_at(env_steps)
            cur_beta = beta_at(env_steps) if e3b is not None else 0.0
            pa_gpu = torch.from_numpy(prev_actions_np).to(device, non_blocking=True)
            with torch.no_grad():
                q_act = net(states_gpu, pa_gpu, model="online")
                if q_int_net is not None and cur_beta > 0.0:
                    q_act = q_act + cur_beta * q_int_net(states_gpu, pa_gpu, model="online")
                greedy_acts = q_act.argmax(dim=1).cpu().numpy()
            rand_mask = rng.random(args.num_envs) < eps
            if rand_mask.any():
                greedy_acts[rand_mask] = rng.integers(0, action_dim, size=int(rand_mask.sum()))
            actions_np = greedy_acts.astype(np.int64)

            # 2. Launch 16 CPU NES env steps asynchronously
            vec_env.step_async(actions_np)

            # 3. OVERLAP: Run GPU DDQN + IDM (+ Q_int) gradient updates WHILE CPUs emulate NES frames!
            run_gpu_updates()

            # 4. Collect finished NES frames from CPU threads
            trans_next_np, actor_next_np, rews_np, ep_dones, td_dones, life_lost, finished = vec_env.step_wait()

            # 5. Transfer batch to GPU, compute VecE3B bonuses on GPU, store to GPU buffer
            trans_next_gpu = torch.from_numpy(trans_next_np).to(device, non_blocking=True)
            acts_gpu = torch.from_numpy(actions_np).to(device, non_blocking=True)
            rews_gpu = torch.from_numpy(rews_np).to(device, non_blocking=True)
            td_dones_gpu = torch.from_numpy(td_dones).to(device, non_blocking=True)

            if e3b is not None:
                unit_b_gpu, raw_b_gpu, phi_n_t, b_std_t = e3b.compute_bonuses(trans_next_gpu, acts_gpu, use_amp=False)
                if replay_fresh_int:
                    # Store stationary extrinsic reward & unit intrinsic bonus separately; weight by live beta & recency at sample time
                    total_rews_gpu = rews_gpu
                    int_rews_for_buf = unit_b_gpu
                    logged_b_gpu = unit_b_gpu * cur_beta
                elif decoupled_q:
                    # Pure extrinsic reward (+ optional tiny annealed hybrid bonus) to Q_ext; full unit bonus to Q_int
                    cur_rew_b = hybrid_rew_beta_at(env_steps)
                    total_rews_gpu = rews_gpu + (unit_b_gpu * cur_rew_b) if cur_rew_b > 0.0 else rews_gpu
                    int_rews_for_buf = unit_b_gpu
                    logged_b_gpu = unit_b_gpu * cur_beta
                else:
                    logged_b_gpu = (unit_b_gpu * cur_beta) if use_external_beta else unit_b_gpu
                    total_rews_gpu = rews_gpu + logged_b_gpu
                    int_rews_for_buf = None
                ep_int_rets.add_(logged_b_gpu)
                acc_raw_b.add_(raw_b_gpu.mean())
                acc_raw_b_max.copy_(torch.maximum(acc_raw_b_max, raw_b_gpu.max()))
                acc_sc_b.add_(logged_b_gpu.mean())
                acc_phi_n.add_(phi_n_t)
                acc_b_cnt += 1
                last_bonus_std_t = b_std_t
            else:
                total_rews_gpu = rews_gpu
                int_rews_for_buf = None

            buffer.add_batch(
                states_gpu, pa_gpu, acts_gpu, total_rews_gpu, trans_next_gpu, td_dones_gpu,
                int_rewards=int_rews_for_buf,
                birth_step=env_steps if replay_fresh_int else None,
            )

            if finished:
                fin_int_rets = ep_int_rets.cpu().numpy() if e3b is not None else None
                for idx, max_x, cleared, ext_ret, ep_len in finished:
                    win_ep_max_x.append(max_x)
                    win_ep_stages.append(cleared)
                    win_ep_ext_ret.append(ext_ret)
                    win_ep_int_ret.append(float(fin_int_rets[idx]) if fin_int_rets is not None else 0.0)
                    win_ep_len.append(ep_len)
                    ep_int_rets[idx] = 0.0

            # Advance actor state tensors (fresh reset frame for done envs)
            if ep_dones.any():
                states_gpu = torch.from_numpy(actor_next_np).to(device, non_blocking=True)
            else:
                states_gpu = trans_next_gpu
            prev_actions_np = np.where(ep_dones, 0, actions_np)

            # Reset episodic inverse covariance matrices for finished episodes / lost lives
            if e3b is not None:
                reset_mask = ep_dones | (life_lost if e3b.cfg.reset_on_life_loss else False)
                if reset_mask.any():
                    reset_idx = np.where(reset_mask)[0]
                    e3b.reset_envs(reset_idx, initial_states=states_gpu, use_amp=False)

            env_steps += args.num_envs

            if env_steps >= next_eval_step or env_steps >= args.total_steps:
                dt = max(time.perf_counter() - t_win, 1e-6)
                fps = (env_steps - last_eval_step) / dt
                ev = run_all_evals(net, actions, device, exact_full=(env_steps >= args.total_steps))

                row = {
                    "env_steps": int(env_steps),
                    **ev,
                    "eps": round(epsilon_at(env_steps), 5),
                    "fps": round(fps, 1),
                    "loss": float((acc_loss / acc_q_cnt).item()) if acc_q_cnt else None,
                    "q_mean": float((acc_q / acc_q_cnt).item()) if acc_q_cnt else None,
                    "q_int_mean": float((acc_q_int / acc_q_cnt).item()) if (acc_q_cnt and decoupled_q) else None,
                    "beta_cur": round(beta_at(env_steps), 5) if e3b is not None else None,
                    "idm_loss": float((acc_idm_loss / acc_idm_cnt).item()) if acc_idm_cnt else None,
                    "idm_acc": float((acc_idm_acc / acc_idm_cnt).item()) if acc_idm_cnt else None,
                    "raw_bonus_mean": float((acc_raw_b / acc_b_cnt).item()) if acc_b_cnt else None,
                    "raw_bonus_max": float(acc_raw_b_max.item()) if acc_b_cnt else None,
                    "scaled_bonus_mean": float((acc_sc_b / acc_b_cnt).item()) if acc_b_cnt else None,
                    "bonus_std": float(last_bonus_std_t.item()) if last_bonus_std_t is not None else None,
                    "phi_norm": float((acc_phi_n / acc_b_cnt).item()) if acc_b_cnt else None,
                    "train_ep_max_x_mean": _safe_mean([float(v) for v in win_ep_max_x]),
                    "train_ep_max_x_max": int(max(win_ep_max_x)) if win_ep_max_x else None,
                    "train_ep_stages_max": int(max(win_ep_stages)) if win_ep_stages else None,
                    "train_ep_ext_ret": _safe_mean(win_ep_ext_ret),
                    "train_ep_int_ret": _safe_mean(win_ep_int_ret),
                    "train_ep_len": _safe_mean([float(v) for v in win_ep_len]),
                }
                fp.write(json.dumps(row) + "\n")
                fp.flush()

                idm_str = (
                    f" idm={row['idm_acc']:.2f} b={row['scaled_bonus_mean']:.2f}"
                    if row["idm_acc"] is not None
                    else (f" b={row['scaled_bonus_mean']:.2f}" if row["scaled_bonus_mean"] is not None else "")
                )
                print(
                    f"[{run_dir.parent.name}/s{args.seed} step {env_steps:>7}] "
                    f"stg={ev['stages_cleared']} ({ev['last_stage']} x={ev['max_x']:>4}) "
                    f"1-1={ev['stage_1_1_x']:>4} 1-3={ev['heldout_1_3_x']:>4} 2-1={ev['heldout_2_1_x']:>4} "
                    f"tr_x={row['train_ep_max_x_mean'] or 0:>5.0f} q={row['q_mean'] or 0:>5.1f}{idm_str} "
                    f"fps={fps:>6.1f}",
                    flush=True,
                )

                score_tuple = (
                    ev["stages_cleared"],
                    ev["heldout_1_3_x"] + ev["heldout_2_1_x"],
                    ev["stage_1_1_x"],
                    ev["game_score"],
                )
                if score_tuple > best_score:
                    best_score = score_tuple
                    save_policy(saver, run_dir / "best.pt", actions)

                win_ep_max_x.clear()
                win_ep_stages.clear()
                win_ep_ext_ret.clear()
                win_ep_int_ret.clear()
                win_ep_len.clear()
                acc_loss.zero_()
                acc_q.zero_()
                acc_q_int.zero_()
                acc_q_cnt = 0
                acc_idm_loss.zero_()
                acc_idm_acc.zero_()
                acc_idm_cnt = 0
                acc_raw_b.zero_()
                acc_raw_b_max.zero_()
                acc_sc_b.zero_()
                acc_phi_n.zero_()
                acc_b_cnt = 0
                t_win = time.perf_counter()
                last_eval_step = env_steps
                next_eval_step += args.eval_every

            if env_steps >= next_snap_step:
                save_policy(saver, run_dir / f"step_{env_steps:07d}.pt", actions)
                next_snap_step += args.snapshot_every

    save_policy(saver, run_dir / "final.pt", actions)
    vec_env.close()
    print(f"Done! Saved checkpoints to {run_dir.resolve()}", flush=True)


if __name__ == "__main__":
    main()
