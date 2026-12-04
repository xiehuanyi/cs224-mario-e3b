"""Independent DDQN baseline check (report, Section 4, "Independent baseline check").

Single environment, the course's unmodified DDQNAgent (ddqn.py) with the starter train.py hyperparameters, trained from
scratch (INIT = None) for 10^6 decisions. One difference: epsilon decays per step by 0.99995 (reaching 0.05 after
about 60k steps) instead of the starter's 0.99999.

--continuous: every episode starts at 1-1 and goes on through the next stages until game over, as in the course
train.py. Evaluation every --eval-every steps: one greedy episode on each of 1-1, 1-2, 1-3, 2-1 (ends at the flag or
the first death), plus the full game with the unmodified play_game (start at 1-1, 3 lives), as in verify.py.

Run from this folder (the starter files are imported from the repository root):
  python train_baseline.py --seed 0 --steps 1000000 --continuous --tag cont --eval-every 50000
Outputs: results/ddqn[_{tag}][_{steps}k]_seed{S}.csv (one row per evaluation) and .pt (agent.py-compatible checkpoint)
"""
import argparse
import csv
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # agent.py, ddqn.py, mario_env.py

import numpy as np

from agent import ACTIONS, GreedyPolicy, save_policy
from ddqn import AgentConfig, DDQNAgent
from evaluate import CONTINUOUS_EVAL_STAGES, EVAL_STAGES, evaluate_all, evaluate_full
from mario_env import DEVICE, current_life, make_env, seed_everything

CONFIG = AgentConfig(
    gamma=0.9,
    lr=2.5e-4,
    batch_size=32,
    buffer_capacity=30_000,
    min_buffer_size=5_000,
    learn_every=1,
    sync_every=2_000,
    eps_start=1.0,       # trained from scratch
    eps_end=0.05,
    eps_decay=0.99995,   # starter: 0.99999
    grad_clip=10.0,
    device=DEVICE,
)
TRAIN_STAGE = "1-1"
TOTAL_STEPS = 300_000
EVAL_EVERY = 25_000
OUT_DIR = Path("results")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=TOTAL_STEPS)
    parser.add_argument("--continuous", action="store_true", help="play on through the next stages until game over")
    parser.add_argument("--tag", type=str, default="")
    parser.add_argument("--eval-every", type=int, default=EVAL_EVERY)
    args = parser.parse_args()
    seed_everything(args.seed)
    OUT_DIR.mkdir(exist_ok=True)
    name = "ddqn" + (f"_{args.tag}" if args.tag else "") + ("" if args.steps == TOTAL_STEPS else f"_{args.steps // 1000}k")
    stages = CONTINUOUS_EVAL_STAGES if args.continuous else EVAL_STAGES

    agent = DDQNAgent((4, 64, 84), len(ACTIONS), CONFIG)
    env = make_env(start=TRAIN_STAGE, one_stage=not args.continuous, actions=ACTIONS)
    obs, info = env.reset()
    state, prev_action = np.asarray(obs), 0

    log_path = OUT_DIR / f"{name}_seed{args.seed}.csv"
    rows, q_means, losses = [], [], []
    t0 = time.time()
    for step in range(1, args.steps + 1):
        action = agent.select_action(state, prev_action, step=step)
        life_before = current_life(env)
        obs, reward, terminated, truncated, info = env.step(action)
        next_state = np.asarray(obs)
        life_after = current_life(env)
        life_lost = life_after != life_before and (life_after == 255 or life_after < life_before)
        agent.store(state, prev_action, action, reward, next_state, terminated or life_lost)   # life loss = terminal
        state, prev_action = next_state, action

        out = agent.learn() if step % CONFIG.learn_every == 0 else None
        if out is not None:
            q_means.append(out["q_mean"])
            losses.append(out["loss"])
        if terminated or truncated:
            obs, info = env.reset()
            state, prev_action = np.asarray(obs), 0

        if step % args.eval_every == 0:
            policy = GreedyPolicy(agent, ACTIONS)
            e = evaluate_all(policy, ACTIONS, stages)
            if args.continuous:
                e.update(evaluate_full(policy, ACTIONS))
            row = {"step": step,
                   "epsilon": round(agent.epsilon(step), 4),
                   "q_mean": round(float(np.mean(q_means)), 3) if q_means else 0.0,
                   "loss": round(float(np.mean(losses)), 4) if losses else 0.0,
                   "minutes": round((time.time() - t0) / 60, 1),
                   **e}
            q_means, losses = [], []
            rows.append(row)
            with open(log_path, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(row))
                writer.writeheader()
                writer.writerows(rows)
            print(row, flush=True)

    env.close()
    save_policy(agent, OUT_DIR / f"{name}_seed{args.seed}.pt", ACTIONS)
    print(f"Finished in {(time.time() - t0) / 60:.1f} min", flush=True)
    print("Saved", (OUT_DIR / f"{name}_seed{args.seed}.pt").resolve())


if __name__ == "__main__":
    main()
