"""Evaluation used by baseline_check/train_baseline.py.

evaluate_all: for each stage, one greedy episode that ends at the flag or at the first death, without reward shaping
and without the stall kill (as in the course evaluation); records the furthest x and whether the flag was reached.
The game and the greedy policy are deterministic, so one episode per stage is enough during training.
evaluate_full: the course verify.py protocol (start at 1-1, play until game over, 3 lives), i.e. the unmodified
play_game from mario_env.py.
"""
import numpy as np
import torch

from mario_env import StageTracker, make_env, play_game

EVAL_STAGES = ("1-1", "1-2", "1-3")            # 1-1 = training stage, 1-2 and 1-3 unseen when training on 1-1 only
CONTINUOUS_EVAL_STAGES = ("1-1", "1-2", "1-3", "2-1")   # 2-1 stays unseen when training on the whole game
MAX_EVAL_STEPS = 3000                           # safety cap: the stall kill is off during evaluation


@torch.no_grad()
def evaluate_stage(policy, actions, stage: str, max_steps: int = MAX_EVAL_STEPS) -> dict:
    env = make_env(start=stage, one_stage=True, actions=actions, shaped=False)
    try:
        obs, info = env.reset()
        policy.reset()
        tracker = StageTracker(info)
        steps, done = 0, False
        while not done and steps < max_steps:
            action = int(policy.act(np.asarray(obs)))
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            tracker.update(info)
            steps += 1
            if tracker.cleared > 0:  # flag reached
                break
    finally:
        env.close()
    return {"max_x": tracker.max_x, "cleared": int(tracker.cleared > 0), "steps": steps}


def evaluate_all(policy, actions, stages=EVAL_STAGES) -> dict:
    out = {}
    for stage in stages:
        r = evaluate_stage(policy, actions, stage)
        out[f"{stage}_x"] = r["max_x"]
        out[f"{stage}_clear"] = r["cleared"]
    return out


@torch.no_grad()
def evaluate_full(policy, actions) -> dict:
    r = play_game(policy, actions)
    return {"full_stages": r["stages_cleared"], "full_score": r["game_score"]}
