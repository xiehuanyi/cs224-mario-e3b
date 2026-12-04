"""Held-out evaluation behind Test-4 and Held-out-6 (writes figures_1m/unseen_6stage.json).

Every checkpoint is played once on each of the six stages it never trained on (1-3, 1-4, 2-1, 3-1, 4-1, 5-1),
with the same evaluator as the training-time held-out evaluations (vec_experiment.evaluate_stage): one greedy
episode per stage, one life (one_stage=True), at most 3,000 decisions, stopped after 200 decisions without progress,
unmodified environment (shaped=False). The result for each stage is the furthest x reached and whether the flag was
reached.

  Test-4      = mean max_x over 1-4, 3-1, 4-1, 5-1 (never used for any decision)
  Held-out-6  = mean max_x over all six stages (reported for final.pt, which involves no selection)

Usage:
  python eval_unseen6.py                              # all runs_1m/<method>/seed<k>/{best,final}.pt + pretrained.pt
  python eval_unseen6.py --single submission/final.pt # print the six results for one checkpoint

The 66 training runs keep their checkpoints on the cluster; only metrics.jsonl and config.json are in this repo.
Run the full evaluation where the checkpoints are. Runs whose checkpoint is missing are skipped, and with --merge
their existing entries in the output file are kept.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from agent import load_policy
from vec_experiment import evaluate_stage

STAGES = ["1-3", "1-4", "2-1", "3-1", "4-1", "5-1"]
REPO = Path(__file__).resolve().parent


def eval_checkpoint(path: Path) -> dict:
    policy = load_policy(str(path), device="cpu")
    with torch.no_grad():
        out = {}
        for stage in STAGES:
            r = evaluate_stage(policy, policy.actions, stage, one_stage=True, max_steps=3000, stall_limit=200)
            out[stage] = {"max_x": int(r["x_pos"]), "flag": int(r["flag_get"])}
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--runs", type=Path, default=REPO / "runs_1m")
    p.add_argument("--pretrained", type=Path, default=REPO / "pretrained.pt")
    p.add_argument("--out", type=Path, default=REPO / "figures_1m" / "unseen_6stage.json")
    p.add_argument("--merge", action="store_true", help="keep existing entries for runs whose checkpoint is missing")
    p.add_argument("--single", type=Path, default=None, help="evaluate one checkpoint and print the result")
    args = p.parse_args()
    torch.set_num_threads(1)

    if args.single is not None:
        res = eval_checkpoint(args.single)
        print(json.dumps(res))
        xs = [res[s]["max_x"] for s in STAGES]
        print(f"Test-4 mean x = {sum(res[s]['max_x'] for s in ['1-4', '3-1', '4-1', '5-1']) / 4:.1f}, "
              f"Held-out-6 mean x = {sum(xs) / 6:.1f}")
        return

    result = json.loads(args.out.read_text()) if (args.merge and args.out.exists()) else {}
    if args.pretrained.exists():
        result["pretrained"] = eval_checkpoint(args.pretrained)
    for ckpt in ("best.pt", "final.pt"):
        table = result.setdefault(ckpt, {})
        for method_dir in sorted(d for d in args.runs.iterdir() if d.is_dir()):
            for seed_dir in sorted(method_dir.glob("seed*")):
                path = seed_dir / ckpt
                if not path.exists():
                    continue
                seed = seed_dir.name.removeprefix("seed")
                table.setdefault(method_dir.name, {})[seed] = eval_checkpoint(path)
                print(f"{ckpt} {method_dir.name} seed {seed}: {table[method_dir.name][seed]}", flush=True)
    args.out.write_text(json.dumps(result, indent=1))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
