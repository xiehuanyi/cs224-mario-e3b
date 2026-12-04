"""Summarise the independent baseline check from results/ddqn_cont_1000k_seed{0,1,2}.csv.

Run from this folder:  python summarize.py
Prints, per seed, whether the greedy policy cleared Stage 1-2 (two full-game stages) at some evaluation and how many
stages the final checkpoint cleared, then the totals quoted in the report (Section 4).
"""
import csv
from pathlib import Path

SEEDS = (0, 1, 2)
cleared_12, finals = 0, []
for s in SEEDS:
    with open(Path("results") / f"ddqn_cont_1000k_seed{s}.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    stages = [int(r["full_stages"]) for r in rows]
    first = next((int(r["step"]) for r in rows if int(r["full_stages"]) >= 2), None)
    cleared_12 += max(stages) >= 2
    finals.append(stages[-1])
    print(f"seed {s}: evaluations={len(rows)}, last step={rows[-1]['step']}, "
          f"cleared 1-2 at some evaluation={max(stages) >= 2} (first at {first}), final stages={stages[-1]}, "
          f"final score={rows[-1]['full_score']}")
print(f"seeds clearing 1-2 at some evaluation: {cleared_12}/{len(SEEDS)}; "
      f"mean stages cleared by the final checkpoint: {sum(finals) / len(finals):.2f}")
