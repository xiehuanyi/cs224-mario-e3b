# Independent baseline check

This folder backs the paragraph "Independent baseline check" in Section 4 of the report. It checks that the DDQN
baseline in the main tables is not an artefact of the vectorised trainer (`vec_experiment.py`, 16 parallel
environments, batch 256).

## What was run

- The course's unmodified `DDQNAgent` from `ddqn.py`, one environment, trained from scratch for 10^6 decisions.
- Starter `train.py` hyperparameters: gamma 0.9, learning rate 2.5e-4, batch 32, replay buffer 30k (learning starts at
  5k), target sync every 2,000 steps, gradient clip 10. One difference: epsilon decays per step by 0.99995 (from 1.0,
  reaching 0.05 after about 60k steps) instead of 0.99999.
- Default training reward (`shaped=True`); life loss is stored as terminal, as in the starter.
- Continuous training: every episode starts at 1-1 and goes on until game over, as in the course `train.py`.
- Evaluation every 50k steps: the full game with the unmodified `play_game` (start at 1-1, 3 lives, as in
  `verify.py`), and one greedy episode on each of 1-1, 1-2, 1-3 and 2-1.
- Seeds 0, 1, 2.

## Result

| Seed | Cleared 1-2 at some evaluation | Stages cleared by the final checkpoint | Final full-game score |
|---|---|---|---|
| 0 | yes (first at 350k) | 2 | 38,800 |
| 1 | no | 1 | 21,600 |
| 2 | yes (first at 950k) | 1 | 20,700 |

Two of three seeds cleared Stage 1-2 at some evaluation and the final checkpoints cleared 1.33 stages on average,
in line with the vectorised DDQN baseline (2/3 and 1.00).

## Reproduce

Run from this folder (the starter files are imported from the repository root):

```sh
python train_baseline.py --seed 0 --steps 1000000 --continuous --tag cont --eval-every 50000
python train_baseline.py --seed 1 --steps 1000000 --continuous --tag cont --eval-every 50000
python train_baseline.py --seed 2 --steps 1000000 --continuous --tag cont --eval-every 50000
python summarize.py                        # prints the table above from results/*.csv
python ../verify.py results/ddqn_cont_1000k_seed0.pt   # official check of a final checkpoint
```

Each run took about 12 hours on one RTX 3070 Ti while other jobs shared the GPU. The CSV logs of our runs are in
`results/` (one row per evaluation); the checkpoints are not included.

| File | Role |
|---|---|
| `train_baseline.py` | Single-environment DDQN trainer with periodic evaluation |
| `evaluate.py` | Per-stage greedy evaluation and the full-game `play_game` evaluation |
| `summarize.py` | Computes the numbers quoted in the report from the CSV logs |
| `results/ddqn_cont_1000k_seed{0,1,2}.csv` | Evaluation logs of the three runs |
