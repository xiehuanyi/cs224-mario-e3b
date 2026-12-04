# CS224 Final Project: Lightweight E3B on Super Mario Bros

**Paper:** Mikael Henaff, Roberta Raileanu, Minqi Jiang, Tim Rocktäschel. **Exploration via Elliptical Episodic Bonuses (E3B)**. NeurIPS 2022 (`arXiv:2210.05805`).

We implement E3B's core contribution—a separate lightweight Inverse Dynamics Model (IDM) feature encoder $\phi(s) \in \mathbb{R}^{128}$ paired with an episodic elliptical novelty bonus $b(s_{t+1}) = \phi(s_{t+1})^\top C_t^{-1} \phi(s_{t+1})$ (Eq. 1, no square root) updated in $O(d^2)$ time via the Sherman–Morrison rank-1 formula—on top of the CS224 starter Double DQN (`ddqn.py`). All **66 runs (22 methods × 3 seeds `{2, 3, 5}` = 66M env steps)** are trained from scratch (`INIT = None`) under the exact same **1,000,000 environment step** budget on KAUST Ibex V100/A100 GPUs. Evaluation always uses the unmodified environment (`shaped=False`): the full game with `play_game` (exactly at 1M steps; intermediate evaluations stop a life after 250 steps without progress), the validation stages `1-3` and `2-1` (used to pick `best.pt`), and the test stages `1-4, 3-1, 4-1, 5-1` (Test-4), which are never used for any decision. Held-out-6 is the mean over all six non-training stages.

**Names used in the report** (`main_v1` on Overleaf): `E3B (Raw Paper Eq. 1)` = E3B-Raw, `E3B + L2-Norm & s0-Seed` = E3B-Norm, `E3B + L2 + Warmup/Anneal` = E3B-Sched (our final method), `Unseen-6` = Held-out-6, `Fresh Replay` / `rep_fresh` = recency-weighted replay. "Peak" and "Best Score" columns are the maximum over the 21 training-time evaluations and are therefore optimistic. "Late ExtRet" is the return under the default training reward on training episodes, not an evaluation return.

## 1. Standard `1-1` Protocol (33 Runs)

| Method | 1-2 Cleared | Peak Stages | Final Stages | Best Score (max over evals) | Late 2-1 X | Unseen-6 `final.pt` X | Late ExtRet | Final Loss |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `pretrained.pt` (ref) | 1/1 | 2.00 | 2.00 | 38,650 | 462 | 541.7 | — | — |
| **DDQN Baseline** | 2/3 | 1.67 ± 0.58 | 1.00 ± 0.00 | 33,850 ± 9,097 | **700 ± 135** | 577.6 | 5,633 ± 351 | 1.85 ± 0.17 |
| E3B (Raw Paper Eq. 1) | 0/3 | 1.00 ± 0.00 | 0.67 ± 0.58 | 23,183 ± 293 | 559 ± 108 | **582.3** | 5,399 ± 170 | 2.48 ± 0.13 |
| E3B + L2-Norm & $s_0$-Seed | 2/3 | 1.67 ± 0.58 | 1.00 ± 0.00 | 33,850 ± 7,824 | 547 ± 53 | 545.2 | 5,539 ± 6 | 2.18 ± 0.05 |
| **E3B + L2 + Warmup/Anneal ($\beta: 0.4 \to 0.05$)** | **3/3** | **2.00 ± 0.00** | **1.33 ± 0.58** | **39,450 ± 2,215** (s2: **42,000**) | 579 ± 135 | 481.6 | **5,685 ± 42** | **1.78 ± 0.03** |
| E3B + L2 Pareto ($\beta: 0.5 \to 0.20$) | 0/3 | 1.00 ± 0.00 | 1.00 ± 0.00 | 24,500 ± 1,153 | 594 ± 172 | 496.9 | 5,536 ± 190 | 1.83 ± 0.10 |
| Hybrid E3B ($\beta_{\text{rew}}: 0.3 \to 0.05$ + $Q_{\text{int}}$) | 1/3 | 1.33 ± 0.58 | 1.00 ± 0.00 | 28,617 ± 8,800 (s3: **38,750**) | 606 ± 73 | 513.9 | 5,489 ± 243 | 1.90 ± 0.09 |
| Decoupled E3B ($Q_{\text{int}}$, $\beta=1.0$) | 0/3 | 1.00 ± 0.00 | 1.00 ± 0.00 | 23,167 ± 1,595 | 595 ± 50 | 579.6 | 5,603 ± 58 | 1.82 ± 0.13 |
| Decoupled E3B ($Q_{\text{int}}$, $\beta: 2.5 \to 1.0$) | 1/3 | 1.33 ± 0.58 | 1.00 ± 0.00 | 28,300 ± 9,443 | 612 ± 81 | 524.4 | 5,639 ± 217 | 1.83 ± 0.12 |
| Ablation: Random Encoder (Fig. 6) | 0/3 | 1.00 ± 0.00 | 0.33 ± 0.58 | 24,317 ± 1,068 | 459 ± 114 | 346.9 | 5,361 ± 54 | 2.21 ± 0.08 |
| Ablation: Non-Episodic (Fig. 6) | 2/3 | 1.67 ± 0.58 | 1.33 ± 0.58 | 34,367 ± 8,719 | 346 ± 264 | 320.3 | 5,461 ± 271 | 1.78 ± 0.01 |
| Ablation: Q-Net Encoder (Fig. 6) | 1/3 | 1.33 ± 0.58 | 1.00 ± 0.00 | 29,367 ± 8,343 | 494 ± 42 | 378.8 | 5,349 ± 89 | 1.94 ± 0.02 |

## 2. Diagnostic Ablations: Reward, Discount & Replay (27 Runs, Unmodified Eval)

| Ablation | Method | 1st 1-1 (k) | Final Stages | Best Score (max over evals) | Late Train X | Late ExtRet (default reward) | Unseen-6 `best`/`final` | Final Loss |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **R1: Sparse (1000px)** | DDQN | — | 0.00 ± 0.00 | 467 ± 551 | 694 ± 151 | 800 ± 242 | 363.3 / 221.7 | 0.09 |
| **R1: Sparse (1000px)** | **E3B** | — | 0.00 ± 0.00 | **1,567 ± 379 (3.4×)** | **1,612 ± 158 (2.3×)** | **2,091 ± 228 (2.6×)** | **436.8 / 333.5** | 0.16 |
| **R2: Clip (`r/10`)** | DDQN | 217 ± 76 | **1.67 ± 0.58** | 34,433 ± 8,956 | 1,645 ± 16 | **6,019 ± 67** | **616.0 / 654.3** | **0.04** |
| **R2: Clip (`r/10`)** | **E3B** | **200 ± 50** | **1.67 ± 0.58** | **36,500 ± 11,607 (s3: 43,450!)** | **1,699 ± 63** | 5,967 ± 81 | 517.7 / 458.7 | 0.05 |
| **R3: DeathPen (`-75`)** | DDQN | 233 ± 29 | 1.00 ± 0.00 | **29,833 ± 7,995** | **1,611 ± 64** | **5,461 ± 121** | 618.1 / 408.9 | 2.16 |
| **R3: DeathPen (`-75`)** | **E3B** | **217 ± 58** | **1.33 ± 0.58** | 28,050 ± 8,287 | 1,601 ± 108 | 5,383 ± 170 | **661.2 / 567.4** | 2.24 |
| **Gamma (`0.97` vs `0.90`)** | DDQN | 417 ± 76 | 0.33 ± 0.58 | **24,167 ± 777** | **1,399 ± 126** | **4,902 ± 241** | **565.0 / 305.7** | 6.05 |
| **Gamma (`0.97` vs `0.90`)** | **E3B** | **333 ± 115** | **1.00 ± 0.00** | 22,200 ± 819 | 1,351 ± 125 | 4,804 ± 225 | 472.1 / 284.2 | **5.70** |
| **Replay (`τ=8k` fresh)** | **E3B** | 267 ± 29 | 1.00 ± 0.00 | 29,017 ± 10,814 (s5: **41,450**) | 1,615 ± 95 | 5,538 ± 65 | **736.3** / 437.6 | **1.74** |

- **CMDP Multi-Stage Control (6 Runs, `{1-1, 1-2, 4-1, 5-1}` $\to$ strictly unseen `1-3, 1-4, 2-1, 3-1`)**: On `best.pt`, `CMDP E3B` beats `CMDP DDQN` on strictly unseen 4-stage mean (`596.3` vs `555.2`) and clears Stage `5-1` (s3). On `final.pt`, `CMDP E3B` clears Stage `4-1` (s2, mean `4-1` x `3,132` vs `CMDP DDQN`'s `1,577` with `0` flags).
- **Top 4 Verified `verify.py` Scores**: `r2_clip_e3b/s3/best.pt` (**43,450**), `r2_clip_e3b/s2/final.pt` (**42,950**), `e3b_l2_anneal/s2/best.pt` (**42,000**), `rep_fresh_e3b/s5/best.pt` (**41,450**) — all clearing 2 full stages and beating `pretrained.pt` (38,650). All four are E3B variants, but note that 16 of the 22 configurations are E3B variants, so E3B had more chances.
- **Submission checkpoint**: `submission/final.pt` (`r2_clip_e3b`, seed 3 `best.pt`) verified with unmodified `verify.py`: `STAGES CLEARED: 2 | GAME SCORE: 43450`.
- **Full tables & 7 figures**: See `figures_1m/summary_1m.md`, `figures_1m/unseen_6stage.json`, and `figures_1m/*.png`.

## Files

| File | Role |
|---|---|
| `e3b.py` | Lightweight E3B (`LightweightEncoder`, `InverseDynamicsModel`, `EllipticalBonusTracker`, `VecE3BModule`, `LightweightQNet`, `E3BDDQNAgent`) + all 3 Fig. 6 ablations + unit tests (`python e3b.py`). |
| `vec_experiment.py` | GPU-accelerated 16-env CPU-GPU pipelined trainer (`ThreadedMarioVecEnv`, `GPUVecReplayBuffer`, zero-sync GPU `VecE3BModule`, decoupled `Q_int`, CMDP `--train-stages`, training-only `--reward-mode`, dynamic recency-weighted `--replay-int-tau`), saving checkpoints 100% compatible with unmodified `agent.py` and `verify.py`. |
| `experiment.py` | Single-env reference trainer (unmodified `DDQNAgent` / `E3BDDQNAgent`). |
| `ibex_submit_1m.slurm` | Wave 1 (`--array=0-17`, 18 runs): `ddqn`, `e3b`, `e3b_l2`, `e3b_random`, `e3b_nonepisodic`, `e3b_q_encoder`. |
| `ibex_submit_opt.slurm` | Wave 2 (`--array=0-8`, 9 runs): `e3b_l2_anneal`, `e3b_decoupled_b1`, `e3b_decoupled_b25`. |
| `ibex_submit_opt2.slurm` | Wave 3 (`--array=0-11`, 12 runs): `e3b_l2_pareto`, `e3b_hybrid`, `cmdp_ddqn`, `cmdp_e3b`. |
| `ibex_submit_ablate2.slurm` | Wave 4 (`--array=0-26`, 27 runs): 3 reward modes (`sparse`, `clip`, `death_pen`), `gamma=0.97`, and recency-weighted intrinsic replay (`tau=8000`). |
| `analyze_1m.py` | Computes 3-seed aggregate metrics across all 66 runs and generates `figures_1m/*.png` and `figures_1m/summary_1m.md`. |
| `eval_unseen6.py` | Held-out evaluation behind Test-4 and Held-out-6: plays every `best.pt` / `final.pt` once on 1-3, 1-4, 2-1, 3-1, 4-1, 5-1 with the training-time evaluator (`vec_experiment.evaluate_stage`) and writes `figures_1m/unseen_6stage.json`. Checked against the stored values for `pretrained.pt` and `submission/final.pt` (all 12 stage results identical). |
| `make_neurips_figures.py`, `make_slide_figures.py` | Report and slide figures from `runs_1m/` and `figures_1m/unseen_6stage.json`. |
| `baseline_check/` | Independent single-environment DDQN baseline (report, Section 4): trainer, evaluation, CSV logs and a summary script. See `baseline_check/README.md`. |
| `ddqn.py`, `agent.py`, `mario_env.py`, `verify.py`, `train.py` | Unmodified CS224 v1.1 starter-kit files. |
| `submission/final.pt` | Best verified E3B (`r2_clip_e3b`, seed 3 `best.pt`) checkpoint (`verify.py`: `STAGES CLEARED: 2, GAME SCORE: 43450`). |

## Setup & Sanity Checks

```sh
uv venv --python 3.13 .venv
source .venv/bin/activate
uv pip install --find-links wheels "nes-py==9.0.1+cs224f26.4" "gym-super-mario-bros==9.1.0" "gymnasium==1.4.0" "numpy==2.3.5" pillow matplotlib
uv pip install "torch==2.14.1" --index-url https://download.pytorch.org/whl/cu126

python mario_env.py
python ddqn.py
python e3b.py                       # Verifies Sherman-Morrison (<1e-11 err), tabular 1/(N+λ), all 4 modes & VecE3B speed
python verify.py pretrained.pt      # Baseline reference: STAGES CLEARED: 2, GAME SCORE: 38650
python verify.py submission/final.pt # Best verified E3B: STAGES CLEARED: 2, GAME SCORE: 43450
```

## Reproduce All 66 Runs (22 Methods × 3 Seeds @ 1M Steps)

On KAUST Ibex:
```sh
mkdir -p runs_1m/slurm_logs
sbatch ibex_submit_1m.slurm      # 18 runs: baseline + raw E3B + L2 + 3 Fig. 6 ablations
sbatch ibex_submit_opt.slurm     #  9 runs: L2+warmup/anneal + decoupled Q_int
sbatch ibex_submit_opt2.slurm    # 12 runs: Pareto anneal + hybrid + CMDP 4-stage control
sbatch ibex_submit_ablate2.slurm # 27 runs: 3 reward modes + gamma=0.97 + fresh intrinsic replay
```

Generate all 7 figures & summary tables:
```sh
python analyze_1m.py
```

Held-out evaluation (Test-4 / Held-out-6) of the saved checkpoints. The checkpoints of the 66 runs stay on the cluster (only `metrics.jsonl` and `config.json` are in this repo), so run this where they are:
```sh
python eval_unseen6.py                               # all runs_1m/<method>/seed<k>/{best,final}.pt + pretrained.pt
python eval_unseen6.py --single submission/final.pt  # one checkpoint
python make_neurips_figures.py                       # report figures -> figures_report/
```

Independent DDQN baseline check (single environment, starter hyperparameters): see `baseline_check/README.md`.
