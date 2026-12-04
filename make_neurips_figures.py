"""Generate NeurIPS-style publication vector PDF figures for the CS224 E3B Super Mario Bros report."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parent
ROOT = REPO / "runs_1m"
UNSEEN_JSON = REPO / "figures_1m" / "unseen_6stage.json"   # produced by eval_unseen6.py
OUT_DIR = REPO / "figures_report"                          # copy these PDFs into the Overleaf figures/ folder
OUT_DIR.mkdir(parents=True, exist_ok=True)

SEEDS = [2, 3, 5]
S6 = ["1-3", "1-4", "2-1", "3-1", "4-1", "5-1"]
S4P = ["1-4", "3-1", "4-1", "5-1"]

# Authentic NeurIPS publication styling (serif Times-like font, clean axes, no top/right spines)
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Nimbus Roman", "Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.85,
    "axes.edgecolor": "#333333",
    "axes.grid": True,
    "grid.color": "#D8DEE9",
    "grid.linewidth": 0.6,
    "grid.alpha": 0.7,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.size": 3.5,
    "ytick.major.size": 3.5,
    "legend.frameon": True,
    "legend.framealpha": 0.92,
    "legend.edgecolor": "#CBD5E1",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# Colorblind-safe NeurIPS palette
STYLE = {
    "ddqn":            ("DDQN (Baseline)",           "#3B4252", "--", 2.0),
    "e3b":             ("E3B (Raw Eq. 1)",           "#D55E00", ":",  2.0),
    "e3b_l2":          ("E3B + L2-Norm",             "#2B8A3E", "-.", 1.9),
    "e3b_l2_anneal":   ("E3B + L2 + Warmup/Anneal",  "#0072B2", "-",  2.3),
    "rep_fresh_e3b":   ("E3B + L2 + Fresh Replay",   "#009E73", "-",  2.0),
    "e3b_q_encoder":   ("Abl: Q-Net Encoder",        "#E69F00", "-.", 1.85),
    "e3b_random":      ("Abl: Random Encoder",       "#56B4E9", "-.", 1.85),
    "e3b_nonepisodic": ("Abl: Non-Episodic",         "#CC79A7", ":",  2.0),
    "r1_sparse_ddqn":  ("Sparse DDQN",               "#3B4252", "--", 2.1),
    "r1_sparse_e3b":   ("Sparse E3B (L2+Anneal)",    "#C92A2A", "-",  2.4),
    "cmdp_ddqn":       ("CMDP DDQN (4-stage)",       "#3B4252", "--", 2.1),
    "cmdp_e3b":        ("CMDP E3B (4-stage)",        "#0072B2", "-",  2.3),
}


def load_runs(methods: list[str]) -> dict[str, list[list[dict]]]:
    out = {}
    for m in methods:
        out[m] = [
            [json.loads(l) for l in (ROOT / m / f"seed{s}" / "metrics.jsonl").read_text().splitlines() if l.strip()]
            for s in SEEDS
        ]
    return out


def plot_curve(ax, data, methods: list[str], key: str, alpha_fill: float = 0.13):
    for m in methods:
        srows = data[m]
        step_sets = [{r["env_steps"] for r in rows if r.get(key) is not None} for rows in srows]
        if not all(step_sets):
            continue
        steps = sorted(set.intersection(*step_sets))
        arr = np.array([
            [{r["env_steps"]: float(r[key]) for r in rows if r.get(key) is not None}[st] for st in steps]
            for rows in srows
        ])
        mu = arr.mean(axis=0)
        sd = arr.std(axis=0, ddof=1)
        label, color, ls, lw = STYLE[m]
        xs = np.array(steps) / 1e6
        ax.plot(xs, mu, label=label, color=color, linestyle=ls, linewidth=lw)
        ax.fill_between(xs, mu - sd, mu + sd, color=color, alpha=alpha_fill, linewidth=0)


def save_both(fig, stem: str):
    fig.savefig(OUT_DIR / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.06)
    fig.savefig(OUT_DIR / f"{stem}.png", dpi=220, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def main():
    unseen = json.loads(UNSEEN_JSON.read_text())

    # ------------------------------------------------------------------
    # Fig 1: Main 1M-Step Evolution (Strict Identical Protocol, 1x3)
    # ------------------------------------------------------------------
    m_main = ["ddqn", "e3b", "e3b_l2", "e3b_l2_anneal", "rep_fresh_e3b"]
    d1 = load_runs(m_main)
    fig, axes = plt.subplots(1, 3, figsize=(11.8, 3.25))
    plot_curve(axes[0], d1, m_main, "stages_cleared")
    axes[0].set_title("(a) Full-Game Stages Cleared", fontsize=10.5, fontweight="bold")
    axes[0].set_ylabel("Stages Cleared (play_game)", fontsize=9.5)
    axes[0].set_ylim(-0.15, 2.25)
    axes[0].set_yticks([0, 1, 2])

    plot_curve(axes[1], d1, m_main, "train_ep_ext_ret")
    axes[1].set_title("(b) Online Training Extrinsic Return", fontsize=10.5, fontweight="bold")
    axes[1].set_ylabel("Mean Episode Return", fontsize=9.5)

    plot_curve(axes[2], d1, m_main, "heldout_2_1_x")
    axes[2].set_title("(c) Validation Stage 2-1 Max X", fontsize=10.5, fontweight="bold")
    axes[2].set_ylabel("Max X Distance (px)", fontsize=9.5)

    for ax in axes:
        ax.set_xlabel("Environment Steps (millions)", fontsize=9.5)
        ax.set_xlim(0, 1.0)
        ax.tick_params(labelsize=8.8)

    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=5, fontsize=8.4, bbox_to_anchor=(0.5, 1.06))
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    save_both(fig, "fig1_evolution")

    # ------------------------------------------------------------------
    # Fig 2: Core Component Ablations (Paper Fig. 6, 1x3)
    # ------------------------------------------------------------------
    m_abl = ["ddqn", "e3b", "e3b_q_encoder", "e3b_random", "e3b_nonepisodic"]
    d2 = load_runs(m_abl)
    fig, axes = plt.subplots(1, 3, figsize=(11.8, 3.25))
    plot_curve(axes[0], d2, m_abl, "stages_cleared")
    axes[0].set_title("(a) Full-Game Stages Cleared", fontsize=10.5, fontweight="bold")
    axes[0].set_ylabel("Stages Cleared", fontsize=9.5)
    axes[0].set_xlabel("Environment Steps (millions)", fontsize=9.5)
    axes[0].set_ylim(-0.15, 2.25)
    axes[0].set_yticks([0, 1, 2])

    plot_curve(axes[1], d2, m_abl, "heldout_2_1_x")
    axes[1].set_title("(b) Unseen Stage 2-1 Max X", fontsize=10.5, fontweight="bold")
    axes[1].set_ylabel("Max X Distance (px)", fontsize=9.5)
    axes[1].set_xlabel("Environment Steps (millions)", fontsize=9.5)

    bar_m = ["ddqn", "e3b", "e3b_q_encoder", "e3b_random", "e3b_nonepisodic"]
    bar_labels = ["DDQN\nBase", "Full\nE3B", "Q-Net\nEnc.", "Random\nEnc.", "Non-\nEpisodic"]
    b_means, b_stds = [], []
    for m in bar_m:
        sv = [np.mean([unseen["final.pt"][m][str(s)][st]["max_x"] for st in S6]) for s in SEEDS]
        b_means.append(np.mean(sv))
        b_stds.append(np.std(sv, ddof=1))
    bx = np.arange(len(bar_m))
    b_cols = [STYLE[m][1] for m in bar_m]
    bars = axes[2].bar(bx, b_means, yerr=b_stds, capsize=3.2, color=b_cols, alpha=0.88, width=0.62, edgecolor="#222222", linewidth=0.5)
    axes[2].axhline(b_means[1], color=STYLE["e3b"][1], linestyle=":", linewidth=1.1, alpha=0.75)
    for rect, mu, sd, idx in zip(bars, b_means, b_stds, range(len(bar_m))):
        tag = f"{mu:.0f}" if idx < 2 else f"{mu:.0f}\n({mu - b_means[1]:+.0f})"
        axes[2].text(rect.get_x() + rect.get_width()/2, mu + sd + 18, tag,
                     ha="center", va="bottom", fontsize=7.5, fontweight="bold" if idx == 1 else "normal")
    axes[2].set_title("(c) Unseen-6 Mean X (final.pt)", fontsize=10.5, fontweight="bold")
    axes[2].set_ylabel("6-Stage Mean Max X (px)", fontsize=9.5)
    axes[2].set_xticks(bx)
    axes[2].set_xticklabels(bar_labels, fontsize=8.3)
    axes[2].set_ylim(0, 815)
    axes[2].grid(axis="x", visible=False)

    for ax in axes:
        ax.tick_params(labelsize=8.6)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=5, fontsize=8.3, bbox_to_anchor=(0.5, 1.06))
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    save_both(fig, "fig2_ablations")

    # ------------------------------------------------------------------
    # Fig 3: Claims vs Reality — Sparse Milestone & CMDP Controls (1x3)
    # ------------------------------------------------------------------
    d3 = load_runs(["r1_sparse_ddqn", "r1_sparse_e3b", "cmdp_ddqn", "cmdp_e3b"])
    fig, axes = plt.subplots(1, 3, figsize=(11.8, 3.25))

    plot_curve(axes[0], d3, ["r1_sparse_ddqn", "r1_sparse_e3b"], "train_ep_max_x_mean", alpha_fill=0.18)
    axes[0].axhline(1000, color="#6C757D", linestyle=":", linewidth=1.2, label="1st milestone (1000 px)")
    axes[0].annotate("2.32× distance\n(1,612 vs 694 px)", xy=(0.78, 1650), xytext=(0.45, 1210),
                     arrowprops=dict(arrowstyle="->", color="#C92A2A", lw=1.0),
                     fontsize=7.9, color="#C92A2A", fontweight="bold",
                     bbox=dict(boxstyle="round,pad=0.22", fc="#FFF5F5", ec="#C92A2A", lw=0.6))
    axes[0].set_title("(a) Sparse 1000 px: Online Max X", fontsize=10.5, fontweight="bold")
    axes[0].set_ylabel("Mean Episode Max X (px)", fontsize=9.5)
    axes[0].set_xlabel("Environment Steps (millions)", fontsize=9.5)
    axes[0].legend(fontsize=7.6, loc="upper left")

    plot_curve(axes[1], d3, ["r1_sparse_ddqn", "r1_sparse_e3b"], "train_ep_ext_ret", alpha_fill=0.18)
    axes[1].annotate("2.61× true return\n(2,091 vs 800)", xy=(0.78, 2180), xytext=(0.42, 1340),
                     arrowprops=dict(arrowstyle="->", color="#C92A2A", lw=1.0),
                     fontsize=7.9, color="#C92A2A", fontweight="bold",
                     bbox=dict(boxstyle="round,pad=0.22", fc="#FFF5F5", ec="#C92A2A", lw=0.6))
    axes[1].set_title("(b) Sparse 1000 px: True Env Return", fontsize=10.5, fontweight="bold")
    axes[1].set_ylabel("Unmodified Env Return", fontsize=9.5)
    axes[1].set_xlabel("Environment Steps (millions)", fontsize=9.5)
    axes[1].legend(fontsize=7.6, loc="upper left")

    # Panel (c): CMDP 4-stage control comparison (grouped bars: Unseen-4 best/final + Seen 4-1 final)
    S4C = ["1-3", "1-4", "2-1", "3-1"]
    cats = ["Unseen-4\n(best.pt)", "Unseen-4\n(final.pt)", "Late 2-1\n(500k–1M)", "Late 3-1\n(500k–1M)"]
    def late_mean(m, k):
        return [np.mean([r[k] for r in rows if r["env_steps"] >= 500_000]) for rows in d3[m]]
    cmdp_d_vals = [
        [np.mean([unseen["best.pt"]["cmdp_ddqn"][str(s)][st]["max_x"] for st in S4C]) for s in SEEDS],
        [np.mean([unseen["final.pt"]["cmdp_ddqn"][str(s)][st]["max_x"] for st in S4C]) for s in SEEDS],
        late_mean("cmdp_ddqn", "heldout_2_1_x"),
        late_mean("cmdp_ddqn", "heldout_3_1_x"),
    ]
    cmdp_e_vals = [
        [np.mean([unseen["best.pt"]["cmdp_e3b"][str(s)][st]["max_x"] for st in S4C]) for s in SEEDS],
        [np.mean([unseen["final.pt"]["cmdp_e3b"][str(s)][st]["max_x"] for st in S4C]) for s in SEEDS],
        late_mean("cmdp_e3b", "heldout_2_1_x"),
        late_mean("cmdp_e3b", "heldout_3_1_x"),
    ]
    cx = np.arange(len(cats))
    cw = 0.36
    axes[2].bar(cx - cw/2, [np.mean(v) for v in cmdp_d_vals], cw, yerr=[np.std(v, ddof=1) for v in cmdp_d_vals],
                capsize=3.0, color="#3B4252", alpha=0.88, edgecolor="#222222", linewidth=0.5, label="CMDP DDQN")
    axes[2].bar(cx + cw/2, [np.mean(v) for v in cmdp_e_vals], cw, yerr=[np.std(v, ddof=1) for v in cmdp_e_vals],
                capsize=3.0, color="#0072B2", alpha=0.90, edgecolor="#222222", linewidth=0.5, label="CMDP E3B")
    axes[2].set_title("(c) Dense CMDP (4-Stage Train)", fontsize=10.5, fontweight="bold")
    axes[2].set_ylabel("Max X Distance (px)", fontsize=9.5)
    axes[2].set_xticks(cx)
    axes[2].set_xticklabels(cats, fontsize=8.1)
    axes[2].set_ylim(0, 960)
    axes[2].grid(axis="x", visible=False)
    axes[2].legend(fontsize=7.6, loc="upper left")

    for ax in axes:
        ax.tick_params(labelsize=8.6)
    fig.tight_layout()
    save_both(fig, "fig3_sparse_cmdp")

    # ------------------------------------------------------------------
    # Fig 4: Internal E3B Diagnostics (1x4 compact strip)
    # ------------------------------------------------------------------
    m_diag = ["ddqn", "e3b", "e3b_l2", "e3b_l2_anneal", "rep_fresh_e3b", "e3b_nonepisodic", "e3b_random"]
    d4 = load_runs(m_diag)
    fig, axes = plt.subplots(1, 4, figsize=(13.2, 2.95))
    panels = [
        ("idm_acc", "Action Accuracy", "(a) IDM Accuracy"),
        ("phi_norm", r"Mean $\|\phi(s)\|_2$", "(b) Embedding Norm Drift"),
        ("loss", "Smooth-L1 TD Loss", "(c) TD Loss (min: 1.74)"),
        ("q_mean", r"Mean Online $Q_{\mathrm{ext}}$", "(d) Q-Value Stability"),
    ]
    for ax, (key, ylab, title) in zip(axes, panels):
        plot_curve(ax, d4, m_diag, key, alpha_fill=0.11)
        ax.set_title(title, fontsize=10.0, fontweight="bold")
        ax.set_ylabel(ylab, fontsize=9.0)
        ax.set_xlabel("Env Steps (M)", fontsize=9.0)
        ax.set_xlim(0.05, 1.0)
        ax.tick_params(labelsize=8.3)
    axes[2].set_ylim(1.5, 5.4)
    seen = {}
    for ax in axes:
        for hh, ll in zip(*ax.get_legend_handles_labels()):
            if ll not in seen:
                seen[ll] = hh
    fig.legend(list(seen.values()), list(seen.keys()), loc="upper center", ncol=4, fontsize=8.1, bbox_to_anchor=(0.5, 1.11))
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    save_both(fig, "fig4_diagnostics")

    # ------------------------------------------------------------------
    # Fig 5: Matched-Pair DDQN vs E3B Across All 5 Single-Start Regimes (NO pretrained.pt!)
    # ------------------------------------------------------------------
    pairs = [
        ("Default\n(γ=0.90)", "ddqn", "e3b_l2_anneal"),
        ("R1: Sparse\n(1000 px)", "r1_sparse_ddqn", "r1_sparse_e3b"),
        ("R2: Clip\n(r/10)", "r2_clip_ddqn", "r2_clip_e3b"),
        ("R3: Death\n(−75)", "r3_death_ddqn", "r3_death_e3b"),
        ("γ=0.97\n(unclip)", "g97_ddqn", "g97_e3b"),
    ]
    all_pm = sorted({m for _, a, b in pairs for m in (a, b)})
    d5 = load_runs(all_pm)
    px = np.arange(len(pairs))
    pw = 0.37

    fig, axes = plt.subplots(1, 3, figsize=(11.8, 3.25))

    def draw_pair(ax, fn, title, ylabel, fmt="{:.1f}", ylim=None, show_badge=False):
        dm, ds, em, es = [], [], [], []
        for _, md, me in pairs:
            dv = [fn(md, i, d5[md][i]) for i in range(3)]
            ev = [fn(me, i, d5[me][i]) for i in range(3)]
            dm.append(np.mean(dv)); ds.append(np.std(dv, ddof=1))
            em.append(np.mean(ev)); es.append(np.std(ev, ddof=1))
        b1 = ax.bar(px - pw/2, dm, pw, yerr=ds, capsize=3.0, color="#4C566A", alpha=0.88,
                    edgecolor="#222222", linewidth=0.5, label="Matched DDQN")
        b2 = ax.bar(px + pw/2, em, pw, yerr=es, capsize=3.0, color="#0072B2", alpha=0.92,
                    edgecolor="#222222", linewidth=0.5, label="Matched E3B (L2+Anneal)")
        if show_badge:
            for i in range(len(pairs)):
                if em[i] > dm[i]:
                    ax.text(px[i] + pw/2, em[i] + es[i] + (ylim[1]*0.02 if ylim else 1.0),
                            r"$\mathbf{+}$", ha="center", va="bottom", fontsize=9.0, color="#0072B2")
        ax.set_title(title, fontsize=10.3, fontweight="bold")
        ax.set_ylabel(ylabel, fontsize=9.3)
        ax.set_xticks(px)
        ax.set_xticklabels([p[0] for p in pairs], fontsize=8.2)
        ax.grid(axis="x", visible=False)
        if ylim is not None:
            ax.set_ylim(*ylim)
        ax.tick_params(labelsize=8.6)

    draw_pair(axes[0], lambda m, i, r: r[-1]["game_score"] / 1e3,
              "(a) Final Full-Game Score (final.pt, 5/5 E3B)",
              "Game Score (thousands)", ylim=(0, 52), show_badge=True)
    draw_pair(axes[1], lambda m, i, r: r[-1]["stages_cleared"],
              "(b) Final Stages Cleared (final.pt)",
              "Stages Cleared", ylim=(0, 2.45), show_badge=False)
    draw_pair(axes[2], lambda m, i, r: np.mean([unseen["final.pt"][m][str(SEEDS[i])][st]["max_x"] for st in S4P]),
              "(c) Pure Test-4 Mean X (final.pt, 4/5 E3B)",
              "Mean Max X (px)", ylim=(0, 980), show_badge=True)

    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, fontsize=8.8, bbox_to_anchor=(0.5, 1.05))
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    save_both(fig, "fig5_diag_pairs")

    print("Generated all 5 NeurIPS-style vector PDF figures in", OUT_DIR)


if __name__ == "__main__":
    main()
