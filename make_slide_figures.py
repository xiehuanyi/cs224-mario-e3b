"""Generate classic academic crimson-and-white vector PDF figures + clean E3B paper crops for Beamer slides."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parent
ROOT = REPO / "runs_1m"
UNSEEN_JSON = REPO / "figures_1m" / "unseen_6stage.json"   # produced by eval_unseen6.py
PAPER_PDF = REPO / "paper" / "e3b_neurips2022.pdf"         # the E3B paper PDF (not included in the repo)
OUT_DIR = REPO / "slides" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SEEDS = [2, 3, 5]
S6 = ["1-3", "1-4", "2-1", "3-1", "4-1", "5-1"]
S4P = ["1-4", "3-1", "4-1", "5-1"]

# Academic serif typography matching LaTeX mathpazo (Palatino) / classic journals
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Nimbus Roman", "Times New Roman", "P052", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.9,
    "axes.edgecolor": "#2D3748",
    "axes.facecolor": "#FFFFFF",
    "figure.facecolor": "#FFFFFF",
    "axes.grid": True,
    "grid.color": "#E2E8F0",
    "grid.linewidth": 0.65,
    "grid.alpha": 0.85,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.color": "#2D3748",
    "ytick.color": "#2D3748",
    "legend.frameon": True,
    "legend.framealpha": 0.95,
    "legend.edgecolor": "#CBD5E1",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# Classic Academic Crimson-White-Slate Palette
CRIMSON = "#8C1515"       # Primary E3B / Ours
CRIMSON_LIGHT = "#C53030" # Secondary E3B
CHARCOAL = "#2D3748"      # Matched DDQN Baseline
SLATE = "#718096"         # Muted reference
AMBER = "#B45309"         # Warm academic gold-brown
TEAL = "#1F6F78"          # Muted academic slate-teal (only when >=4 lines need distinct hues)
PLUM = "#6B3FA0"          # Muted academic plum for Non-Episodic

STYLE = {
    "ddqn":            ("DDQN (Baseline)",           CHARCOAL,      "--", 2.15),
    "e3b":             ("E3B (Raw Eq. 1)",           AMBER,         ":",  2.15),
    "e3b_l2":          ("E3B + L2-Norm",             TEAL,          "-.", 2.0),
    "e3b_l2_anneal":   ("E3B + L2 + Warmup/Anneal",  CRIMSON,       "-",  2.6),
    "rep_fresh_e3b":   ("E3B + L2 + Fresh Replay",   "#9B2C2C",     "-.", 2.1),
    "e3b_q_encoder":   ("Abl: Q-Net Encoder",        AMBER,         "-.", 1.95),
    "e3b_random":      ("Abl: Random Encoder",       SLATE,         "-.", 1.95),
    "e3b_nonepisodic": ("Abl: Non-Episodic",         PLUM,          ":",  2.1),
    "r1_sparse_ddqn":  ("Sparse DDQN",               CHARCOAL,      "--", 2.3),
    "r1_sparse_e3b":   ("Sparse E3B (L2+Anneal)",    CRIMSON,       "-",  2.75),
}


def load_runs(methods: list[str]) -> dict[str, list[list[dict]]]:
    return {
        m: [
            [json.loads(l) for l in (ROOT / m / f"seed{s}" / "metrics.jsonl").read_text().splitlines() if l.strip()]
            for s in SEEDS
        ]
        for m in methods
    }


def plot_curve(ax, data, methods: list[str], key: str, alpha_fill: float = 0.14):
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


def crop_paper_figures():
    """Render high-DPI clean crops of Figure 1 (p.3) and Figure 3 (p.5) from Henaff et al. (NeurIPS 2022)."""
    tmp = Path("/tmp/e3b_slide_crops")
    tmp.mkdir(parents=True, exist_ok=True)
    # Page 3: Figure 1
    subprocess.run(["pdftoppm", "-png", "-r", "260", "-f", "3", "-l", "3", str(PAPER_PDF), str(tmp / "pg3")], check=True)
    p3_file = sorted(tmp.glob("pg3*.png"))[0]
    im3 = Image.open(p3_file)
    w, h = im3.size
    # Figure 1 curves band on page 3 (MiniGrid-N10-S10-v0)
    crop1 = im3.crop((int(w * 0.16), int(h * 0.558), int(w * 0.84), int(h * 0.718)))
    crop1.save(OUT_DIR / "paper_fig1.png", optimize=True)

    # Page 5: Figure 3 (Overview of E3B ellipses)
    subprocess.run(["pdftoppm", "-png", "-r", "260", "-f", "5", "-l", "5", str(PAPER_PDF), str(tmp / "pg5")], check=True)
    p5_file = sorted(tmp.glob("pg5*.png"))[0]
    im5 = Image.open(p5_file)
    w, h = im5.size
    crop3 = im5.crop((int(w * 0.16), int(h * 0.082), int(w * 0.84), int(h * 0.375)))
    crop3.save(OUT_DIR / "paper_fig3.png", optimize=True)
    print("Cropped paper_fig1.png and paper_fig3.png at 260 DPI")


def main():
    crop_paper_figures()
    unseen = json.loads(UNSEEN_JSON.read_text())

    # ------------------------------------------------------------------
    # Slide 8: DDQN vs E3B+L2+Anneal (+ Raw E3B context) Learning Curves (1x3)
    # ------------------------------------------------------------------
    m_s8 = ["ddqn", "e3b", "e3b_l2_anneal"]
    d8 = load_runs(m_s8)
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.05))
    plot_curve(axes[0], d8, m_s8, "stages_cleared", alpha_fill=0.14)
    axes[0].set_title("(a) Full-Game Stages Cleared", fontsize=11, fontweight="bold", color="#1A202C")
    axes[0].set_ylabel("Stages Cleared", fontsize=9.8)
    axes[0].set_ylim(-0.12, 2.28); axes[0].set_yticks([0, 1, 2])

    plot_curve(axes[1], d8, m_s8, "train_ep_ext_ret", alpha_fill=0.14)
    axes[1].set_title("(b) Online Extrinsic Return", fontsize=11, fontweight="bold", color="#1A202C")
    axes[1].set_ylabel("Mean Episode Return", fontsize=9.8)

    plot_curve(axes[2], d8, m_s8, "heldout_2_1_x", alpha_fill=0.14)
    axes[2].set_title("(c) Validation Stage 2-1 Max X", fontsize=11, fontweight="bold", color="#1A202C")
    axes[2].set_ylabel("Max X Distance (px)", fontsize=9.8)

    for ax in axes:
        ax.set_xlabel("Env Steps (millions)", fontsize=9.6)
        ax.set_xlim(0, 1.0); ax.tick_params(labelsize=9.0)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, fontsize=9.2, bbox_to_anchor=(0.5, 1.08))
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(OUT_DIR / "fig1_evolution_slide.pdf", bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)

    # ------------------------------------------------------------------
    # Slide 10: Sparse 1000 px Reward — 2-panel hero figure (1x2)
    # ------------------------------------------------------------------
    d10 = load_runs(["r1_sparse_ddqn", "r1_sparse_e3b"])
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.45))

    plot_curve(axes[0], d10, ["r1_sparse_ddqn", "r1_sparse_e3b"], "train_ep_max_x_mean", alpha_fill=0.18)
    axes[0].axhline(1000, color=SLATE, linestyle=":", linewidth=1.35, label="1st milestone (1,000 px)")
    axes[0].annotate("2.32× distance\n1,612 vs 694 px\n(p = 0.0019)",
                     xy=(0.78, 1650), xytext=(0.45, 1110),
                     arrowprops=dict(arrowstyle="->", color=CRIMSON, lw=1.2),
                     fontsize=8.7, color=CRIMSON, fontweight="bold",
                     bbox=dict(boxstyle="round,pad=0.28", fc="#FAF2F2", ec=CRIMSON, lw=0.8))
    axes[0].set_title("(a) Online Episode Mean Max X", fontsize=11.5, fontweight="bold")
    axes[0].set_ylabel("Mean Max X Distance (px)", fontsize=10.2)
    axes[0].set_xlabel("Environment Steps (millions)", fontsize=10.0)
    axes[0].legend(fontsize=8.5, loc="upper left")

    plot_curve(axes[1], d10, ["r1_sparse_ddqn", "r1_sparse_e3b"], "train_ep_ext_ret", alpha_fill=0.18)
    axes[1].annotate("2.61× true return\n2,091 vs 800\n(p = 0.0026)",
                     xy=(0.78, 2180), xytext=(0.44, 1210),
                     arrowprops=dict(arrowstyle="->", color=CRIMSON, lw=1.2),
                     fontsize=8.7, color=CRIMSON, fontweight="bold",
                     bbox=dict(boxstyle="round,pad=0.28", fc="#FAF2F2", ec=CRIMSON, lw=0.8))
    axes[1].set_title("(b) True Unmodified Env Return", fontsize=11.5, fontweight="bold")
    axes[1].set_ylabel("Mean Extrinsic Return", fontsize=10.2)
    axes[1].set_xlabel("Environment Steps (millions)", fontsize=10.0)
    axes[1].legend(fontsize=8.5, loc="upper left")

    for ax in axes:
        ax.set_xlim(0.05, 1.0); ax.tick_params(labelsize=9.2)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig3_sparse_slide.pdf", bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)

    # ------------------------------------------------------------------
    # Slide 11: Paper Fig. 6 Core Component Ablations (1x2 clean slide layout)
    # ------------------------------------------------------------------
    bar_m = ["e3b", "e3b_q_encoder", "e3b_random", "e3b_nonepisodic"]
    bar_labels = ["Full E3B\n(Raw Eq. 1)", "No IDM\n(Q-Encoder)", "Frozen\nRandom Enc.", "Non-Episodic\n(Lifetime C)"]
    b_cols = [CRIMSON, AMBER, SLATE, PLUM]
    p_tags = ["ref.", "p = 0.23\n(n.s.)", "p = 0.12\n(n.s.)", "p = 0.027\n(sig. *)"]
    p4_tags = ["ref.", "p = 0.26\n(n.s.)", "p = 0.15\n(n.s.)", "p = 0.022\n(sig. *)"]

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.45))
    for ax, stgs, title, tags in [
        (axes[0], S6, "(a) Unseen-6 Mean X (final.pt)", p_tags),
        (axes[1], S4P, "(b) Pure Test-4 Mean X (final.pt)", p4_tags),
    ]:
        mus, sds = [], []
        for m in bar_m:
            sv = [np.mean([unseen["final.pt"][m][str(s)][st]["max_x"] for st in stgs]) for s in SEEDS]
            mus.append(np.mean(sv)); sds.append(np.std(sv, ddof=1))
        bx = np.arange(len(bar_m))
        bars = ax.bar(bx, mus, yerr=sds, capsize=4.0, color=b_cols, alpha=0.9, width=0.58,
                      edgecolor="#1A202C", linewidth=0.7)
        ax.axhline(mus[0], color=CRIMSON, linestyle=":", linewidth=1.2, alpha=0.8, zorder=1)
        for i, (rect, mu, sd, tag) in enumerate(zip(bars, mus, sds, tags)):
            delta = "" if i == 0 else f" ({mu-mus[0]:+.0f})"
            ax.text(rect.get_x() + rect.get_width()/2, mu + sd + 16,
                    f"{mu:.0f}{delta}\n{tag}",
                    ha="center", va="bottom", fontsize=7.9,
                    fontweight="bold" if i in (0, 3) else "normal",
                    color=CRIMSON if i == 0 else (PLUM if i == 3 else "#2D3748"),
                    bbox=dict(boxstyle="round,pad=0.08", fc="white", ec="none", alpha=0.84),
                    zorder=4)
        ax.set_title(title, fontsize=11.2, fontweight="bold")
        ax.set_ylabel("Mean Max X Distance (px)", fontsize=10.0)
        ax.set_xticks(bx); ax.set_xticklabels(bar_labels, fontsize=8.8)
        ax.set_ylim(0, 900); ax.grid(axis="x", visible=False); ax.tick_params(labelsize=9.0)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig2_ablations_slide.pdf", bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)

    # ------------------------------------------------------------------
    # Slide 12: Internal Diagnostics (1x4 strip, crimson palette)
    # ------------------------------------------------------------------
    m_diag = ["ddqn", "e3b", "e3b_l2", "e3b_l2_anneal", "rep_fresh_e3b"]
    d12 = load_runs(m_diag)
    fig, axes = plt.subplots(1, 4, figsize=(12.2, 2.75))
    for ax, (key, ylab, title) in zip(axes, [
        ("phi_norm", r"Mean $\|\phi(s)\|_2$", "(a) Norm Drift (50.6 vs 1.0)"),
        ("idm_acc", "Action Accuracy", "(b) IDM Accuracy"),
        ("loss", "Smooth-L1 TD Loss", "(c) TD Loss (min: 1.74)"),
        ("q_mean", r"Mean Online $Q_{\mathrm{ext}}$", "(d) Q-Value Stability"),
    ]):
        plot_curve(ax, d12, m_diag, key, alpha_fill=0.11)
        ax.set_title(title, fontsize=9.9, fontweight="bold")
        ax.set_ylabel(ylab, fontsize=9.0)
        ax.set_xlabel("Env Steps (M)", fontsize=8.8)
        ax.set_xlim(0.05, 1.0); ax.tick_params(labelsize=8.3)
    axes[2].set_ylim(1.5, 5.4)
    seen = {}
    for ax in axes:
        for hh, ll in zip(*ax.get_legend_handles_labels()):
            if ll not in seen: seen[ll] = hh
    fig.legend(list(seen.values()), list(seen.keys()), loc="upper center", ncol=5, fontsize=8.3, bbox_to_anchor=(0.5, 1.11))
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    fig.savefig(OUT_DIR / "fig4_diagnostics_slide.pdf", bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)

    # ------------------------------------------------------------------
    # Slide 13: Pareto Frontier Scatter (Peak Full-Game Score vs Unseen-6 final.pt X)
    # ------------------------------------------------------------------
    pts = [
        ("e3b_l2_anneal",     "L2+Anneal (0.4→0.05)\n[3/3 clear 1-2]", CRIMSON,  "o", (-40, -30)),
        ("e3b_l2_pareto",     "Pareto (0.5→0.20)\n[0/3]",              AMBER,    "s", (  9, -18)),
        ("e3b_hybrid",        "Hybrid (rew+Q_int)\n[1/3]",             PLUM,     "D", ( 10, -21)),
        ("e3b_decoupled_b25", "Decoupled (2.5→1)\n[1/3]",              TEAL,     "^", (  9,  10)),
        ("e3b_decoupled_b1",  "Decoupled (b=1.0)\n[0/3]",              "#2B6CB0","v", (  9, -22)),
        ("e3b",               "Raw E3B (b=1.5)\n[0/3]",                SLATE,    "P", (  9,  11)),
        ("ddqn",              "DDQN Baseline\n[2/3]",                  CHARCOAL, "*", (  9,   8)),
    ]
    d13 = load_runs([p[0] for p in pts])
    fig, ax = plt.subplots(figsize=(5.1, 3.65))
    for m, lbl, col, mk, offset in pts:
        sc = [max(r["game_score"] for r in rows)/1e3 for rows in d13[m]]
        u6 = [np.mean([unseen["final.pt"][m][str(s)][st]["max_x"] for st in S6]) for s in SEEDS]
        ms_ = 160 if mk == "*" else 85
        ax.errorbar(np.mean(sc), np.mean(u6), xerr=np.std(sc, ddof=1)/np.sqrt(3),
                    yerr=np.std(u6, ddof=1)/np.sqrt(3), fmt="none", ecolor=col, alpha=0.40, lw=1.15)
        ax.scatter(np.mean(sc), np.mean(u6), s=ms_, c=col, marker=mk, edgecolor="#1A202C", linewidth=0.7, zorder=5)
        ax.annotate(lbl, (np.mean(sc), np.mean(u6)), xytext=offset, textcoords="offset points",
                    fontsize=7.3, color=col, fontweight="bold" if m in ("e3b_l2_anneal","ddqn") else "normal",
                    bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.78),
                    arrowprops=dict(arrowstyle="-", color=col, lw=0.6, alpha=0.6) if m in ("e3b","e3b_decoupled_b1","e3b_hybrid","e3b_decoupled_b25") else None,
                    zorder=6)
    # Dashed frontier guide connecting Raw E3B -> Decoupled b1 -> DDQN -> Anneal
    ax.plot([23.18, 28.30, 39.45], [582.3, 524.4, 481.6], color=CRIMSON, linestyle="--", lw=1.1, alpha=0.55, label="E3B trade-off frontier")
    ax.set_xlabel("Peak Full-Game Score (thousands, 3-seed mean)", fontsize=9.6)
    ax.set_ylabel("Unseen-6 Mean X (final.pt, px)", fontsize=9.6)
    ax.set_title("Exploitation vs. Zero-Shot Trade-Off", fontsize=10.8, fontweight="bold")
    ax.set_xlim(19.5, 44.5); ax.set_ylim(430, 640)
    ax.legend(fontsize=7.8, loc="lower left")
    ax.tick_params(labelsize=8.6)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig6_pareto_slide.pdf", bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)

    # ------------------------------------------------------------------
    # Slide 14: Matched-Pair DDQN vs E3B Across All 5 Regimes (1x3, crimson palette)
    # ------------------------------------------------------------------
    pairs = [
        ("Default\n(γ=0.90)", "ddqn", "e3b_l2_anneal"),
        ("R1: Sparse\n(1000 px)", "r1_sparse_ddqn", "r1_sparse_e3b"),
        ("R2: Clip\n(r/10)", "r2_clip_ddqn", "r2_clip_e3b"),
        ("R3: Death\n(−75)", "r3_death_ddqn", "r3_death_e3b"),
        ("γ=0.97\n(unclip)", "g97_ddqn", "g97_e3b"),
    ]
    d14 = load_runs(sorted({m for _, a, b in pairs for m in (a, b)}))
    px = np.arange(len(pairs)); pw = 0.37
    fig, axes = plt.subplots(1, 3, figsize=(11.6, 3.05))
    for ax, fn, title, ylab, ylim, badge in [
        (axes[0], lambda m,i,r: r[-1]["game_score"]/1e3, "(a) Final Score (final.pt, 5/5 E3B)", "Game Score (k)", (0, 52), True),
        (axes[1], lambda m,i,r: r[-1]["stages_cleared"], "(b) Final Stages Cleared (final.pt)", "Stages Cleared", (0, 2.45), False),
        (axes[2], lambda m,i,r: np.mean([unseen["final.pt"][m][str(SEEDS[i])][st]["max_x"] for st in S4P]),
         "(c) Pure Test-4 X (final.pt, 4/5 E3B)", "Mean Max X (px)", (0, 990), True),
    ]:
        dm, ds, em, es = [], [], [], []
        for _, md, me in pairs:
            dv = [fn(md, i, d14[md][i]) for i in range(3)]
            ev = [fn(me, i, d14[me][i]) for i in range(3)]
            dm.append(np.mean(dv)); ds.append(np.std(dv, ddof=1))
            em.append(np.mean(ev)); es.append(np.std(ev, ddof=1))
        ax.bar(px - pw/2, dm, pw, yerr=ds, capsize=3.0, color=CHARCOAL, alpha=0.88,
               edgecolor="#1A202C", lw=0.55, label="Matched DDQN")
        ax.bar(px + pw/2, em, pw, yerr=es, capsize=3.0, color=CRIMSON, alpha=0.92,
               edgecolor="#1A202C", lw=0.55, label="Matched E3B (L2+Anneal)")
        if badge:
            for i in range(len(pairs)):
                if em[i] > dm[i]:
                    ax.text(px[i]+pw/2, em[i]+es[i]+ylim[1]*0.02, r"$\mathbf{+}$",
                            ha="center", va="bottom", fontsize=9.2, color=CRIMSON)
        ax.set_title(title, fontsize=10.3, fontweight="bold")
        ax.set_ylabel(ylab, fontsize=9.4)
        ax.set_xticks(px); ax.set_xticklabels([p[0] for p in pairs], fontsize=8.3)
        ax.set_ylim(*ylim); ax.grid(axis="x", visible=False); ax.tick_params(labelsize=8.6)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, fontsize=9.0, bbox_to_anchor=(0.5, 1.07))
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(OUT_DIR / "fig5_diag_pairs_slide.pdf", bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)

    print("Generated all slide figures in", OUT_DIR)


if __name__ == "__main__":
    main()
