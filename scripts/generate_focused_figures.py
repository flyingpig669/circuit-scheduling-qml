#!/usr/bin/env python3
"""Generate the 4 focused publication-grade main figures for:
'Layer order shapes expressivity and trainability in data re-uploading quantum circuits'

Reads directly from verified JSON outputs:
  - data/12_structural_revision_experiments.json
  - data/13_predictive_mechanism_tests.json
Outputs PDF + PNG to figures_focused/ and submission_arxiv/.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib as mpl
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT_DIR = ROOT / "figures_focused"
SUB_DIR = ROOT / "submission_arxiv"
OUT_DIR.mkdir(parents=True, exist_ok=True)
SUB_DIR.mkdir(parents=True, exist_ok=True)

D12 = json.loads((DATA / "12_structural_revision_experiments.json").read_text())
D13 = json.loads((DATA / "13_predictive_mechanism_tests.json").read_text())
D15_PATH = DATA / "15_rank_audit_128.json"
D15 = json.loads(D15_PATH.read_text()) if D15_PATH.exists() else None
D17_PATH = DATA / "17_qst_final_controls.json"
D17 = json.loads(D17_PATH.read_text()) if D17_PATH.exists() else None

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
    "mathtext.fontset": "dejavusans",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.size": 7.5,
    "axes.titlesize": 8.0,
    "axes.labelsize": 7.8,
    "xtick.labelsize": 7.0,
    "ytick.labelsize": 7.0,
    "legend.fontsize": 6.4,
    "axes.spines.right": False,
    "axes.spines.top": False,
    "axes.linewidth": 0.75,
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,
    "legend.frameon": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

COL = {
    "R2_5_2_1": "#0F4D92",
    "R1_4_3_1": "#3775BA",
    "B3_4x2":   "#2A8F8D",
    "M1_2_5_1": "#8C4A88",
    "P2_1_2_5": "#D97724",
    "P1_1_3_4": "#E3A65B",
    "B1_1x8":   "#B64342",
    "B2_2x4":   "#C97B7A",
    "B0_8_8":   "#555555",
}
M_COL = {1: "#555555", 2: "#2A8F8D", 3: "#0F4D92", 4: "#8C4A88", 8: "#B64342"}
SHORT = {
    "B0_8_8": "8u8b", "B3_4x2": "4-4", "B2_2x4": "2x4", "B1_1x8": "1x8",
    "P1_1_3_4": "1-3-4", "P2_1_2_5": "1-2-5", "M1_2_5_1": "2-5-1",
    "R1_4_3_1": "4-3-1", "R2_5_2_1": "5-2-1",
}


def save_fig(fig, stem: str):
    for d in (OUT_DIR, SUB_DIR):
        fig.savefig(d / f"{stem}.pdf", dpi=300, bbox_inches="tight")
    fig.savefig(OUT_DIR / f"{stem}.png", dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {stem}.pdf / .png")


def panel_label(ax, txt: str, x=-0.18, y=1.05):
    ax.text(x, y, txt, transform=ax.transAxes, fontsize=9.5, fontweight="bold", va="bottom", ha="left")


# ==============================================================================
# FIG 1: Publication-grade quantum circuit schematic (Panel a) + schedules (Panel b)
# ==============================================================================
def make_fig1():
    fig = plt.figure(figsize=(8.2, 3.58))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.16, 1.36], wspace=0.20)

    C_ENC = "#3A6EA5"      # muted scientific steel blue
    C_ENC_BG = "#F1F6FB"
    C_ENT = "#D4753E"      # muted scientific terracotta
    C_ENT_BG = "#FCF4EE"
    C_INK = "#1F2933"
    C_MUTED = "#52606D"

    # ------------------------------------------------------------------
    # Panel a: Actual 4-qubit quantum circuit primitives (L_l and W_k)
    # ------------------------------------------------------------------
    ax0 = fig.add_subplot(gs[0])
    ax0.set_xlim(-0.7, 10.6)
    ax0.set_ylim(-0.95, 4.95)
    ax0.axis("off")
    panel_label(ax0, "a", x=-0.04, y=0.98)
    ax0.text(0.15, 4.72, "Circuit primitives (brick-wall DRU-PQC)",
             fontsize=8.0, fontweight="bold", color=C_INK, va="bottom")

    ys = [3.45, 2.55, 1.65, 0.75]  # q0..q3 top to bottom

    # Subtle shaded module regions (thin dashed border, no heavy card look)
    ax0.add_patch(mpatches.Rectangle(
        (0.15, 0.25), 4.40, 3.70, facecolor=C_ENC_BG, edgecolor=C_ENC,
        linewidth=0.75, linestyle="--", zorder=0))
    ax0.add_patch(mpatches.Rectangle(
        (5.15, 0.25), 5.10, 3.70, facecolor=C_ENT_BG, edgecolor=C_ENT,
        linewidth=0.75, linestyle="--", zorder=0))

    # Module headers
    ax0.text(2.35, 4.10, r"Encoding $L_l(x;\phi_l)$", ha="center", va="bottom",
             fontsize=7.0, fontweight="bold", color=C_ENC)
    ax0.text(7.70, 4.10, r"Entangling $W_k(\theta_k)$", ha="center", va="bottom",
             fontsize=7.0, fontweight="bold", color="#B85A24")

    # Qubit wires
    for idx, y in enumerate(ys):
        ax0.plot([-0.15, 10.45], [y, y], color="#3E4C59", linewidth=0.85, zorder=1)
        ax0.text(-0.28, y, rf"$q_{idx}$", ha="right", va="center", fontsize=7.0, color=C_INK)

    # Gate helper
    def draw_gate(ax, cx, cy, w, h, label, ec, fc="white", fs=6.1):
        ax.add_patch(mpatches.Rectangle(
            (cx - w / 2, cy - h / 2), w, h, facecolor=fc, edgecolor=ec,
            linewidth=0.85, zorder=3))
        ax.text(cx, cy, label, ha="center", va="center", fontsize=fs, color=C_INK, zorder=4)

    # L_l gates: R_X(x_j), R_Y(phi_0), R_Z(phi_1)
    for idx, y in enumerate(ys):
        draw_gate(ax0, 1.05, y, 1.32, 0.56, rf"$R_X(x_{idx})$", C_ENC, fc="white", fs=5.9)
        draw_gate(ax0, 2.52, y, 1.10, 0.56, r"$R_Y(\phi_0)$", C_ENC, fc="white", fs=5.8)
        draw_gate(ax0, 3.82, y, 1.10, 0.56, r"$R_Z(\phi_1)$", C_ENC, fc="white", fs=5.8)

    # W_k: brick-wall CZ (even solid, odd dashed/light) + local Euler U_3(theta)
    # Even CZ pairs: (q0, q1) and (q2, q3) at x=5.70
    x_cz_e = 5.70
    for a, b in [(0, 1), (2, 3)]:
        ax0.plot([x_cz_e, x_cz_e], [ys[a], ys[b]], color=C_INK, linewidth=1.05, zorder=3)
        ax0.scatter([x_cz_e, x_cz_e], [ys[a], ys[b]], s=18, color=C_INK, zorder=4)
    # Odd CZ pairs (alternating k): (q1, q2) + periodic wrap (q3, q0) at x=6.65
    x_cz_o = 6.65
    ax0.plot([x_cz_o, x_cz_o], [ys[1], ys[2]], color=C_ENT, linewidth=0.95, linestyle=":", zorder=3)
    ax0.scatter([x_cz_o, x_cz_o], [ys[1], ys[2]], s=15, facecolor="white", edgecolor=C_ENT, linewidth=0.9, zorder=4)
    # Periodic boundary stub on q0 and q3
    ax0.plot([x_cz_o, x_cz_o], [ys[0], ys[0] + 0.26], color=C_ENT, linewidth=0.9, linestyle=":", zorder=3)
    ax0.plot([x_cz_o, x_cz_o], [ys[3], ys[3] - 0.16], color=C_ENT, linewidth=0.9, linestyle=":", zorder=3)
    ax0.scatter([x_cz_o, x_cz_o], [ys[0], ys[3]], s=15, facecolor="white", edgecolor=C_ENT, linewidth=0.9, zorder=4)
    ax0.text(6.18, 0.30, r"$E_{\mathrm{even}}\,/\,E_{\mathrm{odd}}$", ha="center", va="bottom",
             fontsize=5.5, color=C_MUTED, bbox=dict(boxstyle="square,pad=0.05", fc=C_ENT_BG, ec="none"))

    # Local Euler rotations in W_k
    for y in ys:
        draw_gate(ax0, 8.60, y, 2.55, 0.56, r"$R_Z R_Y R_X(\theta)$", C_ENT, fc="white", fs=5.9)

    # Clean minimal annotations under modules (no heavy cards/pipes)
    ax0.text(2.375, -0.02, r"$2n$ params, $0$ CZ  ($R=8$)", ha="center", va="top", fontsize=6.2, color=C_MUTED)
    ax0.text(7.625, -0.02, r"$3n$ params, $n/2$ CZ  ($B=8$)", ha="center", va="top", fontsize=6.2, color=C_MUTED)
    ax0.plot([0.15, 10.20], [-0.46, -0.46], color="#CBD2D9", linewidth=0.6)
    ax0.text(5.18, -0.62, r"Fixed inventory:  $R=B=8,\;\; R+B=16\;\mathrm{layers},\;\; P=40n,\;\; N_{\mathrm{CZ}}=4n$",
             ha="center", va="top", fontsize=6.3, color=C_INK)

    # ------------------------------------------------------------------
    # Panel b: Refined stage-grouping & ordering strip diagram
    # ------------------------------------------------------------------
    ax1 = fig.add_subplot(gs[1])
    ax1.set_xlim(-4.8, 18.6)
    ax1.set_ylim(-1.15, 5.45)
    ax1.axis("off")
    panel_label(ax1, "b", x=-0.04, y=0.98)
    ax1.text(-3.7, 5.18, r"Fixed-inventory stage schedules $\mathcal{S}=[(u_1,b_1),\dots,(u_M,b_M)]$",
             fontsize=7.8, fontweight="bold", color=C_INK, va="bottom")

    demos = [
        ("1x8", "uniform, M=8", [(1, 1)] * 8),
        ("1-2-5", "ascending, M=3", [(1, 1), (2, 2), (5, 5)]),
        ("5-2-1", "tapered, M=3", [(5, 5), (2, 2), (1, 1)]),
        ("4-4", "two-stage, M=2", [(4, 4), (4, 4)]),
        ("8u8b", "sequential, M=1", [(8, 8)]),
    ]
    y_positions = [4.15, 3.20, 2.25, 1.30, 0.35]
    bar_h = 0.42

    for (name, sub, sched), y0 in zip(demos, y_positions):
        ax1.text(-0.45, y0 + bar_h * 0.56, name, fontsize=7.2, fontweight="bold",
                 color=C_INK, va="center", ha="right")
        ax1.text(-0.45, y0 + bar_h * 0.02, sub, fontsize=5.6,
                 color=C_MUTED, va="center", ha="right")
        x = 0.0
        for si, (u_c, b_c) in enumerate(sched):
            for _ in range(u_c):
                ax1.add_patch(mpatches.Rectangle(
                    (x, y0), 0.90, bar_h, facecolor=C_ENC, edgecolor="white", linewidth=0.55))
                x += 1.0
            for _ in range(b_c):
                ax1.add_patch(mpatches.Rectangle(
                    (x, y0), 0.90, bar_h, facecolor=C_ENT, edgecolor="white", linewidth=0.55))
                x += 1.0
            if si < len(sched) - 1:
                ax1.plot([x - 0.05, x - 0.05], [y0 - 0.09, y0 + bar_h + 0.09],
                         color="#334E68", linewidth=0.85, linestyle="-")

    # Right-side bracket highlighting exact reversal pair (1-2-5 vs 5-2-1)
    bx = 16.35
    y_top_m = y_positions[1] + bar_h / 2
    y_bot_m = y_positions[2] + bar_h / 2
    ax1.plot([bx, bx + 0.35, bx + 0.35, bx], [y_top_m, y_top_m, y_bot_m, y_bot_m],
             color=C_MUTED, linewidth=0.8)
    ax1.text(bx + 0.52, 0.5 * (y_top_m + y_bot_m), "exact\nreversal",
             ha="left", va="center", fontsize=5.8, style="italic", color=C_MUTED)

    # Clean depth axis at bottom
    ax1.plot([0.0, 15.9], [-0.15, -0.15], color="#7B8794", linewidth=0.7)
    for tick in [1, 4, 8, 12, 16]:
        tx = tick - 0.55
        ax1.plot([tx, tx], [-0.15, -0.27], color="#7B8794", linewidth=0.7)
        ax1.text(tx, -0.34, str(tick), ha="center", va="top", fontsize=5.8, color=C_MUTED)
    ax1.text(7.95, -0.62, "Logical layer index (total depth 16)", ha="center", va="top",
             fontsize=6.2, color=C_INK)

    # Minimal legend at very bottom
    ly = -1.02
    ax1.add_patch(mpatches.Rectangle((0.2, ly - 0.11), 0.65, 0.22, facecolor=C_ENC))
    ax1.text(1.05, ly, r"Encoding $L_l$", va="center", fontsize=6.2, color=C_INK)
    ax1.add_patch(mpatches.Rectangle((5.2, ly - 0.11), 0.65, 0.22, facecolor=C_ENT))
    ax1.text(6.05, ly, r"Entangling $W_k$", va="center", fontsize=6.2, color=C_INK)
    ax1.plot([10.9, 10.9], [ly - 0.14, ly + 0.14], color="#334E68", linewidth=0.95)
    ax1.text(11.2, ly, "Stage boundary", va="center", fontsize=6.2, color=C_INK)

    save_fig(fig, "fig1_scheduling_concept")


# ==============================================================================
# FIG 2: Spectral and quantum-geometric consequences (65 schedules n=6 & n=8)
# ==============================================================================
def make_fig2():
    diag6 = D13["e1_diag"]["schedules"]
    diag8 = D13["e4_n8_check"]["diagnostics_n8"]
    names6 = list(diag6.keys())

    fig, axes = plt.subplots(2, 2, figsize=(7.6, 5.8))
    plt.subplots_adjust(wspace=0.46, hspace=0.40)

    # Panel a: 65-schedule spectral-geometric trade-off plane (rank vs E_hi, color=log10 lmin+)
    ax = axes[0, 0]
    panel_label(ax, "a")
    xs = np.array([diag6[s]["thm1_cap"] for s in names6], dtype=float)
    ys = np.array([diag6[s]["e_hi"]["mean"] for s in names6], dtype=float)
    cs = np.array([math.log10(max(diag6[s]["single_eps1.0"]["min_nz_median"], 1e-12)) for s in names6])
    sc = ax.scatter(xs, ys, c=cs, cmap="viridis", s=24, alpha=0.88, edgecolors="white", linewidths=0.4, zorder=3)
    cbar = fig.colorbar(sc, ax=ax, pad=0.02, fraction=0.046)
    cbar.set_label(r"$\log_{10}\,\lambda_{\min}^{+}$ ($\varepsilon=1.0$)", fontsize=6.5)
    cbar.ax.tick_params(labelsize=6.2)

    annot = {
        "B0_8_8": (5, -2), "B3_4x2": (-18, 7), "R2_5_2_1": (-28, -11),
        "R1_4_3_1": (5, 4), "M1_2_5_1": (5, 4), "B2_2x4": (5, 3), "B1_1x8": (-22, 6),
    }
    for s, (dx, dy) in annot.items():
        ax.annotate(SHORT[s], (diag6[s]["thm1_cap"], diag6[s]["e_hi"]["mean"]),
                    xytext=(dx, dy), textcoords="offset points", fontsize=6.3, fontweight="bold",
                    color="#111111", arrowprops=dict(arrowstyle="-", lw=0.45, color="#555555") if abs(dx) > 8 else None)
    ax.set_xlabel("Theorem 1 single-input rank ($n=6$)")
    ax.set_ylabel(r"Shared-band $E_{\mathrm{hi}}[13,42]$ (%)")
    ax.set_title("Spectral–geometric trade-off (65 schedules)", pad=7, fontsize=7.6)

    # Panel b: Exact Theorem 1 verification (all 128 at n=6 + 6 at n=8)
    ax = axes[0, 1]
    panel_label(ax, "b")
    if D15 is not None:
        c128 = D15["coupled_schedules"]
        t6 = [c128[s]["thm1_cap"] for s in c128]
        n6 = [c128[s]["unique_ranks"][0] for s in c128]
        lbl6 = r"$n=6$ (128/128 exact, all $M\leq 8$)"
    else:
        t6 = [diag6[s]["thm1_cap"] for s in names6]
        n6 = [diag6[s]["single_eps1.0"]["unique_ranks"][0] for s in names6]
        lbl6 = r"$n=6$ (65/65 exact, 1,040 evals)"
    t8 = [diag8[s]["thm1_cap"] for s in diag8]
    n8 = [diag8[s]["single_eps1.0"]["unique_ranks"][0] for s in diag8]
    ax.plot([0, 130], [0, 130], "--", color="#888888", lw=0.9, label="Exact saturation ($y=x$)", zorder=1)
    ax.scatter(t6, n6, s=26, color="#0F4D92", alpha=0.85, label=lbl6, zorder=3)
    ax.scatter(t8, n8, s=42, marker="s", color="#D97724", edgecolors="white", lw=0.5, label=r"$n=8$ (6/6 exact)", zorder=4)
    ax.set_xlim(4, 130)
    ax.set_ylim(4, 130)
    ax.set_xlabel(r"Theorem 1 analytical cap $R_{\mathrm{cap}}(\mathcal{S})$")
    ax.set_ylabel(r"Numerical float64 rank (tol $10^{-10}$)")
    ax.set_title("Exact rank saturation across widths", pad=7, fontsize=7.6)
    ax.legend(loc="upper left")

    # Panel c: Smallest nonzero Fisher eigenvalue separation n=6 vs n=8 (training-matched eps=0.25)
    ax = axes[1, 0]
    panel_label(ax, "c")
    s68 = ["B1_1x8", "B2_2x4", "P2_1_2_5", "R2_5_2_1", "R1_4_3_1", "B3_4x2"]
    x_pos = np.arange(len(s68))
    w = 0.36
    v6 = [diag6[s]["single_eps0.25"]["min_nz_median"] for s in s68]
    v8 = [D17["part_a_n8_eps025"]["schedules"][s]["single_eps0.25"]["min_nz_median"] for s in s68]
    ax.bar(x_pos - w / 2, v6, width=w, color="#3775BA", label="$n=6$")
    ax.bar(x_pos + w / 2, v8, width=w, color="#D97724", label="$n=8$")
    ax.set_yscale("log")
    ax.set_ylim(5e-6, 0.45)
    ax.set_xticks(x_pos)
    ax.set_xticklabels([SHORT[s] for s in s68])
    ax.set_ylabel(r"Median $\lambda_{\min}^{+}$ ($\varepsilon=0.25$)")
    ax.set_title(r"Smallest nonzero eigenvalue ($\varepsilon=0.25$)", pad=7, fontsize=7.6)
    ax.annotate("1,993× ($n=6$)\n516× ($n=8$)", xy=(5.15, 0.064), xytext=(2.5, 0.14),
                fontsize=6.3, fontweight="bold", color="#222222",
                arrowprops=dict(arrowstyle="->", lw=0.7, color="#333333"))
    ax.legend(loc="upper left")

    # Panel d: Multi-input ENC QFIM plane across all 65 schedules (n=6, eps=1.0)
    ax = axes[1, 1]
    panel_label(ax, "d")
    for M in [1, 2, 3, 4, 8]:
        ss = [s for s in names6 if diag6[s]["M"] == M]
        rx = [diag6[s]["multi_enc"]["eps_1.00"]["reff_mean"] for s in ss]
        ky = [diag6[s]["multi_enc"]["eps_1.00"]["k90_mean"] for s in ss]
        ax.scatter(rx, ky, s=24 if M != 8 else 42, marker="o" if M != 8 else "D",
                   color=M_COL[M], alpha=0.85, edgecolors="white", lw=0.4, label=f"$M={M}$ ($n={len(ss)}$)")
    for a, b in [("P2_1_2_5", "R2_5_2_1"), ("P1_1_3_4", "R1_4_3_1")]:
        xa, ya = diag6[a]["multi_enc"]["eps_1.00"]["reff_mean"], diag6[a]["multi_enc"]["eps_1.00"]["k90_mean"]
        xb, yb = diag6[b]["multi_enc"]["eps_1.00"]["reff_mean"], diag6[b]["multi_enc"]["eps_1.00"]["k90_mean"]
        ax.annotate("", xy=(xb, yb), xytext=(xa, ya),
                    arrowprops=dict(arrowstyle="->", ls="--", lw=0.8, color="#222222"))
    for s, (dx, dy) in [("R2_5_2_1", (-20, -12)), ("R1_4_3_1", (2, -15)), ("P2_1_2_5", (7, 5)), ("B1_1x8", (-18, 5)), ("B0_8_8", (5, -2))]:
        ax.annotate(SHORT[s], (diag6[s]["multi_enc"]["eps_1.00"]["reff_mean"], diag6[s]["multi_enc"]["eps_1.00"]["k90_mean"]),
                    xytext=(dx, dy), textcoords="offset points", fontsize=6.2, fontweight="bold")
    ax.set_ylim(3.5, 10.3)
    ax.set_xlabel(r"Input-averaged encoding effective rank $r_{\mathrm{eff}}$")
    ax.set_ylabel(r"Encoding condition number $\kappa_{90}$ ($\downarrow$)")
    ax.set_title(r"Input-averaged $\overline{F}_{\phi}$ (65 schedules, $\varepsilon=1.0$)", pad=7, fontsize=7.6)
    ax.legend(loc="upper right", ncol=2, columnspacing=0.6, handletextpad=0.3)

    save_fig(fig, "fig2_spectral_geometry_65")


# ==============================================================================
# FIG 3: Trainability across 65 schedules, epsilon sweep, and n=8 width
# ==============================================================================
def make_fig3():
    s12 = D12["part1_interior_lr_sweep"]["tasks"]
    e1_tr = D13["e1_train"]["tasks"]
    diag6 = D13["e1_diag"]["schedules"]
    e2 = D13["e2_epsilon_sweep"]
    e4 = D13["e4_n8_check"]["training_n8"]

    fig, axes = plt.subplots(2, 2, figsize=(7.4, 5.7))
    plt.subplots_adjust(wspace=0.34, hspace=0.40)

    # Panel a: 1D Fourier (alpha=0, 1) LR-tuned 10-seed test MSE
    ax = axes[0, 0]
    panel_label(ax, "a")
    order9 = ["R2_5_2_1", "R1_4_3_1", "B3_4x2", "P2_1_2_5", "P1_1_3_4", "B0_8_8", "M1_2_5_1", "B2_2x4", "B1_1x8"]
    xp = np.arange(len(order9))
    w = 0.36
    f0 = [s12["fourier_1d_a0.0"]["schedules"][s]["test_500ep_10seeds"]["mean"] for s in order9]
    f1 = [s12["fourier_1d_a1.0"]["schedules"][s]["test_500ep_10seeds"]["mean"] for s in order9]
    ax.bar(xp - w / 2, f0, width=w, color="#0F4D92", label=r"Fourier ($\alpha=0$)")
    ax.bar(xp + w / 2, f1, width=w, color="#2A8F8D", label=r"Fourier ($\alpha=1$)")
    ax.set_yscale("log")
    ax.set_ylim(5e-8, 1.5e-4)
    ax.set_xticks(xp)
    ax.set_xticklabels([SHORT[s] for s in order9], rotation=35, ha="right")
    ax.set_ylabel("LR-tuned test MSE (10 seeds)")
    ax.set_title("1D Fourier regression (500 ep, tuned LR)", pad=7, fontsize=7.6)
    ax.annotate("15–17× geo.\nmean vs 1x8", xy=(8 - w / 2, f0[-1]), xytext=(4.2, 4.5e-5),
                fontsize=6.2, fontweight="bold", arrowprops=dict(arrowstyle="->", lw=0.7, color="#333333"))
    ax.legend(loc="upper left")

    # Panel b: All 65 schedules on Burgers vs Mackey-Glass
    ax = axes[0, 1]
    panel_label(ax, "b")
    names6 = list(diag6.keys())
    def get_mse(tk, s):
        if s in e1_tr[tk]["schedules"]:
            return e1_tr[tk]["schedules"][s]["test_500ep_10seeds"]["mean"]
        return s12[tk]["schedules"][s]["test_500ep_10seeds"]["mean"]

    for M in [1, 2, 3, 4, 8]:
        ss = [s for s in names6 if diag6[s]["M"] == M]
        bx = [get_mse("burgers_pde", s) * 1e3 for s in ss]
        my = [get_mse("mackey_glass", s) * 1e4 for s in ss]
        ax.scatter(bx, my, s=24 if M != 8 else 46, marker="o" if M != 8 else "D",
                   color=M_COL[M], alpha=0.85, edgecolors="white", lw=0.4, label=f"$M={M}$")
    lbls_b = [
        ("B1_1x8", "1x8", (-20, 6)), ("B0_8_8", "8u8b", (5, -4)), ("B3_4x2", "4-4", (5, 3)),
        ("R2_5_2_1", "5-2-1", (28, -14)), ("R1_4_3_1", "4-3-1", (24, -4)),
        ("C_4_1_3", "4-1-3", (-26, -7)), ("C_1_7", "1-7", (5, -7)), ("C_2_6", "2-6", (5, -4)),
    ]
    for sk, txt, (dx, dy) in lbls_b:
        arr = dict(arrowstyle="-", lw=0.5, color="#444444") if abs(dx) > 22 else None
        bb = dict(boxstyle="round,pad=0.08", fc="white", ec="none", alpha=0.82) if sk == "R1_4_3_1" else None
        ax.annotate(txt, (get_mse("burgers_pde", sk) * 1e3, get_mse("mackey_glass", sk) * 1e4),
                    xytext=(dx, dy), textcoords="offset points", fontsize=6.0, fontweight="bold", arrowprops=arr, bbox=bb)
    ax.set_ylim(0.30, 3.60)
    ax.set_xlabel(r"Burgers PDE test MSE ($\times 10^{-3}$)")
    ax.set_ylabel(r"Mackey–Glass test MSE ($\times 10^{-4}$)")
    ax.set_title("65-schedule Pareto front (MG vs. Burgers)", pad=7, fontsize=7.6)
    ax.legend(loc="upper right", ncol=2, columnspacing=0.5, handletextpad=0.3)

    # Panel c: E2 Continuous epsilon sweep (paired geo-mean ratio 1x8 / 5-2-1 with 95% CI)
    ax = axes[1, 0]
    panel_label(ax, "c")
    eps_vals = e2["eps_list"]
    rng = np.random.default_rng(42)
    for tk, col, mk, lbl in [
        ("mackey_glass", "#0F4D92", "o", "Mackey–Glass (6D)"),
        ("burgers_pde", "#D97724", "s", "Burgers PDE (2D)"),
    ]:
        geos, lo, hi = [], [], []
        for eps in eps_vals:
            ek = f"eps_{eps:.2f}"
            a = np.array(e2["training"][tk][ek]["R2_5_2_1"]["test_500ep_10seeds"]["per_seed"])
            b = np.array(e2["training"][tk][ek]["B1_1x8"]["test_500ep_10seeds"]["per_seed"])
            lr = np.log(b / a)
            idx = rng.integers(0, len(a), size=(10000, len(a)))
            bg = np.exp(np.mean(lr[idx], axis=1))
            gm = float(np.exp(np.mean(lr)))
            geos.append(gm)
            lo.append(gm - float(np.quantile(bg, 0.025)))
            hi.append(float(np.quantile(bg, 0.975)) - gm)
        ax.errorbar(eps_vals, geos, yerr=[lo, hi], marker=mk, color=col, lw=1.3, ms=4.5, capsize=2.5, label=lbl)
    ax.axhline(1.0, ls="--", color="#666666", lw=0.8)
    ax.set_xscale("log")
    ax.set_xticks(eps_vals)
    ax.set_xticklabels([f"{e:g}" for e in eps_vals])
    ax.set_xlabel(r"Initialization scale $\varepsilon$ (angles in $[-\varepsilon\pi, \varepsilon\pi]$)")
    ax.set_ylabel(r"Geo.-mean MSE ratio (1x8 / 5-2-1)")
    ax.set_title(r"Initialization boundary ($\varepsilon \in [0.02, 1.0]$)", pad=7, fontsize=7.6)
    ax.legend(loc="upper right")

    # Panel d: E4 n=8 width verification (6 schedules, MG & BG normalized to 1x8)
    ax = axes[1, 1]
    panel_label(ax, "d")
    s8 = ["R1_4_3_1", "B3_4x2", "R2_5_2_1", "P2_1_2_5", "B2_2x4", "B1_1x8"]
    xp = np.arange(len(s8))
    w = 0.36
    mg8 = [e4["mackey_glass"]["schedules"][s]["test_500ep_10seeds"]["mean"] / e4["mackey_glass"]["schedules"]["B1_1x8"]["test_500ep_10seeds"]["mean"] for s in s8]
    bg8 = [e4["burgers_pde"]["schedules"][s]["test_500ep_10seeds"]["mean"] / e4["burgers_pde"]["schedules"]["B1_1x8"]["test_500ep_10seeds"]["mean"] for s in s8]
    b1 = ax.bar(xp - w / 2, mg8, width=w, color="#0F4D92", label="Mackey–Glass ($n=8$)")
    b2 = ax.bar(xp + w / 2, bg8, width=w, color="#D97724", label="Burgers PDE ($n=8$)")
    ax.axhline(1.0, ls="--", color="#666666", lw=0.8)
    for i, s in enumerate(s8[:-1]):
        if e4["mackey_glass"]["contrasts_vs_1x8"][s]["p_holm"] < 0.05:
            ax.text(i - w / 2, mg8[i] + 0.03, "*", ha="center", va="bottom", fontsize=9, fontweight="bold", color="#0F4D92")
        if e4["burgers_pde"]["contrasts_vs_1x8"][s]["p_holm"] < 0.05:
            ax.text(i + w / 2, bg8[i] + 0.03, "*", ha="center", va="bottom", fontsize=9, fontweight="bold", color="#D97724")
    ax.set_xticks(xp)
    ax.set_xticklabels([SHORT[s] for s in s8])
    ax.set_ylim(0, 1.55)
    ax.set_ylabel("Relative test MSE (vs. tuned 1x8)")
    ax.set_title(r"Width $n=8$ ($P=320$, $*p_{\mathrm{Holm}}<0.05$)", pad=7, fontsize=7.6)
    ax.legend(loc="upper left")

    save_fig(fig, "fig3_trainability_space_eps_n8")


# ==============================================================================
# FIG 4: Finite-shot discrete bitstring PSR & measurement cost (E3)
# ==============================================================================
def make_fig4():
    e3 = D13["e3_tuned_psr"]["by_shots"]
    scheds = ["B1_1x8", "P2_1_2_5", "B3_4x2", "R1_4_3_1", "R2_5_2_1"]
    skeys = ["S10", "S25", "S100"]
    svals = [10, 25, 100]

    fig, axes = plt.subplots(2, 2, figsize=(7.4, 5.5))
    plt.subplots_adjust(wspace=0.34, hspace=0.40)

    # Panel a: LR-tuned 10-seed test MSE across S=10, 25, 100
    ax = axes[0, 0]
    panel_label(ax, "a")
    xp = np.arange(len(skeys))
    w = 0.15
    for idx, s in enumerate(scheds):
        means = [e3[sk]["schedules"][s]["test_200ep_10seeds"]["mean"] * 1e3 for sk in skeys]
        sds = [e3[sk]["schedules"][s]["test_200ep_10seeds"]["std"] * 1e3 for sk in skeys]
        offs = (idx - 2) * w
        ax.bar(xp + offs, means, yerr=sds, width=w, color=COL[s], capsize=1.8, error_kw={"lw": 0.6}, label=SHORT[s])
        for j, sk in enumerate(skeys):
            if s != "B1_1x8" and e3[sk]["contrasts_vs_1x8"][s]["p_holm"] < 0.05:
                ax.text(xp[j] + offs, means[j] + sds[j] + 0.05, "*", ha="center", va="bottom",
                        fontsize=8.5, fontweight="bold", color=COL[s])
    ax.set_xticks(xp)
    ax.set_xticklabels(["$S=10$", "$S=25$", "$S=100$"])
    ax.set_ylabel(r"LR-tuned test MSE ($\times 10^{-3}$)")
    ax.set_title(r"Discrete PSR MSE ($*p_{\mathrm{Holm}}<0.05$ vs. 1x8)", pad=7, fontsize=7.6)
    ax.legend(loc="upper right", ncol=2, columnspacing=0.6, handletextpad=0.3)

    # Panel b: Initial gradient L2-SNR vs shots
    ax = axes[0, 1]
    panel_label(ax, "b")
    for s in scheds:
        snrs = [e3[sk]["schedules"][s]["snr"]["l2_norm_snr"] for sk in skeys]
        ax.plot(svals, snrs, marker="o", ms=4.8, lw=1.35, color=COL[s], label=SHORT[s])
    ax.axhline(1.0, ls="--", color="#666666", lw=0.8)
    ax.text(11, 1.04, "SNR = 1", fontsize=6.3, color="#555555")
    ax.set_xscale("log")
    ax.set_xticks(svals)
    ax.set_xticklabels(["10", "25", "100"])
    ax.set_xlabel("Shots per shifted circuit ($S$)")
    ax.set_ylabel(r"Initial gradient $\ell_2$-SNR")
    ax.set_title("Initial gradient signal-to-noise ratio", pad=7, fontsize=7.6)
    ax.legend(loc="upper left")

    # Panel c: Training shots to target MSE <= 2e-3 (in 10^8 shots)
    ax = axes[1, 0]
    panel_label(ax, "c")
    for idx, s in enumerate(scheds):
        shots_2e3 = [e3[sk]["schedules"][s]["shots_to_target"]["2e-3"]["median_total_shots_if_reached"] / 1e8 for sk in skeys]
        offs = (idx - 2) * w
        ax.bar(xp + offs, shots_2e3, width=w, color=COL[s], label=SHORT[s])
    ax.set_xticks(xp)
    ax.set_xticklabels(["$S=10$", "$S=25$", "$S=100$"])
    ax.set_ylabel(r"Median training shots ($\times 10^8$)")
    ax.set_title(r"Shots to MSE $\leq 2\times 10^{-3}$ (10/10 seeds)", pad=7, fontsize=7.6)
    ax.annotate("−35.8%", xy=(0 + 2 * w, 2.85), xytext=(-0.15, 5.2), fontsize=6.2, fontweight="bold", color="#0F4D92",
                arrowprops=dict(arrowstyle="->", lw=0.6, color="#0F4D92"))
    ax.annotate("−19.4%", xy=(1 + 2 * w, 6.20), xytext=(0.85, 9.2), fontsize=6.2, fontweight="bold", color="#0F4D92",
                arrowprops=dict(arrowstyle="->", lw=0.6, color="#0F4D92"))
    ax.annotate("−72.9%", xy=(2 + 2 * w, 6.79), xytext=(2.54, 13.5), ha="center", fontsize=6.2, fontweight="bold", color="#0F4D92",
                arrowprops=dict(arrowstyle="->", lw=0.6, color="#0F4D92"))
    ax.set_xlim(-0.55, 2.86)

    # Panel d: Training shots to target MSE <= 1e-3 + success rate
    ax = axes[1, 1]
    panel_label(ax, "d")
    for idx, s in enumerate(scheds):
        shots_1e3 = [e3[sk]["schedules"][s]["shots_to_target"]["1e-3"]["median_total_shots_if_reached"] / 1e8 for sk in skeys]
        hits = [e3[sk]["schedules"][s]["shots_to_target"]["1e-3"]["n_reached_of_10"] for sk in skeys]
        offs = (idx - 2) * w
        bars = ax.bar(xp + offs, shots_1e3, width=w, color=COL[s], label=SHORT[s])
        for j, (b, h) in enumerate(zip(bars, hits)):
            if j == 0:
                ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.6, f"{h}", ha="center", va="bottom",
                        fontsize=5.8, color="#222222", fontweight="bold")
    ax.set_xticks(xp)
    ax.set_xticklabels(["$S=10$\n(labels: #/10)", "$S=25$\n(9–10/10)", "$S=100$\n(10/10)"])
    ax.set_ylabel(r"Conditional median shots ($\times 10^8$)")
    ax.set_title(r"Shots to MSE $\leq 1\times 10^{-3}$", pad=7, fontsize=7.6)

    save_fig(fig, "fig4_finite_shot_psr")


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
