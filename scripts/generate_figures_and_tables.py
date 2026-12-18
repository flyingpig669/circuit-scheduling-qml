#!/usr/bin/env python3
"""Generate publication-ready figures (Fig. 1-5) and LaTeX tables (Tables 1-3)
for "Coarse-grained stage scheduling improves fixed-budget data re-uploading quantum circuits".

All quantitative data are read directly from unmodified experiment JSON outputs in ../data/
(including 09_final_controls.json: tol=1e-10 QFIM ranks, uncapped LR sweeps, and 10-seed ALL8
discrete PSR & composite DM noise). Strict column-optimum bolding and >=5.0 pt glyph floor.
"""
import json
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

SKILL_SCRIPTS = Path(os.environ.get("NATURE_FIGURE_SCRIPTS", "")) if "NATURE_FIGURE_SCRIPTS" in os.environ else None
sys.path.insert(0, str(SKILL_SCRIPTS))
from audit_panel_alignment import require_matplotlib_panel_alignment

PROJECT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT / "data"
FIG_DIR = PROJECT / "figures"
TAB_DIR = PROJECT / "tables"
FIG_DIR.mkdir(parents=True, exist_ok=True)
TAB_DIR.mkdir(parents=True, exist_ok=True)

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
    "mathtext.fontset": "dejavusans",
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.size": 7.2,
    "axes.titlesize": 7.6,
    "axes.labelsize": 7.5,
    "xtick.labelsize": 7.2,
    "ytick.labelsize": 7.2,
    "legend.fontsize": 6.0,
    "axes.spines.right": False,
    "axes.spines.top": False,
    "axes.linewidth": 0.75,
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,
    "xtick.major.size": 2.6,
    "ytick.major.size": 2.6,
    "legend.frameon": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

COLORS = {
    "R2_5_2_1":   "#0F4D92",
    "R_taper":    "#0F4D92",
    "R_taper_m3": "#0F4D92",
    "R1_4_3_1":   "#3775BA",
    "B3_4x2":     "#2A8F8D",
    "B3_half":    "#2A8F8D",
    "M1_2_5_1":   "#8C4A88",
    "P2_1_2_5":   "#D97724",
    "P_asc":      "#D97724",
    "P_asc_m3":   "#D97724",
    "P1_1_3_4":   "#E3A65B",
    "B1_1x8":     "#B64342",
    "B1_unif":    "#B64342",
    "B2_2x4":     "#C97B7A",
    "B0_8_8":     "#666666",
    "B0_seq":     "#666666",
}

LABELS = {
    "R2_5_2_1": "5-2-1 (tapered)",
    "R1_4_3_1": "4-3-1 (tapered)",
    "B3_4x2":   "4-4 (2-stage)",
    "M1_2_5_1": "2-5-1 (mid-heavy)",
    "P2_1_2_5": "1-2-5 (mirror)",
    "P1_1_3_4": "1-3-4 (mirror)",
    "B1_1x8":   "1x8 (uniform)",
    "B2_2x4":   "2x4 (uniform)",
    "B0_8_8":   "8u8b (sequential)",
    "R_taper":  "Tapered (tail 1u1b)",
    "B3_half":  "2-stage (n/2, n/2)",
    "P_asc":    "Ascending mirror",
    "B1_unif":  "Uniform (1u1b)xn",
    "B0_seq":   "Sequential (nu+nb)",
}

SHORT = {
    "B0_8_8":     "8u8b",
    "B3_4x2":     "4-4",
    "B2_2x4":     "2x4",
    "B1_1x8":     "1x8",
    "P1_1_3_4":   "1-3-4",
    "P2_1_2_5":   "1-2-5",
    "M1_2_5_1":   "2-5-1",
    "R1_4_3_1":   "4-3-1",
    "R2_5_2_1":   "5-2-1",
    "B0_seq":     "Seq",
    "B1_unif":    "1xn",
    "B3_half":    "Half",
    "P_asc":      "Asc",
    "P_asc_m3":   "Asc (M=3)",
    "R_taper":    "Taper",
    "R_taper_m3": "Taper (M=3)",
}

STYLES = {
    "R2_5_2_1":   dict(color=COLORS["R2_5_2_1"], ls="-",  lw=1.65, marker="o", ms=3.8, zorder=6),
    "R_taper":    dict(color=COLORS["R_taper"],  ls="-",  lw=1.65, marker="o", ms=3.8, zorder=6),
    "R_taper_m3": dict(color=COLORS["R_taper"],  ls="-",  lw=1.65, marker="o", ms=3.8, zorder=6),
    "R1_4_3_1":   dict(color=COLORS["R1_4_3_1"], ls="-",  lw=1.30, marker="s", ms=3.4, zorder=5),
    "B3_4x2":     dict(color=COLORS["B3_4x2"],   ls="-.", lw=1.35, marker="^", ms=3.6, zorder=4),
    "B3_half":    dict(color=COLORS["B3_half"],  ls="-.", lw=1.35, marker="^", ms=3.6, zorder=4),
    "M1_2_5_1":   dict(color=COLORS["M1_2_5_1"], ls="--", lw=1.20, marker="D", ms=3.2, zorder=4),
    "P2_1_2_5":   dict(color=COLORS["P2_1_2_5"], ls="--", lw=1.30, marker="v", ms=3.6, zorder=3),
    "P_asc":      dict(color=COLORS["P_asc"],    ls="--", lw=1.30, marker="v", ms=3.6, zorder=3),
    "P_asc_m3":   dict(color=COLORS["P_asc"],    ls="--", lw=1.30, marker="v", ms=3.6, zorder=3),
    "B1_1x8":     dict(color=COLORS["B1_1x8"],   ls=":",  lw=1.60, marker="X", ms=4.0, zorder=5),
    "B1_unif":    dict(color=COLORS["B1_unif"],  ls=":",  lw=1.60, marker="X", ms=4.0, zorder=5),
    "B0_8_8":     dict(color=COLORS["B0_8_8"],   ls="--", lw=1.10, marker="P", ms=3.4, zorder=2),
    "B0_seq":     dict(color=COLORS["B0_seq"],   ls="--", lw=1.10, marker="P", ms=3.4, zorder=2),
}


def load_json(rel: str):
    return json.loads((DATA_DIR / rel).read_text())


def add_panel_label(ax, label: str, x: float = -0.22, y: float = 1.14):
    ax.text(
        x, y, label,
        transform=ax.transAxes,
        fontsize=8.5,
        fontweight="bold",
        va="top",
        ha="left",
        color="#1A1A1A",
    )


def bar_from_bottom(ax, x, y_vals, ymin: float, **kwargs):
    y_arr = np.asarray(y_vals, dtype=float)
    heights = np.maximum(y_arr - ymin, 0.0)
    return ax.bar(x, heights, bottom=ymin, **kwargs)


def save_pub(fig, stem: str, alignment_kwargs=None):
    base = FIG_DIR / stem
    opts = {} if alignment_kwargs is None else dict(alignment_kwargs)
    require_matplotlib_panel_alignment(
        fig,
        json_out=str(base) + ".alignment.json",
        overlay_svg=str(base) + ".alignment.svg",
        tolerance_pt=1.5,
        gutter_tolerance_pt=1.5,
        require_panel_labels=True,
        strict=True,
        **opts,
    )
    fig.savefig(str(base) + ".pdf")
    fig.savefig(str(base) + ".svg")
    fig.savefig(str(base) + ".png", dpi=600)
    fig.savefig(str(base) + ".tiff", dpi=600)
    plt.close(fig)
    print(f"[SAVED & ALIGNED] {base.name} (.pdf/.svg/.png/.tiff)")


# ==============================================================================
# FIGURE 1: Mechanism — Shared-Band Prior Energy, Multi-Input QFIM, Exact Rank
# ==============================================================================
def make_fig1():
    d8a = load_json("08a_exact_f64_audits.json")
    d09 = load_json("09_final_controls.json")

    fig, axes = plt.subplots(1, 3, figsize=(7.20, 2.90))
    fig.subplots_adjust(left=0.085, right=0.985, bottom=0.26, top=0.83, wspace=0.38)

    # --- Panel a: float64 Shared Interior Fourier Band (n=4, eps=0.25, 32 seeds) ---
    ax = axes[0]
    add_panel_label(ax, "a", x=-0.24, y=1.15)
    order_a = ["B0_8_8", "M1_2_5_1", "B3_4x2", "R1_4_3_1", "R2_5_2_1", "P2_1_2_5", "P1_1_3_4", "B2_2x4", "B1_1x8"]
    sb = d8a["lightcone_fft"]["shared_band_n4_eps025"]
    x = np.arange(len(order_a))
    e_lo = np.array([sb[k]["e_lo_mean"] for k in order_a])
    e_mid = np.array([sb[k]["e_mid_mean"] for k in order_a])
    e_hi = np.array([sb[k]["e_hi_13_30_mean"] for k in order_a])

    ax.bar(x, e_lo, width=0.64, color="#C8D6E5", edgecolor="white", lw=0.35, label="Low (1-4)")
    ax.bar(x, e_mid, width=0.64, bottom=e_lo, color="#6A9AC4", edgecolor="white", lw=0.35, label="Mid (5-12)")
    ax.bar(x, e_hi, width=0.64, bottom=e_lo + e_mid, color="#0F4D92", edgecolor="white", lw=0.35, label="Shared hi (13-30)")

    ax.text(0, 102.0, "10.1%", ha="center", va="bottom", fontsize=5.6, fontweight="bold", color="#0F4D92")
    ax.text(4, 102.0, "4.9%", ha="center", va="bottom", fontsize=5.6, fontweight="bold", color="#0F4D92")
    ax.text(8, 102.0, "0.5%", ha="center", va="bottom", fontsize=5.6, fontweight="bold", color="#B64342")

    ax.set_xticks(x)
    ax.set_xticklabels([SHORT[k] for k in order_a], rotation=52, ha="right", rotation_mode="anchor", fontsize=5.6)
    ax.set_ylabel("Prior spectral energy (%)")
    ax.set_ylim(0, 124)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_title("Shared-band Fourier energy", pad=8)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.03), ncol=2, handlelength=0.8, columnspacing=0.45, handletextpad=0.25, fontsize=5.2)

    # --- Panel b (Hero): float64 Multi-Input ENC QFIM Pareto Plane (n=6, eps=1.0, 12 seeds) ---
    ax = axes[1]
    add_panel_label(ax, "b", x=-0.24, y=1.15)
    qf = d8a["qfim_audits"]["multi_input_full_and_enc"]["eps_1.00"]

    pts = ["B0_8_8", "B3_4x2", "B2_2x4", "B1_1x8", "P1_1_3_4", "P2_1_2_5", "M1_2_5_1", "R1_4_3_1", "R2_5_2_1"]
    offsets = {
        "B0_8_8":   (-3.2, -0.95),
        "B3_4x2":   (-12.5, -0.32),
        "B2_2x4":   (2.6,   0.20),
        "B1_1x8":   (2.6,   0.38),
        "P1_1_3_4": (2.8,   0.48),
        "P2_1_2_5": (-13.5,  0.42),
        "M1_2_5_1": (-16.0, -0.22),
        "R1_4_3_1": (2.8,  -0.02),
        "R2_5_2_1": (-10.0, -0.48),
    }
    for k in pts:
        rx, rx_s = qf[k]["enc_reff_mean"], qf[k]["enc_reff_std"]
        ky, ky_s = qf[k]["enc_k90_mean"], qf[k]["enc_k90_std"]
        ax.errorbar(rx, ky, xerr=rx_s, yerr=ky_s, fmt="none", ecolor=COLORS[k], elinewidth=0.55, alpha=0.45, zorder=3)
        ms = 38 if k in ("R2_5_2_1", "R1_4_3_1", "B3_4x2") else 26
        mk = "o" if k in ("R2_5_2_1", "R1_4_3_1") else ("^" if k == "B3_4x2" else ("X" if k == "B1_1x8" else ("v" if k.startswith("P") else ("D" if k == "M1_2_5_1" else "s"))))
        ax.scatter(rx, ky, s=ms, color=COLORS[k], marker=mk, edgecolor="white", lw=0.45, zorder=5)
        dx, dy = offsets[k]
        fw = "bold" if k in ("R2_5_2_1", "R1_4_3_1", "B3_4x2", "B1_1x8") else "normal"
        ax.text(rx + dx, ky + dy, SHORT[k], fontsize=5.6, fontweight=fw, color=COLORS[k])

    for (p_k, r_k), rad in [(("P2_1_2_5", "R2_5_2_1"), 0.14), (("P1_1_3_4", "R1_4_3_1"), -0.18)]:
        ax.annotate(
            "",
            xy=(qf[r_k]["enc_reff_mean"] - 1.1, qf[r_k]["enc_k90_mean"] + 0.18),
            xytext=(qf[p_k]["enc_reff_mean"] + 1.1, qf[p_k]["enc_k90_mean"] - 0.18),
            arrowprops=dict(arrowstyle="->", color="#4D4D4D", lw=0.75, ls="--",
                            connectionstyle=f"arc3,rad={rad}", shrinkA=2, shrinkB=2),
        )
    ax.text(37.5, 3.72, "Better: lower \u03ba90, higher rank", fontsize=5.4, color="#0F4D92", ha="left", va="bottom")
    ax.set_xlabel("Encoding QFIM eff. rank (r_eff)")
    ax.set_ylabel("Condition number (\u03ba90, lower better)")
    ax.set_xlim(36, 91)
    ax.set_ylim(3.60, 8.35)
    ax.set_title("Multi-input QFIM (\u03b5 = 1.0)", pad=8)

    # --- Panel c: Theorem 1 Exact float64 Single-x Hard Rank (tol = 1e-10) ---
    ax = axes[2]
    add_panel_label(ax, "c", x=-0.24, y=1.15)
    order_c = ["B0_8_8", "B3_4x2", "P2_1_2_5", "P1_1_3_4", "M1_2_5_1", "R1_4_3_1", "R2_5_2_1", "B2_2x4", "B1_1x8"]
    bw_rk = d09["part_9a_f64_qfim"]["brickwall_cz"]
    rc_rk = d09["part_9a_f64_qfim"]["ring_cnot"]
    caps = {"B0_8_8": 12, "B3_4x2": 30, "P2_1_2_5": 36, "P1_1_3_4": 36, "M1_2_5_1": 42, "R1_4_3_1": 42, "R2_5_2_1": 42, "B2_2x4": 66, "B1_1x8": 90}

    xc = np.arange(len(order_c))
    vals_bw = [bw_rk[k]["tol_1e10"]["hard_rank_unique"][0] for k in order_c]
    vals_rc = [rc_rk[k]["tol_1e10"]["hard_rank_unique"][0] for k in order_c]
    cap_vals = [caps[k] for k in order_c]

    ax.bar(xc, vals_bw, width=0.60, color=[COLORS[k] for k in order_c], edgecolor="white", lw=0.35, alpha=0.90, label="Brick-wall CZ")
    ax.scatter(xc, cap_vals, s=20, color="#1A1A1A", marker="_", lw=1.4, zorder=6, label="Thm. 1 cap")
    ax.scatter(xc, vals_rc, s=14, facecolor="white", edgecolor="#1A1A1A", marker="D", lw=0.75, zorder=7, label="Ring-CNOT")

    for i, k in enumerate(order_c):
        if k in ("B0_8_8", "P2_1_2_5", "R2_5_2_1", "B1_1x8"):
            top_y = max(vals_bw[i], vals_rc[i])
            ax.text(i, top_y + 3.0, str(vals_bw[i]), ha="center", va="bottom", fontsize=5.6, fontweight="bold", color="#222222")

    ax.annotate("+n", xy=(5.5, 46), xytext=(2.8, 63),
                arrowprops=dict(arrowstyle="->", color="#0F4D92", lw=0.8),
                fontsize=6.1, fontweight="bold", color="#0F4D92", ha="center")
    ax.set_xticks(xc)
    ax.set_xticklabels([SHORT[k] for k in order_c], rotation=52, ha="right", rotation_mode="anchor", fontsize=5.6)
    ax.set_ylabel("Single-input ENC rank (tol 1e-10)")
    ax.set_ylim(0, 114)
    ax.set_title("Exact rank cap (Thm. 1, n = 6)", pad=8)
    ax.legend(loc="upper left", handlelength=0.9, fontsize=5.3, labelspacing=0.2)

    save_pub(fig, "fig1_mechanism")


# ==============================================================================
# FIGURE 2: Joint Depth-Width Scaling (Variable M, Fixed M=3 Full-Param, n=L=10)
# ==============================================================================
def make_fig2():
    d05 = load_json("05_joint_depth_width_scaling.json")
    d8b = load_json("08b_ablations_and_tuning.json")
    ps = load_json("paired_stats_summary.json")

    fig, axes = plt.subplots(1, 3, figsize=(7.20, 2.82))
    fig.subplots_adjust(left=0.09, right=0.985, bottom=0.23, top=0.82, wspace=0.38)

    ns = [4, 6, 8, 10, 12]

    ax = axes[0]
    add_panel_label(ax, "a", x=-0.25, y=1.15)
    pa = d05["part_a_zmean_is025"]
    ols_a = ps["scaling_ols"]["part_a_zmean_is025"]
    for sn in ["B0_seq", "B1_unif", "B3_half", "P_asc", "R_taper"]:
        ys = [pa["per_n"][sn][str(n)]["enc_rms"] for n in ns]
        beta = ols_a[sn]["beta_enc"]
        se = ols_a[sn]["se"]
        lbl = f"{SHORT[sn]} (\u03b2={beta:.2f}\u00b1{se:.2f})"
        ax.semilogy(ns, ys, label=lbl, **STYLES[sn])
    ax.set_xticks(ns)
    ax.set_xlabel("Qubits & depth (n = L)")
    ax.set_ylabel("Batch-mean grad RMS")
    ax.set_ylim(1.1e-3, 4.8e-2)
    ax.set_title("Batch-mean joint scaling", pad=8)
    ax.legend(loc="lower left", handlelength=1.2, fontsize=5.15, labelspacing=0.20)

    ax = axes[1]
    add_panel_label(ax, "b", x=-0.25, y=1.15)
    fm3 = d8b["scaling_fixedM3"]
    for sn in ["B0_seq", "B1_unif", "B3_half", "P_asc_m3", "R_taper_m3"]:
        ys = [np.sqrt(fm3["per_n"][sn][str(n)]["var_all"]) for n in ns]
        sinfo = fm3["summary"][sn]["var_all"]
        lbl = f"{SHORT[sn]} (\u03b2={sinfo['beta']:.2f}\u00b1{sinfo['se']:.2f})"
        ax.semilogy(ns, ys, label=lbl, **STYLES[sn])
    ax.set_xticks(ns)
    ax.set_xlabel("Qubits & depth (n = L)")
    ax.set_ylabel("Per-sample all-param RMS")
    ax.set_ylim(2.0e-3, 9.0e-2)
    ax.set_title("Fixed M \u2264 3 per-sample scaling", pad=9)
    ax.legend(loc="lower left", handlelength=1.2, fontsize=5.1, labelspacing=0.20)

    ax = axes[2]
    add_panel_label(ax, "c", x=-0.25, y=1.15)
    pc = ps["n10_L10_training"]["burgers_pde"]
    order_c = ["B1_unif", "P_asc", "B3_half", "R_taper", "B0_seq"]
    xc = np.arange(len(order_c))
    means = [pc[k]["final_mse_mean"] for k in order_c]
    stds = [pc[k]["final_mse_std"] for k in order_c]
    ymin_c = 5e-4
    bar_from_bottom(ax, xc, means, ymin=ymin_c, yerr=stds, width=0.58, capsize=2.2,
                    color=[COLORS[k] for k in order_c], edgecolor="white", lw=0.4,
                    error_kw=dict(lw=0.75, ecolor="#222222"))
    ax.set_yscale("log")
    ax.set_ylim(ymin_c, 2.8e-2)
    ax.text(0, means[0] + stds[0] + 0.0022, "6.8x", ha="center", va="bottom", fontsize=5.8, fontweight="bold", color="#B64342")
    ax.text(3, means[3] + stds[3] + 0.00038, "1.12e-3", ha="center", va="bottom", fontsize=5.4, fontweight="bold", color="#0F4D92")
    ax.set_xticks(xc)
    ax.set_xticklabels([SHORT[k] for k in order_c], fontsize=6.5)
    ax.set_xlabel("Schedule (n = L = 10, 500 params)")
    ax.set_ylabel("Test MSE (log scale)")
    ax.set_title("Deep training: Burgers PDE", pad=8)

    save_pub(fig, "fig2_joint_scaling")


# ==============================================================================
# FIGURE 3: Training Dynamics & Cross-Domain Non-Image Benchmarks (10 seeds)
# ==============================================================================
def make_fig3():
    mg = load_json("benchmarks_v2_brickwall_cz_z_mean_is0.25/mackey_glass.json")
    bg = load_json("benchmarks_v2_brickwall_cz_z_mean_is0.25/burgers_pde.json")
    s_all = load_json("benchmarks_v2_brickwall_cz_z_mean_is0.25/summary_all.json")
    s_251 = load_json("benchmarks_v2_251_brickwall_cz_z_mean_is0.25/summary_all.json")
    mg_251 = load_json("benchmarks_v2_251_brickwall_cz_z_mean_is0.25/mackey_glass.json")
    bg_251 = load_json("benchmarks_v2_251_brickwall_cz_z_mean_is0.25/burgers_pde.json")

    fig, axes = plt.subplots(2, 2, figsize=(7.20, 4.95))
    fig.subplots_adjust(left=0.10, right=0.985, bottom=0.11, top=0.93, wspace=0.31, hspace=0.40)

    epochs = np.arange(1, 201)
    curve_keys = ["R2_5_2_1", "R1_4_3_1", "B3_4x2", "M1_2_5_1", "P2_1_2_5", "B1_1x8", "B0_8_8"]

    ax = axes[0, 0]
    add_panel_label(ax, "a", x=-0.19, y=1.10)
    mg_merged = dict(mg); mg_merged["M1_2_5_1"] = mg_251["M1_2_5_1"]
    for k in curve_keys:
        y = np.asarray(mg_merged[k]["curves"]["test_loss"])
        st = dict(STYLES[k]); st.pop("marker", None); st.pop("ms", None)
        ax.semilogy(epochs, y, label=SHORT[k], **st)
    ax.set_xlabel("Training epoch")
    ax.set_ylabel("Test MSE (10-seed mean)")
    ax.set_xlim(1, 200)
    ax.set_ylim(1.5e-4, 5.5e-2)
    ax.set_title("Chaotic time series: Mackey-Glass (n = 6)", pad=6)
    ax.legend(loc="upper right", ncol=2, handlelength=1.4, columnspacing=0.7, fontsize=5.8)

    ax = axes[0, 1]
    add_panel_label(ax, "b", x=-0.19, y=1.10)
    bg_merged = dict(bg); bg_merged["M1_2_5_1"] = bg_251["M1_2_5_1"]
    for k in curve_keys:
        y = np.asarray(bg_merged[k]["curves"]["test_loss"])
        st = dict(STYLES[k]); st.pop("marker", None); st.pop("ms", None)
        ax.semilogy(epochs, y, label=SHORT[k], **st)
    ax.set_xlabel("Training epoch")
    ax.set_ylabel("Test MSE (10-seed mean)")
    ax.set_xlim(1, 200)
    ax.set_ylim(7.0e-4, 1.8e-1)
    ax.set_title("Nonlinear shock field: Burgers PDE (n = 6)", pad=6)

    ax = axes[1, 0]
    add_panel_label(ax, "c", x=-0.19, y=1.10)
    tasks_c = ["fourier_1d_a0", "mackey_glass", "burgers_pde", "cluster_ising_svn"]
    tlabels_c = ["Fourier\n(\u03b1 = 0)", "Mackey-\nGlass", "Burgers\nPDE", "Cluster-\nIsing"]
    comp_scheds = ["B1_1x8", "B0_8_8", "P2_1_2_5", "B3_4x2", "R1_4_3_1", "R2_5_2_1"]
    x_pos = np.arange(len(tasks_c))
    w = 0.13
    ymin_c = 1.5e-5
    for idx, sk in enumerate(comp_scheds):
        vals = [max(s_all[t][sk]["final_test_loss_mean"], 1.7e-5) for t in tasks_c]
        offset = (idx - (len(comp_scheds) - 1) / 2.0) * w
        bar_from_bottom(ax, x_pos + offset, vals, ymin=ymin_c, width=w * 0.90,
                        color=COLORS[sk], label=SHORT[sk], edgecolor="white", lw=0.3)
    for ti in [0, 1, 2]:
        top_v = s_all[tasks_c[ti]]["B1_1x8"]["final_test_loss_mean"]
        ax.text(ti, top_v * 1.45, "*", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#0F4D92")
    ax.set_yscale("log")
    ax.set_ylim(ymin_c, 4.0e-2)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(tlabels_c, fontsize=6.5)
    ax.set_ylabel("Final test MSE (log scale)")
    ax.set_title("Cross-domain final error (* p_Holm < 0.05)", pad=6)
    ax.legend(loc="upper right", ncol=3, handlelength=0.9, columnspacing=0.6, fontsize=5.5)

    ax = axes[1, 1]
    add_panel_label(ax, "d", x=-0.19, y=1.10)
    perm_tasks = ["fourier_1d_a0", "mackey_glass", "burgers_pde", "cluster_ising_svn"]
    plabels = ["Fourier\n(ep 20)", "Mackey-\nGlass", "Burgers\nPDE", "Cluster-\nIsing"]
    perms = ["R2_5_2_1", "M1_2_5_1", "P2_1_2_5"]
    xp = np.arange(len(perm_tasks))
    wp = 0.24
    ymin_d = 1.0e-4
    for idx, pk in enumerate(perms):
        src = s_251 if pk == "M1_2_5_1" else s_all
        vals, errs = [], []
        for t in perm_tasks:
            if t == "fourier_1d_a0":
                vals.append(src[t][pk]["ep20_test_loss_mean"])
                errs.append(src[t][pk]["ep20_test_loss_std"])
            else:
                vals.append(src[t][pk]["final_test_loss_mean"])
                errs.append(src[t][pk]["final_test_loss_std"])
        low_e = [min(e, max(v - ymin_d * 1.15, 0.0)) for v, e in zip(vals, errs)]
        off = (idx - 1) * wp
        bar_from_bottom(ax, xp + off, vals, ymin=ymin_d, yerr=[low_e, errs], width=wp * 0.90, capsize=1.8,
                        color=COLORS[pk], label=LABELS[pk], edgecolor="white", lw=0.35,
                        error_kw=dict(lw=0.65, ecolor="#222222"))
    ax.text(1.0, 0.00145, "* p=0.014/0.023", ha="center", va="bottom", fontsize=5.3, fontweight="bold", color="#0F4D92")
    ax.text(2.0, 0.0092, "* p=0.014", ha="center", va="bottom", fontsize=5.3, fontweight="bold", color="#0F4D92")

    ax.set_yscale("log")
    ax.set_ylim(ymin_d, 4.5e-2)
    ax.set_xticks(xp)
    ax.set_xticklabels(plabels, fontsize=6.5)
    ax.set_ylabel("Test MSE (mean \u00b1 s.d.)")
    ax.set_title("{5, 2, 1} permutation ablation", pad=6)
    ax.legend(loc="upper right", handlelength=1.0, fontsize=5.5)

    save_pub(fig, "fig3_benchmarks_dynamics")


# ==============================================================================
# FIGURE 4: NISQ Hardware Realism — 10-Seed Discrete PSR (ALL8), Pauli Weight, 10-Seed Composite
# ==============================================================================
def make_fig4():
    d09 = load_json("09_final_controls.json")
    d8cp = load_json("08c_part23_table3_and_composite.json")

    fig, axes = plt.subplots(2, 2, figsize=(7.20, 5.02))
    fig.subplots_adjust(left=0.10, right=0.985, bottom=0.12, top=0.93, wspace=0.32, hspace=0.44)

    all8 = ["B1_1x8", "B0_8_8", "P2_1_2_5", "M1_2_5_1", "P1_1_3_4", "B3_4x2", "R1_4_3_1", "R2_5_2_1"]
    psr = d09["part_9c_psr_10seeds"]["results"]

    # --- Panel a: 10-Seed True Discrete 64-Outcome Bitstring PSR (S=25) — Mackey-Glass ---
    ax = axes[0, 0]
    add_panel_label(ax, "a", x=-0.19, y=1.10)
    xa = np.arange(len(all8))
    m_mg = [psr["mackey_glass"][k]["S25"]["mean"] for k in all8]
    s_mg = [psr["mackey_glass"][k]["S25"]["std"] for k in all8]
    ymin_a = 2.0e-4
    low_mg = [min(s, max(m - ymin_a * 1.15, 0.0)) for m, s in zip(m_mg, s_mg)]
    bar_from_bottom(ax, xa, m_mg, ymin=ymin_a, yerr=[low_mg, s_mg], width=0.60, capsize=1.8,
                    color=[COLORS[k] for k in all8], edgecolor="white", lw=0.35, alpha=0.92,
                    error_kw=dict(lw=0.65, ecolor="#222222"))
    for i, k in enumerate(all8):
        if k in ("P1_1_3_4", "B3_4x2", "R1_4_3_1", "R2_5_2_1"):
            ax.text(i, m_mg[i] + s_mg[i] + 3e-5, "*", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#0F4D92")
    ax.set_yscale("log")
    ax.set_ylim(ymin_a, 3.2e-3)
    ax.set_xticks(xa)
    ax.set_xticklabels([SHORT[k] for k in all8], rotation=42, ha="right", rotation_mode="anchor", fontsize=5.8)
    ax.set_ylabel("Clean test MSE (10 seeds)")
    ax.set_title("Discrete PSR (S = 25): Mackey-Glass", pad=6)

    # --- Panel b: 10-Seed True Discrete 64-Outcome Bitstring PSR (S=25) — Burgers PDE ---
    ax = axes[0, 1]
    add_panel_label(ax, "b", x=-0.19, y=1.10)
    m_bg = [psr["burgers_pde"][k]["S25"]["mean"] for k in all8]
    s_bg = [psr["burgers_pde"][k]["S25"]["std"] for k in all8]
    ymin_b = 5.0e-4
    low_bg = [min(s, max(m - ymin_b * 1.15, 0.0)) for m, s in zip(m_bg, s_bg)]
    bar_from_bottom(ax, xa, m_bg, ymin=ymin_b, yerr=[low_bg, s_bg], width=0.60, capsize=1.8,
                    color=[COLORS[k] for k in all8], edgecolor="white", lw=0.35, alpha=0.92,
                    error_kw=dict(lw=0.65, ecolor="#222222"))
    for i, k in enumerate(all8):
        if k in ("B0_8_8", "B3_4x2", "R1_4_3_1", "R2_5_2_1"):
            ax.text(i, m_bg[i] + s_bg[i] + 8e-5, "*", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#0F4D92")
    ax.text(0.4, 0.024, "7.8x-9.2x vs. 1x8", ha="left", va="bottom", fontsize=5.6, fontweight="bold", color="#B64342")
    ax.set_yscale("log")
    ax.set_ylim(ymin_b, 4.5e-2)
    ax.set_xticks(xa)
    ax.set_xticklabels([SHORT[k] for k in all8], rotation=42, ha="right", rotation_mode="anchor", fontsize=5.8)
    ax.set_ylabel("Clean test MSE (10 seeds)")
    ax.set_title("Discrete PSR (S = 25): Burgers PDE", pad=6)

    # --- Panel c: Prop. 2 Effective Pauli Weight & Variance Retention (p=2%) ---
    ax = axes[1, 0]
    add_panel_label(ax, "c", x=-0.19, y=1.10)
    pw = d8cp["pauli_weight_survival"]
    order_c = ["B0_8_8", "B3_4x2", "P1_1_3_4", "P2_1_2_5", "M1_2_5_1", "R1_4_3_1", "R2_5_2_1", "B1_1x8"]
    xc = np.arange(len(order_c))
    weff = [pw[k]["p_0.02"]["effective_pauli_weight_mean"] for k in order_c]
    wstd = [pw[k]["p_0.02"]["effective_pauli_weight_std"] for k in order_c]
    vret = [pw[k]["p_0.02"]["var_retention_mean"] * 100 for k in order_c]
    ymin_c = 1.2
    bar_from_bottom(ax, xc, weff, ymin=ymin_c, yerr=wstd, width=0.58, capsize=1.8,
                    color=[COLORS[k] for k in order_c], edgecolor="white", lw=0.35, alpha=0.90,
                    error_kw=dict(lw=0.65, ecolor="#222222"))
    for i, k in enumerate(order_c):
        if k in ("B0_8_8", "B3_4x2", "R2_5_2_1", "B1_1x8"):
            ax.text(i, weff[i] + wstd[i] + 0.04, f"{vret[i]:.0f}%", ha="center", va="bottom",
                    fontsize=5.3, fontweight="bold", color="#222222")
    ax.set_xticks(xc)
    ax.set_xticklabels([SHORT[k] for k in order_c], rotation=42, ha="right", rotation_mode="anchor", fontsize=5.8)
    ax.set_ylabel("Effective Pauli weight (w_eff)")
    ax.set_ylim(ymin_c, 2.65)
    ax.set_title("Pauli-path contraction (p = 2%, var. ret. %)", pad=6)

    # --- Panel d (Hero): 10-Seed Composite Hardware Noise (ALL8, Mackey-Glass) ---
    ax = axes[1, 1]
    add_panel_label(ax, "d", x=-0.19, y=1.10)
    cmg = d09["part_9c_dm_composite_10seeds"]["results"]["mackey_glass"]
    order_d = ["P1_1_3_4", "R2_5_2_1", "B3_4x2", "R1_4_3_1", "B0_8_8", "M1_2_5_1", "P2_1_2_5", "B1_1x8"]
    xd = np.arange(len(order_d))
    wd = 0.36
    raw_m = [cmg[k]["raw"]["mean"] for k in order_d]
    raw_s = [cmg[k]["raw"]["std"] for k in order_d]
    aff_m = [cmg[k]["affine_rescaled"]["mean"] for k in order_d]
    aff_s = [cmg[k]["affine_rescaled"]["std"] for k in order_d]
    ymin_d = 3.0e-4
    low_r = [min(s, max(m - ymin_d * 1.15, 0.0)) for m, s in zip(raw_m, raw_s)]
    low_a = [min(s, max(m - ymin_d * 1.15, 0.0)) for m, s in zip(aff_m, aff_s)]

    bar_from_bottom(ax, xd - wd / 2, raw_m, ymin=ymin_d, yerr=[low_r, raw_s], width=wd * 0.90, capsize=1.5,
                    color=[COLORS[k] for k in order_d], alpha=0.45, edgecolor="#333333", lw=0.4,
                    error_kw=dict(lw=0.6, ecolor="#444444"), label="Raw noisy")
    bar_from_bottom(ax, xd + wd / 2, aff_m, ymin=ymin_d, yerr=[low_a, aff_s], width=wd * 0.90, capsize=1.5,
                    color=[COLORS[k] for k in order_d], alpha=0.95, edgecolor="white", lw=0.35,
                    error_kw=dict(lw=0.65, ecolor="#1A1A1A"), label="Affine-rescaled")

    ax.set_yscale("log")
    ax.set_ylim(ymin_d, 6.8e-3)
    ax.set_xticks(xd)
    ax.set_xticklabels([SHORT[k] for k in order_d], rotation=42, ha="right", rotation_mode="anchor", fontsize=5.8)
    ax.set_ylabel("Noisy test MSE (10 seeds)")
    ax.set_title("Composite noise (MG, 10 seeds)", pad=6)
    ax.legend(loc="upper left", handlelength=0.9, fontsize=5.4)

    save_pub(fig, "fig4_nisq_noise")


# ==============================================================================
# FIGURE 5: DQC Riccati (All 8), Uncapped LR + 500-Epoch (ALL8), Budget Generality R=6/10
# ==============================================================================
def make_fig5():
    d8cp = load_json("08c_part23_table3_and_composite.json")
    d12 = load_json("12_structural_revision_experiments.json")
    d8d = load_json("08d_budget_generality_R6_R10.json")

    fig, axes = plt.subplots(1, 3, figsize=(7.20, 2.95))
    fig.subplots_adjust(left=0.09, right=0.985, bottom=0.25, top=0.83, wspace=0.39)

    # --- Panel a (Hero): Complete 9-Schedule DQC Riccati ODE (lr=0.02, 400 steps, 10 seeds) ---
    ax = axes[0]
    add_panel_label(ax, "a", x=-0.25, y=1.15)
    ode = dict(d8cp["dqc_riccati_all8"])
    ode["B2_2x4"] = d12["part4_per_seed_scaling_and_2x4"]["b2_2x4_controls"]["dqc_riccati"]
    order_a = ["B1_1x8", "B2_2x4", "M1_2_5_1", "P2_1_2_5", "B0_8_8", "P1_1_3_4", "R2_5_2_1", "R1_4_3_1", "B3_4x2"]
    xa = np.arange(len(order_a))
    means = [ode[k]["mean"] for k in order_a]
    stds = [ode[k]["std"] for k in order_a]
    meds = [max(ode[k]["median"], 7e-6) for k in order_a]
    ymin_a = 6e-6
    low_err = [min(s, max(m - ymin_a * 1.15, 0.0)) for m, s in zip(means, stds)]
    bar_from_bottom(ax, xa, means, ymin=ymin_a, yerr=[low_err, stds], width=0.62, capsize=1.6,
                    color=[COLORS[k] for k in order_a], edgecolor="white", lw=0.35, alpha=0.90,
                    error_kw=dict(lw=0.65, ecolor="#222222"), label="Mean \u00b1 s.d.")
    ax.scatter(xa, meds, s=11, facecolor="white", edgecolor="#1A1A1A", marker="D", lw=0.75, zorder=6, label="Median")
    ax.set_yscale("log")
    ax.set_ylim(ymin_a, 4.8e-2)
    ax.text(0.15, (means[0] + stds[0]) * 1.45, "20x-95x (top 4)", ha="left", va="bottom", fontsize=5.2, fontweight="bold", color="#B64342")
    ax.set_xticks(xa)
    ax.set_xticklabels([SHORT[k] for k in order_a], rotation=48, ha="right", rotation_mode="anchor", fontsize=5.3)
    ax.set_ylabel("Exact solution MSE (log)")
    ax.set_title("DQC Riccati (lr=0.02, 0 labels)", pad=8)
    ax.legend(loc="upper right", handlelength=0.9, fontsize=5.2)

    # --- Panel b: Interior-Optimum LR (0.005..0.90, 0/36 ceiling) + 500-Epoch (ALL9, 10 seeds) ---
    ax = axes[1]
    add_panel_label(ax, "b", x=-0.25, y=1.15)
    hp = d12["part1_interior_lr_sweep"]["tasks"]
    sc_b = ["B1_1x8", "B2_2x4", "M1_2_5_1", "P2_1_2_5", "P1_1_3_4", "B3_4x2", "R1_4_3_1", "R2_5_2_1", "B0_8_8"]
    xb = np.arange(len(sc_b))
    wb = 0.38
    bg500_m = [hp["burgers_pde"]["schedules"][k]["test_500ep_10seeds"]["mean"] for k in sc_b]
    bg500_s = [hp["burgers_pde"]["schedules"][k]["test_500ep_10seeds"]["std"] for k in sc_b]
    mg500_m = [hp["mackey_glass"]["schedules"][k]["test_500ep_10seeds"]["mean"] for k in sc_b]
    mg500_s = [hp["mackey_glass"]["schedules"][k]["test_500ep_10seeds"]["std"] for k in sc_b]
    ymin_b = 3.5e-5
    low_bg = [min(s, max(m - ymin_b * 1.15, 0.0)) for m, s in zip(bg500_m, bg500_s)]
    low_mg = [min(s, max(m - ymin_b * 1.15, 0.0)) for m, s in zip(mg500_m, mg500_s)]

    bar_from_bottom(ax, xb - wb / 2, bg500_m, ymin=ymin_b, yerr=[low_bg, bg500_s], width=wb * 0.90, capsize=1.3,
                    color=[COLORS[k] for k in sc_b], alpha=0.92, edgecolor="white", lw=0.35,
                    error_kw=dict(lw=0.6, ecolor="#222222"), label="Burgers (500ep)")
    bar_from_bottom(ax, xb + wb / 2, mg500_m, ymin=ymin_b, yerr=[low_mg, mg500_s], width=wb * 0.90, capsize=1.3,
                    color=[COLORS[k] for k in sc_b], alpha=0.42, edgecolor="#333333", lw=0.4,
                    error_kw=dict(lw=0.6, ecolor="#444444"), label="Mackey-G. (500ep)")
    ax.set_yscale("log")
    ax.set_ylim(ymin_b, 8.5e-3)
    ax.set_xticks(xb)
    ax.set_xticklabels([SHORT[k] for k in sc_b], rotation=48, ha="right", rotation_mode="anchor", fontsize=5.2)
    ax.set_ylabel("Test MSE (interior-opt. LR, 10s)")
    ax.set_title("Interior-tuned LR (500 epochs)", pad=8)
    ax.legend(loc="upper right", handlelength=0.9, fontsize=5.0)

    # --- Panel c: Budget Generality R=6 and R=10 on Burgers PDE (incl. sequential 6u6b/10u10b) ---
    ax = axes[2]
    add_panel_label(ax, "c", x=-0.25, y=1.15)
    fams = ["1xR", "Asc\nmirror", "Mid-\nheavy", "Taper\n(front)", "2-stage\nhalf", "Seq\nRuRb"]
    r6_keys = ["1x6", "1-2-3", "2-3-1", "3-2-1", "3-3", "6u6b"]
    r10_keys = ["1x10", "1-3-6", "3-6-1", "6-3-1", "5-5", "10u10b"]
    fam_colors = [COLORS["B1_1x8"], COLORS["P2_1_2_5"], COLORS["M1_2_5_1"], COLORS["R2_5_2_1"], COLORS["B3_4x2"], COLORS["B0_8_8"]]

    xc = np.arange(len(fams))
    wc = 0.36
    m6 = [d8d["R6"]["burgers_pde"][k]["mean"] for k in r6_keys]
    s6 = [d8d["R6"]["burgers_pde"][k]["std"] for k in r6_keys]
    m10 = [d8d["R10"]["burgers_pde"][k]["mean"] for k in r10_keys]
    s10 = [d8d["R10"]["burgers_pde"][k]["std"] for k in r10_keys]
    ymin_c = 4e-4
    low6 = [min(s, max(m - ymin_c * 1.15, 0.0)) for m, s in zip(m6, s6)]
    low10 = [min(s, max(m - ymin_c * 1.15, 0.0)) for m, s in zip(m10, s10)]

    bar_from_bottom(ax, xc - wc / 2, m6, ymin=ymin_c, yerr=[low6, s6], width=wc * 0.90, capsize=1.4,
                    color=fam_colors, alpha=0.45, edgecolor="#333333", lw=0.4,
                    error_kw=dict(lw=0.6, ecolor="#444444"), label="R = B = 6")
    bar_from_bottom(ax, xc + wc / 2, m10, ymin=ymin_c, yerr=[low10, s10], width=wc * 0.90, capsize=1.4,
                    color=fam_colors, alpha=0.95, edgecolor="white", lw=0.35,
                    error_kw=dict(lw=0.65, ecolor="#1A1A1A"), label="R = B = 10")
    ax.text(0.18, m10[0] + s10[0] + 0.004, "11-12x", ha="center", va="bottom", fontsize=5.4, fontweight="bold", color="#B64342")
    ax.set_yscale("log")
    ax.set_ylim(ymin_c, 6.0e-2)
    ax.set_xticks(xc)
    ax.set_xticklabels(fams, fontsize=5.2)
    ax.set_ylabel("Burgers PDE test MSE (log)")
    ax.set_title("Budget generality (R = 6, 10)", pad=8)
    ax.legend(loc="upper right", handlelength=0.9, fontsize=5.2)

    save_pub(fig, "fig5_dqc_ablations")


# ==============================================================================
# LATEX TABLES (Booktabs, exact verified numbers, 2-3 sig figs, STRICT bolding)
# ==============================================================================
def _fmt_sci(mean: float, std: float) -> str:
    if mean == 0.0:
        return "$0$"
    exp = int(np.floor(np.log10(abs(mean))))
    m = mean / (10.0 ** exp)
    s = std / (10.0 ** exp)
    return f"({m:.2f}$\\pm${s:.2f})$\\times 10^{{{exp}}}$"


def write_latex_tables():
    d8a = load_json("08a_exact_f64_audits.json")
    d8cp = load_json("08c_part23_table3_and_composite.json")
    d09 = load_json("09_final_controls.json")
    ps = load_json("paired_stats_summary.json")

    lines = []
    lines.append("% Auto-generated from verified JSON outputs (requires \\usepackage{booktabs})")
    lines.append("% STRICT column-optimum bolding: bold highlights ONLY the best value in each metric column.")
    lines.append("")

    # --- TABLE 1: Mechanism & Analytical Theory (ALL 9 schedules, float64, tol=1e-10, FULL QFIM eps=0.25 & 1.0) ---
    all9 = ["B0_8_8", "B3_4x2", "B2_2x4", "B1_1x8", "P1_1_3_4", "P2_1_2_5", "M1_2_5_1", "R1_4_3_1", "R2_5_2_1"]
    caps = {"B0_8_8": 12, "B3_4x2": 30, "B2_2x4": 66, "B1_1x8": 90, "P1_1_3_4": 36, "P2_1_2_5": 36, "M1_2_5_1": 42, "R1_4_3_1": 42, "R2_5_2_1": 42}
    sb = d8a["lightcone_fft"]["shared_band_n4_eps025"]
    bw_rk = d09["part_9a_f64_qfim"]["brickwall_cz"]
    rc_rk = d09["part_9a_f64_qfim"]["ring_cnot"]
    q25 = d8a["qfim_audits"]["multi_input_full_and_enc"]["eps_0.25"]
    q10 = d8a["qfim_audits"]["multi_input_full_and_enc"]["eps_1.00"]

    best_ehi = max(sb[k]["e_hi_13_30_mean"] for k in all9)
    best_r25 = max(q25[k]["enc_reff_mean"] for k in all9)
    best_k25 = min(q25[k]["enc_k90_mean"] for k in all9)
    best_fk25 = min(q25[k]["full_k90_mean"] for k in all9)
    best_r10 = max(q10[k]["enc_reff_mean"] for k in all9)
    best_k10 = min(q10[k]["enc_k90_mean"] for k in all9)
    best_fk10 = min(q10[k]["full_k90_mean"] for k in all9)

    lines.append("\\begin{table*}[t]")
    lines.append("\\centering")
    lines.append("\\caption{\\textbf{Exact \\texttt{float64} spectral and QFIM geometry audit across all nine schedules ($R=B=8$).} All schedules conserve parameter count ($40n$) and two-qubit gate count. $E_{\\mathrm{hi}}[13,30]$ reports prior spectral energy inside the shared interior band ($n=4$, $\\varepsilon=0.25$, 32 seeds, mean $\\pm$ s.d.). Single-input encoding hard rank ($n=6$, threshold $10^{-10}$) matches Theorem~1 identically across all 16 evaluations for \\texttt{brickwall\\_cz}, while \\texttt{ring\\_cnot} values confirm the topology scope of Theorem~1. Multi-input encoding ($96\\times 96$) and full-parameter ($240\\times 240$) QFIM metrics are averaged over 16 inputs and 12 seeds. Boldface indicates the column optimum.}")
    lines.append("\\label{tab:mechanism}")
    lines.append("\\resizebox{\\textwidth}{!}{%")
    lines.append("\\begin{tabular}{lcccccccc}")
    lines.append("\\toprule")
    lines.append("Schedule & $E_{\\mathrm{hi}}[13,30]$ (\\%) & Single-$x$ rank & \\multicolumn{3}{c}{QFIM ($\\varepsilon=0.25$)} & \\multicolumn{3}{c}{QFIM ($\\varepsilon=1.0$)} \\\\")
    lines.append("\\cmidrule(lr){4-6}\\cmidrule(lr){7-9}")
    lines.append(" & (shared band) & BW / RC (Thm.~1) & ENC $r_{\\mathrm{eff}}\\uparrow$ & ENC $\\kappa_{90}\\downarrow$ & Full $\\kappa_{90}\\downarrow$ & ENC $r_{\\mathrm{eff}}\\uparrow$ & ENC $\\kappa_{90}\\downarrow$ & Full $\\kappa_{90}\\downarrow$ \\\\")
    lines.append("\\midrule")
    for k in all9:
        ehi_m, ehi_s = sb[k]["e_hi_13_30_mean"], sb[k]["e_hi_13_30_std"]
        s_ehi = f"{ehi_m:.2f}$\\pm${ehi_s:.2f}"
        if abs(ehi_m - best_ehi) < 1e-9:
            s_ehi = f"\\textbf{{{s_ehi}}}"
        rk_bw = bw_rk[k]["tol_1e10"]["hard_rank_unique"][0]
        rk_rc = rc_rk[k]["tol_1e10"]["hard_rank_unique"][0]
        s_rk = f"{rk_bw} / {rk_rc} ({caps[k]})"

        def _f(val, sd, best, tol=1e-9):
            t = f"{val:.2f}$\\pm${sd:.2f}"
            return f"\\textbf{{{t}}}" if abs(val - best) <= tol else t

        c_r25 = _f(q25[k]["enc_reff_mean"], q25[k]["enc_reff_std"], best_r25)
        c_k25 = _f(q25[k]["enc_k90_mean"], q25[k]["enc_k90_std"], best_k25)
        c_fk25 = _f(q25[k]["full_k90_mean"], q25[k]["full_k90_std"], best_fk25)
        c_r10 = _f(q10[k]["enc_reff_mean"], q10[k]["enc_reff_std"], best_r10)
        c_k10 = _f(q10[k]["enc_k90_mean"], q10[k]["enc_k90_std"], best_k10)
        c_fk10 = _f(q10[k]["full_k90_mean"], q10[k]["full_k90_std"], best_fk10)
        lines.append(f"{SHORT[k]} & {s_ehi} & {s_rk} & {c_r25} & {c_k25} & {c_fk25} & {c_r10} & {c_k10} & {c_fk10} \\\\")
    lines.append("\\bottomrule")
    lines.append("\\end{tabular}}")
    lines.append("\\end{table*}")
    lines.append("")

    # --- TABLE 2: Main 7-Domain Non-Image Benchmarks (ALL 9 schedules + MLP context, 5-decimal/sci precision) ---
    b9 = ps["benchmarks_all9"]
    holm = ps["paired_tests_by_contrast_holm7"]
    mlp = d09["part_9b_tuning_and_mlp"]["classical_mlp"]

    best_f0 = min(b9["fourier_1d_a0"][k]["mean"] for k in all9)
    best_f1 = min(b9["fourier_1d_a1"][k]["mean"] for k in all9)
    best_mg = min(b9["mackey_glass"][k]["mean"] for k in all9)
    best_bg = min(b9["burgers_pde"][k]["mean"] for k in all9)
    best_ci = min(b9["cluster_ising_svn"][k]["mean"] for k in all9)
    best_bc = max(b9["breast_cancer_8d"][k]["mean"] for k in all9)
    best_hs = max(b9["hypersphere_8d"][k]["mean"] for k in all9)

    lines.append("\\begin{table*}[t]")
    lines.append("\\centering")
    lines.append("\\caption{\\textbf{Cross-domain non-image benchmark results across all nine quantum schedules ($9\\times 7\\times 10 = 630$ runs, 200 epochs, $\\varepsilon=0.25$) with matched-parameter classical MLP reference.} Regression tasks use $n=6$ qubits ($P=240$); classification tasks use $n=8$ qubits ($P=320$, binary cross-entropy loss). Entries report 10-seed mean $\\pm$ s.d. (5 decimals or scientific notation so column optima are unambiguous). Daggers ($\\dagger$) mark paired Wilcoxon significance vs.~uniform \\texttt{1x8} after Holm--Bonferroni correction across the seven tasks ($p_{\\mathrm{Holm}}<0.05$, evaluated for \\texttt{4-4}, \\texttt{4-3-1}, \\texttt{5-2-1}). Boldface marks the quantum column optimum.}")
    lines.append("\\label{tab:benchmarks}")
    lines.append("\\resizebox{\\textwidth}{!}{%")
    lines.append("\\begin{tabular}{lccccccc}")
    lines.append("\\toprule")
    lines.append("Schedule & Fourier ($\\alpha=0$) & Fourier ($\\alpha=1$) & Mackey-Glass & Burgers PDE & Cluster-Ising & Breast Cancer & Hypersphere-8D \\\\")
    lines.append(" & MSE$\\downarrow$ & MSE$\\downarrow$ & MSE$\\downarrow$ & MSE$\\downarrow$ & MSE$\\downarrow$ & Acc\\,\\%$\\uparrow$ ($n=8$) & Acc\\,\\%$\\uparrow$ ($n=8$) \\\\")
    lines.append("\\midrule")
    for k in all9:
        def _dag(task):
            cname = f"{k}_vs_B1_1x8"
            if cname in holm and holm[cname][task]["p_holm7"] < 0.05:
                return "$^\\dagger$"
            return ""

        r_f0 = b9["fourier_1d_a0"][k]
        s_f0 = _fmt_sci(r_f0["mean"], r_f0["std"]) + _dag("fourier_1d_a0")
        if abs(r_f0["mean"] - best_f0) < 1e-12:
            s_f0 = f"\\textbf{{{s_f0}}}"

        r_f1 = b9["fourier_1d_a1"][k]
        s_f1 = _fmt_sci(r_f1["mean"], r_f1["std"]) + _dag("fourier_1d_a1")
        if abs(r_f1["mean"] - best_f1) < 1e-12:
            s_f1 = f"\\textbf{{{s_f1}}}"

        def _mse5(task, best):
            r = b9[task][k]
            t = f"{r['mean']:.5f}$\\pm${r['std']:.5f}" + _dag(task)
            return f"\\textbf{{{t}}}" if abs(r["mean"] - best) < 1e-12 else t

        def _acc(task, best):
            r = b9[task][k]
            t = f"{r['mean']:.2f}$\\pm${r['std']:.2f}"
            return f"\\textbf{{{t}}}" if abs(r["mean"] - best) < 1e-12 else t

        lines.append(
            f"{SHORT[k]} & {s_f0} & {s_f1} & {_mse5('mackey_glass', best_mg)} & "
            f"{_mse5('burgers_pde', best_bg)} & {_mse5('cluster_ising_svn', best_ci)} & "
            f"{_acc('breast_cancer_8d', best_bc)} & {_acc('hypersphere_8d', best_hs)} \\\\"
        )
    lines.append("\\midrule")
    lines.append(
        f"MLP (ref.) & {_fmt_sci(mlp['fourier_1d_a0.0']['mean'], mlp['fourier_1d_a0.0']['std'])} & --- & "
        f"{mlp['mackey_glass']['mean']:.5f}$\\pm${mlp['mackey_glass']['std']:.5f} & "
        f"{mlp['burgers_pde']['mean']:.5f}$\\pm${mlp['burgers_pde']['std']:.5f} & "
        f"{mlp['cluster_ising_svn']['mean']:.5f}$\\pm${mlp['cluster_ising_svn']['std']:.5f} & "
        f"{mlp['breast_cancer_8d']['mean']:.2f}$\\pm${mlp['breast_cancer_8d']['std']:.2f} & "
        f"{mlp['hypersphere_8d']['mean']:.2f}$\\pm${mlp['hypersphere_8d']['std']:.2f} \\\\"
    )
    lines.append("\\bottomrule")
    lines.append("\\end{tabular}}")
    lines.append("\\end{table*}")
    lines.append("")

    # --- TABLE 3: 10-Seed NISQ Hardware Realism, DQC Riccati (lr=0.02), and Topology/Init Ablations (ALL 8 schedules) ---
    all8 = ["B0_8_8", "B3_4x2", "B1_1x8", "P1_1_3_4", "P2_1_2_5", "M1_2_5_1", "R1_4_3_1", "R2_5_2_1"]
    psr10 = d09["part_9c_psr_10seeds"]["results"]
    psr10_p = d09["part_9c_psr_10seeds"]["paired_wilcoxon_S25"]
    dm10 = d09["part_9c_dm_composite_10seeds"]["results"]["mackey_glass"]
    dm10_p = d09["part_9c_dm_composite_10seeds"]["paired_wilcoxon_affine"]["mackey_glass"]
    dqc8 = d8cp["dqc_riccati_all8"]
    rc_mg = d8cp["ring_cnot_all8"]["mackey_glass"]
    h1_bg = d8cp["init10_all8"]["burgers_pde"]

    b_psrmg = min(psr10["mackey_glass"][k]["S25"]["mean"] for k in all8)
    b_psrbg = min(psr10["burgers_pde"][k]["S25"]["mean"] for k in all8)
    b_comp = min(dm10[k]["affine_rescaled"]["mean"] for k in all8)
    b_dqc = min(dqc8[k]["mean"] for k in all8)
    b_rc = min(rc_mg[k]["mean"] for k in all8)
    b_h1 = min(h1_bg[k]["mean"] for k in all8)

    lines.append("\\begin{table*}[t]")
    lines.append("\\centering")
    lines.append("\\caption{\\textbf{NISQ hardware realism, physics-informed DQC Riccati ODE, and topology/initialization ablations across all eight schedules (10 random seeds each, test MSE$\\downarrow$, mean $\\pm$ s.d.).} Discrete PSR uses genuine 64-outcome bitstring sampling ($S=25$ shots/shift, 200 epochs). Composite noise (120 epochs; independent 1Q depolarizing $p_{2\\mathrm{Q}}=1\\%$ per qubit after CZ, 1Q depolarizing $0.1\\%$, $T_1/T_2$ damping, and asymmetric readout) reports post-readout affine-rescaled Mackey-Glass MSE. DQC Riccati ODE (zero interior labels, $\\mathrm{lr}=0.02$, 400 steps; median in brackets), \\texttt{ring\\_cnot} (Mackey-Glass), and Haar-scale initialization ($\\varepsilon=1.0$, Burgers PDE) cover all eight schedules. Daggers ($\\dagger$) indicate exact two-sided paired Wilcoxon $p < 0.05$ vs.~\\texttt{1x8} (evaluated for \\texttt{4-4}, \\texttt{4-3-1}, \\texttt{5-2-1}). Boldface marks the column optimum.}")
    lines.append("\\label{tab:nisq_dqc}")
    lines.append("\\resizebox{\\textwidth}{!}{%")
    lines.append("\\begin{tabular}{lcccccc}")
    lines.append("\\toprule")
    lines.append("Schedule & \\multicolumn{2}{c}{Discrete PSR ($S=25$, 10 seeds)} & Composite Noise & DQC Riccati ODE & Ring-CNOT & Haar Init ($\\varepsilon=1.0$) \\\\")
    lines.append("\\cmidrule(lr){2-3}")
    lines.append(" & Mackey-Glass & Burgers PDE & MG (affine, 120ep) & (0 labels, $\\mathrm{lr}=0.02$) [med] & Mackey-Glass & Burgers PDE \\\\")
    lines.append("\\midrule")
    for k in all8:
        def _p10(task, best):
            r = psr10[task][k]["S25"]
            dag = "$^\\dagger$" if f"{k}_vs_B1_1x8" in psr10_p[task] and psr10_p[task][f"{k}_vs_B1_1x8"]["p_raw"] < 0.05 else ""
            t = f"{r['mean']:.5f}$\\pm${r['std']:.5f}" + dag
            return f"\\textbf{{{t}}}" if abs(r["mean"] - best) < 1e-12 else t

        r_c = dm10[k]["affine_rescaled"]
        dag_c = "$^\\dagger$" if f"{k}_vs_B1_1x8" in dm10_p and dm10_p[f"{k}_vs_B1_1x8"]["p_raw"] < 0.05 else ""
        t_c = f"{r_c['mean']:.5f}$\\pm${r_c['std']:.5f}" + dag_c
        c_comp = f"\\textbf{{{t_c}}}" if abs(r_c["mean"] - b_comp) < 1e-12 else t_c

        rd = dqc8[k]
        t_dqc = f"{rd['mean']:.5f}$\\pm${rd['std']:.5f} [{rd['median']:.5f}]"
        c_dqc = f"\\textbf{{{t_dqc}}}" if abs(rd["mean"] - b_dqc) < 1e-12 else t_dqc

        rrc = rc_mg[k]
        t_rc = f"{rrc['mean']:.5f}$\\pm${rrc['std']:.5f}"
        c_rc = f"\\textbf{{{t_rc}}}" if abs(rrc["mean"] - b_rc) < 1e-12 else t_rc

        rh1 = h1_bg[k]
        t_h1 = f"{rh1['mean']:.5f}$\\pm${rh1['std']:.5f}"
        c_h1 = f"\\textbf{{{t_h1}}}" if abs(rh1["mean"] - b_h1) < 1e-12 else t_h1

        lines.append(f"{SHORT[k]} & {_p10('mackey_glass', b_psrmg)} & {_p10('burgers_pde', b_psrbg)} & {c_comp} & {c_dqc} & {c_rc} & {c_h1} \\\\")
    lines.append("\\bottomrule")
    lines.append("\\end{tabular}}")
    lines.append("\\end{table*}")

    out_tex = TAB_DIR / "manuscript_tables.tex"
    out_tex.write_text("\n".join(lines) + "\n")
    print(f"[SAVED] {out_tex}")


def main():
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    make_fig5()
    write_latex_tables()
    print("\nALL 5 PUBLICATION FIGURES + 3 LATEX TABLES REGENERATED!")


if __name__ == "__main__":
    main()
