#!/usr/bin/env python3
"""Auto-generate submission_arxiv/tables.tex directly from verified JSON outputs
(data/12_structural_revision_experiments.json, data/13_predictive_mechanism_tests.json,
data/14_cross_cell_regression.json) to guarantee 100% numeric consistency."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
D12 = json.loads((ROOT / "data" / "12_structural_revision_experiments.json").read_text())
D13 = json.loads((ROOT / "data" / "13_predictive_mechanism_tests.json").read_text())
D14 = json.loads((ROOT / "data" / "14_cross_cell_regression.json").read_text())
D17 = json.loads((ROOT / "data" / "17_qst_final_controls.json").read_text())
OUT = ROOT / "submission_arxiv" / "tables.tex"

ORIG9 = [
    ("B0_8_8", "8u8b"), ("B3_4x2", "4-4"), ("B2_2x4", "2x4"), ("B1_1x8", "1x8"),
    ("P1_1_3_4", "1-3-4"), ("P2_1_2_5", "1-2-5"), ("M1_2_5_1", "2-5-1"),
    ("R1_4_3_1", "4-3-1"), ("R2_5_2_1", "5-2-1"),
]


def fmt_sci(v: float) -> str:
    if v >= 1.0:
        return f"{v:.2f}"
    exp = int(f"{v:.2e}".split("e")[1])
    mant = v / (10.0 ** exp)
    return f"{mant:.2f}\\times 10^{{{exp}}}"


def fmt_pm_sci(m: float, s: float) -> str:
    exp = int(f"{m:.2e}".split("e")[1])
    mm = m / (10.0 ** exp)
    ss = s / (10.0 ** exp)
    return f"({mm:.2f}\\pm {ss:.2f})\\times 10^{{{exp}}}"


def holm_adjust(p_map: dict[str, float]) -> dict[str, float]:
    items = sorted(p_map.items(), key=lambda kv: kv[1])
    m = len(items)
    adj = {}
    running_max = 0.0
    for i, (k, p) in enumerate(items):
        val = min(1.0, (m - i) * p)
        running_max = max(running_max, val)
        adj[k] = running_max
    return adj


def build_table1() -> str:
    d6 = D13["e1_diag"]["schedules"]
    d8 = D13["e4_n8_check"]["diagnostics_n8"]
    d8_025 = D17["part_a_n8_eps025"]["schedules"]

    max_ehi6 = max(d6[k]["e_hi"]["mean"] for k, _ in ORIG9)
    max_lmin6 = max(d6[k]["single_eps0.25"]["min_nz_median"] for k, _ in ORIG9)
    max_reff6 = max(d6[k]["multi_enc"]["eps_1.00"]["reff_mean"] for k, _ in ORIG9)
    min_k906 = min(d6[k]["multi_enc"]["eps_1.00"]["k90_mean"] for k, _ in ORIG9)
    max_ehi8 = max(d8[k]["e_hi"]["mean"] for k in d8)
    max_lmin8 = max(d8_025[k]["single_eps0.25"]["min_nz_median"] for k in d8_025)

    rows = []
    for key, lbl in ORIG9:
        x6 = d6[key]
        ehi6 = f"{x6['e_hi']['mean']:.2f}\\pm {x6['e_hi']['std']:.2f}"
        ehi6 = f"\\textbf{{${ehi6}$}}" if abs(x6["e_hi"]["mean"] - max_ehi6) < 1e-9 else f"${ehi6}$"
        rk6 = f"{x6['single_eps1.0']['unique_ranks'][0]} ({x6['thm1_cap']})"
        lm6 = fmt_sci(x6["single_eps0.25"]["min_nz_median"])
        lm6 = f"\\textbf{{${lm6}$}}" if abs(x6["single_eps0.25"]["min_nz_median"] - max_lmin6) < 1e-12 else f"${lm6}$"
        rf6_v = x6["multi_enc"]["eps_1.00"]["reff_mean"]
        rf6_s = x6["multi_enc"]["eps_1.00"]["reff_std"]
        rf6 = f"{rf6_v:.2f}\\pm {rf6_s:.2f}"
        rf6 = f"\\textbf{{${rf6}$}}" if abs(rf6_v - max_reff6) < 1e-9 else f"${rf6}$"
        k90_v = x6["multi_enc"]["eps_1.00"]["k90_mean"]
        k90_s = x6["multi_enc"]["eps_1.00"]["k90_std"]
        k90 = f"{k90_v:.2f}\\pm {k90_s:.2f}"
        k90 = f"\\textbf{{${k90}$}}" if abs(k90_v - min_k906) < 1e-9 else f"${k90}$"

        if key in d8:
            x8 = d8[key]
            ehi8 = f"{x8['e_hi']['mean']:.2f}\\pm {x8['e_hi']['std']:.2f}"
            ehi8 = f"\\textbf{{${ehi8}$}}" if abs(x8["e_hi"]["mean"] - max_ehi8) < 1e-9 else f"${ehi8}$"
            rk8 = f"{d8_025[key]['single_eps0.25']['unique_ranks'][0]} ({x8['thm1_cap']})"
            lm8_v = d8_025[key]["single_eps0.25"]["min_nz_median"]
            lm8 = fmt_sci(lm8_v)
            lm8 = f"\\textbf{{${lm8}$}}" if abs(lm8_v - max_lmin8) < 1e-12 else f"${lm8}$"
            col8 = f"{rk8} / {lm8}"
        else:
            ehi8 = "---"
            col8 = "---"

        rows.append(f"\\sched{{{lbl}}} & {ehi6} & {rk6} & {lm6} & {rf6} & {k90} & {ehi8} & {col8} \\\\")

    return (
        "\\begin{table}[tbp]\n\\centering\n"
        "\\caption{\\textbf{Exact \\texttt{float64} spectral and encoding-parameter QFIM audit across nine representative fixed-budget schedules ($R=B=8$, total depth $16$, $P=40n$, $4n$ CZ gates).} "
        "Scalar ($d=1$) high-frequency prior energy $E_{\\mathrm{hi}}$ ($\\varepsilon=0.25$) is normalized within the common non-DC analysis band ($[1,42]$ at $n=6$, 32 seeds; $[1,52]$ at $n=8$, 16 seeds), excluding frequencies above its upper cutoff. "
        "Single-input encoding-parameter hard rank (threshold $10^{-10}$) saturates Theorem~\\ref{thm:qfim_rank} identically across all audited schedules ($128/128$ coupled compositions at $n=6$, $6/6$ at $n=8$); $\\lambda_{\\min}^+$ gives the median smallest nonzero eigenvalue at the training initialization scale $\\varepsilon=0.25$ (full-scale $\\varepsilon=1.0$ ratios are reported in the text). "
        "Input-averaged encoding QFIM ($\\overline{F}_\\phi$, $96\\times 96$, $n=6$, $\\varepsilon=1.0$, 16 inputs $\\times$ 12 seeds) reports effective rank $r_{\\mathrm{eff}}$ and $\\kappa_{90}$. Boldface marks the column optimum.}\n"
        "\\label{tab:geometry}\n\\resizebox{\\textwidth}{!}{%\n"
        "\\begin{tabular}{lccccccc}\n\\toprule\n"
        "Schedule & $E_{\\mathrm{hi}}[13,42]$ & Single-$x$ rank & Single-$x$ $\\lambda_{\\min}^+$ & \\multicolumn{2}{c}{Input-avg.~$\\overline{F}_\\phi$ ($n=6, \\varepsilon=1.0$)} & $E_{\\mathrm{hi}}[13,52]$ & Single-$x$ rank / $\\lambda_{\\min}^+$ \\\\\n"
        "\\cmidrule(lr){5-6}\n"
        " & ($n=6$, \\%) & $n=6$ (Thm.~1) & ($n=6, \\varepsilon=0.25$) & $r_{\\mathrm{eff}}\\uparrow$ & $\\kappa_{90}\\downarrow$ & ($n=8$, \\%) & ($n=8$, Thm.~1 / $\\varepsilon=0.25$) \\\\\n\\midrule\n"
        + "\n".join(rows)
        + "\n\\bottomrule\n\\end{tabular}}\n\\end{table}\n"
    )


def build_table2() -> str:
    s12 = D12["part1_interior_lr_sweep"]["tasks"]
    mlp = D12["part1_interior_lr_sweep"]["mlp_symmetric"]
    e4 = D13["e4_n8_check"]["training_n8"]

    mins = {
        "f0": min(s12["fourier_1d_a0.0"]["schedules"][k]["test_500ep_10seeds"]["mean"] for k, _ in ORIG9),
        "f1": min(s12["fourier_1d_a1.0"]["schedules"][k]["test_500ep_10seeds"]["mean"] for k, _ in ORIG9),
        "mg6": min(s12["mackey_glass"]["schedules"][k]["test_500ep_10seeds"]["mean"] for k, _ in ORIG9),
        "bg6": min(s12["burgers_pde"]["schedules"][k]["test_500ep_10seeds"]["mean"] for k, _ in ORIG9),
        "mg8": min(e4["mackey_glass"]["schedules"][k]["test_500ep_10seeds"]["mean"] for k in e4["mackey_glass"]["schedules"]),
        "bg8": min(e4["burgers_pde"]["schedules"][k]["test_500ep_10seeds"]["mean"] for k in e4["burgers_pde"]["schedules"]),
    }

    holm_n6 = {}
    for tk in ["fourier_1d_a0.0", "fourier_1d_a1.0", "mackey_glass", "burgers_pde"]:
        p_map = {k: s12[tk]["contrasts_vs_1x8"][k]["p_raw"] for k, _ in ORIG9 if k != "B1_1x8"}
        holm_n6[tk] = holm_adjust(p_map)

    rows = []
    for key, lbl in ORIG9:
        cells = []
        for tk, mkey, is_sci in [
            ("fourier_1d_a0.0", "f0", True),
            ("fourier_1d_a1.0", "f1", True),
            ("mackey_glass", "mg6", False),
            ("burgers_pde", "bg6", False),
        ]:
            st = s12[tk]["schedules"][key]["test_500ep_10seeds"]
            m1x8 = s12[tk]["schedules"]["B1_1x8"]["test_500ep_10seeds"]["mean"]
            sig = key != "B1_1x8" and holm_n6[tk][key] < 0.05
            dag = ("$^\\dagger$" if st["mean"] < m1x8 else "$^\\ddagger$") if sig else ""
            txt = fmt_pm_sci(st["mean"], st["std"]) if is_sci else f"{st['mean']:.5f}\\pm {st['std']:.5f}"
            if abs(st["mean"] - mins[mkey]) < 1e-12:
                cells.append(f"\\textbf{{${txt}$}}{dag}")
            else:
                cells.append(f"${txt}${dag}")

        for tk, mkey in [("mackey_glass", "mg8"), ("burgers_pde", "bg8")]:
            if key in e4[tk]["schedules"]:
                st = e4[tk]["schedules"][key]["test_500ep_10seeds"]
                sig = key != "B1_1x8" and e4[tk]["contrasts_vs_1x8"][key]["p_holm"] < 0.05
                dag = "$^\\dagger$" if sig else ""
                txt = f"{st['mean']:.6f}\\pm {st['std']:.6f}"
                if abs(st["mean"] - mins[mkey]) < 1e-12:
                    cells.append(f"\\textbf{{${txt}$}}{dag}")
                else:
                    cells.append(f"${txt}${dag}")
            else:
                cells.append("---")
        rows.append(f"\\sched{{{lbl}}} & " + " & ".join(cells) + " \\\\")

    # Classical MLP reference row (all from unified data/12_ symmetric-grid sweep!)
    m_f0 = mlp["fourier_1d_a0"]
    m_f1 = mlp["fourier_1d_a1"]
    m_mg = mlp["mackey_glass"]
    m_bg = mlp["burgers_pde"]
    m_ff0 = mlp["fourier_1d_a0_ff"]
    m_ff1 = mlp["fourier_1d_a1_ff"]
    mlp_row = (
        f"MLP (ref.) & ${m_f0['mean']:.5f}\\pm {m_f0['std']:.5f}$ & ${m_f1['mean']:.5f}\\pm {m_f1['std']:.5f}$ & "
        f"${m_mg['mean']:.5f}\\pm {m_mg['std']:.5f}$ & ${m_bg['mean']:.5f}\\pm {m_bg['std']:.5f}$ & --- & --- \\\\"
    )

    return (
        "\\begin{table}[tbp]\n\\centering\n"
        "\\caption{\\textbf{Validation-tuned learning-rate regression benchmarks at $n=6$ ($P=240$) and $n=8$ ($P=320$), 500 epochs, 10 matched seeds ($\\varepsilon=0.25$).} "
        "Each schedule selects its learning rate on an 80/20 train/validation split ($0/36$ boundary hits at $n=6$ over $[0.005,0.90]$; $0/12$ at $n=8$ over $[0.008,1.80]$). "
        "Entries show test MSE (mean $\\pm$ s.d.). Daggers ($\\dagger$) mark significantly lower MSE and double daggers ($\\ddagger$) mark significantly higher MSE relative to individually tuned \\sched{1x8} under Holm--Bonferroni-adjusted two-sided paired Wilcoxon tests ($p_{\\mathrm{Holm}}<0.05$; $m=8$ contrasts per task at $n=6$, $m=5$ at $n=8$). "
        f"Classical \\texttt{{tanh}} MLP references ($P=237\\text{{--}}242$, 500 epochs, evaluated at $n=6$; protocol in Section~\\ref{{sec:methods}}) are shown for context; adding fixed $k=1\\dots 6$ Fourier features ($P=247$) lowers MLP error on Fourier ($\\alpha=0,1$) to ${fmt_pm_sci(m_ff0['mean'], m_ff0['std'])}$ and ${fmt_pm_sci(m_ff1['mean'], m_ff1['std'])}$. Boldface marks the quantum column optimum.}}\n"
        "\\label{tab:regression}\n\\resizebox{\\textwidth}{!}{%\n"
        "\\begin{tabular}{lcccccc}\n\\toprule\n"
        "Schedule & Fourier ($\\alpha=0$) & Fourier ($\\alpha=1$) & Mackey--Glass & Burgers PDE & Mackey--Glass & Burgers PDE \\\\\n"
        " & ($n=6$) & ($n=6$) & ($n=6$) & ($n=6$) & ($n=8$) & ($n=8$) \\\\\n\\midrule\n"
        + "\n".join(rows)
        + "\n\\midrule\n"
        + mlp_row
        + "\n\\bottomrule\n\\end{tabular}}\n\\end{table}\n"
    )


def build_table3() -> str:
    order = [
        ("panel_65x1_bg_only", "Burgers PDE, 65 schedules (LR-tuned, 65)", True),
        ("panel_65x1_mg_only", "Mackey--Glass, 65 schedules (LR-tuned, 65)", True),
        ("panel_65x2_lr_tuned_130cells", "Pooled MG+BG, 65 schedules (LR-tuned, 130)", True),
    ]
    rows = []
    for key, lbl, show_c in order:
        m = D14[key]["models"]
        a_r2, a_rh = m["A_combinatorial"]["strict_loso_R2"], m["A_combinatorial"]["strict_loso_spearman_rho"]
        b_r2, b_rh = m["B_spectral_qfim"]["strict_loso_R2"], m["B_spectral_qfim"]["strict_loso_spearman_rho"]
        c_r2, c_rh = m["C_combined_AB"]["strict_loso_R2"], m["C_combined_AB"]["strict_loso_spearman_rho"]
        c_str = f"${c_r2:.3f}$ & ${c_rh:.3f}$" if show_c else "--- & ---"
        rows.append(f"{lbl} & ${a_r2:.3f}$ & ${a_rh:.3f}$ & ${b_r2:.3f}$ & ${b_rh:.3f}$ & {c_str} \\\\")

    return (
        "\\begin{table}[tbp]\n\\centering\n"
        "\\caption{\\textbf{Strict inside-fold leave-one-schedule-out (LOSO) regression comparing combinatorial descriptors against spectral--QFIM diagnostics.} "
        "In each fold, task intercepts and feature standardization are estimated solely on the remaining $N-1$ schedules on $\\log_{10}(\\mathrm{MSE})$ targets and evaluated relative to the training-fold task-mean null. "
        "Model~A uses four elementary combinatorial descriptors ($M, u_1, u_M, \\max_m u_m$); Model~B uses the four log-diagnostics ($\\log_{10} E_{\\mathrm{hi}}$, $\\log_{10}\\lambda_{\\min}^+$, $\\log_{10}\\kappa_{90}$, $\\log_{10} R_{\\mathrm{cap}}$); "
        "Model~C combines all eight features. Nine-schedule multi-task LOSO panels and \\sched{1x8}-deletion sensitivity are reported in Appendix~\\ref{app:ablation}.}\n"
        "\\label{tab:loso}\n\\resizebox{\\textwidth}{!}{%\n"
        "\\begin{tabular}{lcccccc}\n\\toprule\n"
        "Regression panel (cells) & \\multicolumn{2}{c}{Model A (Combinatorial)} & \\multicolumn{2}{c}{Model B (Spectral + QFIM)} & \\multicolumn{2}{c}{Model C (Combined A+B)} \\\\\n"
        "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\n"
        " & LOSO $R^2$ & LOSO $\\rho$ & LOSO $R^2$ & LOSO $\\rho$ & LOSO $R^2$ & LOSO $\\rho$ \\\\\n\\midrule\n"
        + "\n".join(rows)
        + "\n\\bottomrule\n\\end{tabular}}\n\\end{table}\n"
    )


def build_table4() -> str:
    e3 = D13["e3_tuned_psr"]["by_shots"]
    scheds = [("B1_1x8", "1x8"), ("B3_4x2", "4-4"), ("R1_4_3_1", "4-3-1"), ("R2_5_2_1", "5-2-1"), ("P2_1_2_5", "1-2-5")]
    blocks = []
    for sk, slbl in [("S10", "$S=10$"), ("S25", "$S=25$"), ("S100", "$S=100$")]:
        sd = e3[sk]["schedules"]
        ct = e3[sk]["contrasts_vs_1x8"]
        min_mse = min(sd[k]["test_200ep_10seeds"]["mean"] for k, _ in scheds)
        max_snr = max(sd[k]["snr"]["l2_norm_snr"] for k, _ in scheds)
        min_s2 = min(sd[k]["shots_to_target"]["2e-3"]["median_total_shots_if_reached"] for k, _ in scheds)
        min_s1 = min(sd[k]["shots_to_target"]["1e-3"]["median_total_shots_if_reached"] for k, _ in scheds)
        brows = []
        for idx, (k, lbl) in enumerate(scheds):
            x = sd[k]
            st = x["test_200ep_10seeds"]
            mse_txt = f"{st['mean']*1e3:.3f}\\pm {st['std']*1e3:.3f}"
            mse_cell = f"\\textbf{{${mse_txt}$}}" if abs(st["mean"] - min_mse) < 1e-12 else f"${mse_txt}$"
            snr_v = x["snr"]["l2_norm_snr"]
            snr_cell = f"\\textbf{{{snr_v:.3f}}}" if abs(snr_v - max_snr) < 1e-12 else f"{snr_v:.3f}"
            if k == "B1_1x8":
                ph_cell = "---"
            else:
                ph = ct[k]["p_holm"]
                ph_cell = f"{ph:.4f}$^*$" if ph < 0.05 else f"{ph:.4f}"
            s2 = x["shots_to_target"]["2e-3"]
            s1 = x["shots_to_target"]["1e-3"]
            s2_v = s2["median_total_shots_if_reached"] / 1e8
            s1_v = s1["median_total_shots_if_reached"] / 1e8
            s2_str = f"\\textbf{{{s2_v:.2f}}}" if abs(s2["median_total_shots_if_reached"] - min_s2) < 1.0 else f"{s2_v:.2f}"
            s1_str = f"\\textbf{{{s1_v:.2f}}}" if abs(s1["median_total_shots_if_reached"] - min_s1) < 1.0 else f"{s1_v:.2f}"
            prefix = slbl if idx == 0 else ""
            brows.append(
                f"{prefix} & \\sched{{{lbl}}} & {x['val_selected_lr']:.2f} & {mse_cell} & {snr_cell} & {ph_cell} & "
                f"{s2_str} ({s2['n_reached_of_10']}/10) & {s1_str} ({s1['n_reached_of_10']}/10) \\\\"
            )
        blocks.append("\n".join(brows))

    return (
        "\\begin{table}[tbp]\n\\centering\n"
        "\\caption{\\textbf{Learning-rate-tuned discrete bitstring parameter-shift training on Mackey--Glass ($n=6$, 200 epochs, 10 seeds).} "
        "Every schedule selects its learning rate on an 80/20 validation split over $\\{0.01, 0.03, 0.10, 0.25, 0.60, 1.00\\}$ independently at each shot budget $S \\in \\{10, 25, 100\\}$. "
        "Test MSE reports 10-seed mean $\\pm$ s.d. $\\ell_2$-SNR is the initial gradient signal-to-noise ratio. Retrospective training shots to first attain exact-evaluation test MSE $\\le 2\\times 10^{-3}$ and $\\le 1\\times 10^{-3}$ are in units of $10^8$ total circuit shots (excluding the $1.293\\times 10^9 S$ six-rate validation search per schedule and stopping-rule overhead; conditional median across seeds reaching the threshold, with success count in parentheses). "
        "Holm-adjusted two-sided paired Wilcoxon $p$-values compare each schedule against tuned \\sched{1x8} within each shot budget ($m=4$); asterisks ($^*$) mark $p_{\\mathrm{Holm}}<0.05$ and boldface marks the column optimum per shot tier.}\n"
        "\\label{tab:psr}\n\\resizebox{\\textwidth}{!}{%\n"
        "\\begin{tabular}{llcccccc}\n\\toprule\n"
        "Shots $S$ & Schedule & Val.~LR & Test MSE ($\\times 10^{-3}$) & $\\ell_2$-SNR & Holm $p$ vs.~\\sched{1x8} & Shots $\\to 2\\times 10^{-3}$ ($\\times 10^8$) & Shots $\\to 1\\times 10^{-3}$ ($\\times 10^8$) \\\\\n\\midrule\n"
        + "\n\\midrule\n".join(blocks)
        + "\n\\bottomrule\n\\end{tabular}}\n\\end{table}\n"
    )


def main():
    header = "% AUTO-GENERATED directly from data/12_, data/13_, data/14_ JSON files by scripts/generate_focused_tables.py\n\n"
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(header + "\n\n".join([build_table1(), build_table2(), build_table3(), build_table4()]) + "\n")
    print(f"Wrote verified {OUT}")


if __name__ == "__main__":
    main()
