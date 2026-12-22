#!/usr/bin/env python3
"""Generate the five main-text tables from saved experiment results."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
D12 = json.loads(
    (ROOT / "data" / "12_structural_revision_experiments.json").read_text()
)
D13 = json.loads((ROOT / "data" / "13_predictive_mechanism_tests.json").read_text())
D14 = json.loads((ROOT / "data" / "14_cross_cell_regression.json").read_text())
D17 = json.loads((ROOT / "data" / "17_qst_final_controls.json").read_text())
OUT = ROOT / "tables_focused" / "tables.tex"

ORIG9 = [
    ("B0_8_8", "8u8b"),
    ("B3_4x2", "4-4"),
    ("B2_2x4", "2x4"),
    ("B1_1x8", "1x8"),
    ("P1_1_3_4", "1-3-4"),
    ("P2_1_2_5", "1-2-5"),
    ("M1_2_5_1", "2-5-1"),
    ("R1_4_3_1", "4-3-1"),
    ("R2_5_2_1", "5-2-1"),
]


def fmt_sci(v: float) -> str:
    if v >= 1.0:
        return f"{v:.2f}"
    exp = int(f"{v:.2e}".split("e")[1])
    mant = v / (10.0**exp)
    return f"{mant:.2f}\\times 10^{{{exp}}}"


def fmt_pm_sci(m: float, s: float) -> str:
    exp = int(f"{m:.2e}".split("e")[1])
    mm = m / (10.0**exp)
    ss = s / (10.0**exp)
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
        ehi6 = (
            f"\\textbf{{${ehi6}$}}"
            if abs(x6["e_hi"]["mean"] - max_ehi6) < 1e-9
            else f"${ehi6}$"
        )
        rk6 = f"{x6['single_eps1.0']['unique_ranks'][0]} ({x6['thm1_cap']})"
        lm6 = fmt_sci(x6["single_eps0.25"]["min_nz_median"])
        lm6 = (
            f"\\textbf{{${lm6}$}}"
            if abs(x6["single_eps0.25"]["min_nz_median"] - max_lmin6) < 1e-12
            else f"${lm6}$"
        )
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
            ehi8 = (
                f"\\textbf{{${ehi8}$}}"
                if abs(x8["e_hi"]["mean"] - max_ehi8) < 1e-9
                else f"${ehi8}$"
            )
            rk8 = (
                f"{d8_025[key]['single_eps0.25']['unique_ranks'][0]} ({x8['thm1_cap']})"
            )
            lm8_v = d8_025[key]["single_eps0.25"]["min_nz_median"]
            lm8 = fmt_sci(lm8_v)
            lm8 = (
                f"\\textbf{{${lm8}$}}" if abs(lm8_v - max_lmin8) < 1e-12 else f"${lm8}$"
            )
            col8 = f"{rk8} / {lm8}"
        else:
            ehi8 = "---"
            col8 = "---"

        rows.append(
            f"\\sched{{{lbl}}} & {ehi6} & {rk6} & {lm6} & {rf6} & {k90} & {ehi8} & {col8} \\\\"
        )

    return r"""\begin{table}[tbp]
\centering
\caption{Frequency content and state sensitivity for nine schedules. $E_{\mathrm{hi}}$ gives the percentage of power at frequencies 13 and above in the indicated band. Parentheses give the predicted rank bound. We report the median smallest positive eigenvalue at $\varepsilon=0.25$ and the effective rank and condition number of the input-averaged matrix at $\varepsilon=1$. Bold entries mark the best values in the indicated direction.}
\label{tab:geometry}
\setlength{\tabcolsep}{3pt}
\resizebox{\textwidth}{!}{%
\begin{tabular}{lccccccc}
\toprule
Schedule & $E_{\mathrm{hi}}[13,42]$ & Single-$x$ rank & Single-$x$ $\lambda_{\min}^+$ & \multicolumn{2}{c}{Input-avg.~$\overline{F}_\phi$ ($n=6, \varepsilon=1.0$)} & $E_{\mathrm{hi}}[13,52]$ & Single-$x$ rank / $\lambda_{\min}^+$ \\
\cmidrule(lr){5-6}
 & ($n=6$, \%) & $n=6$ (Thm.~1) & ($n=6, \varepsilon=0.25$) & $r_{\mathrm{eff}}\uparrow$ & $\kappa_{90}\downarrow$ & ($n=8$, \%) & ($n=8$, Thm.~1 / $\varepsilon=0.25$) \\
\midrule
""" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}}\n\\end{table}\n"


def build_table3() -> str:
    from scipy.stats import wilcoxon

    s12 = D12["part1_interior_lr_sweep"]["tasks"].copy()
    rows128 = json.loads((ROOT / "data/21_formal128/results.json").read_text())
    ids = {
        "-".join(map(str, D13["e1_diag"]["schedules"][k]["parts"])): k for k, _ in ORIG9
    }
    for task in ("mackey_glass", "burgers_pde"):
        matched = {
            ids[r["schedule"]]: r
            for r in rows128
            if r["task"] == task and r["schedule"] in ids
        }
        assert len(matched) == 9
        base = matched["B1_1x8"]["per_seed"]
        s12[task] = {
            "schedules": {k: {"test_500ep_10seeds": r} for k, r in matched.items()},
            "contrasts_vs_1x8": {
                k: {
                    "p_raw": float(wilcoxon(r["per_seed"], base, method="exact").pvalue)
                }
                for k, r in matched.items()
                if k != "B1_1x8"
            },
        }
    mlp = D12["part1_interior_lr_sweep"]["mlp_symmetric"]
    e4 = D13["e4_n8_check"]["training_n8"]

    def scaled(st, task):
        factor = 1e4 if task == "mackey_glass" else 1e3
        return f"{st['mean'] * factor:.3f}\\pm {st['std'] * factor:.3f}"

    mins = {
        "f0": min(
            s12["fourier_1d_a0.0"]["schedules"][k]["test_500ep_10seeds"]["mean"]
            for k, _ in ORIG9
        ),
        "f1": min(
            s12["fourier_1d_a1.0"]["schedules"][k]["test_500ep_10seeds"]["mean"]
            for k, _ in ORIG9
        ),
        "mg6": min(
            s12["mackey_glass"]["schedules"][k]["test_500ep_10seeds"]["mean"]
            for k, _ in ORIG9
        ),
        "bg6": min(
            s12["burgers_pde"]["schedules"][k]["test_500ep_10seeds"]["mean"]
            for k, _ in ORIG9
        ),
        "mg8": min(
            e4["mackey_glass"]["schedules"][k]["test_500ep_10seeds"]["mean"]
            for k in e4["mackey_glass"]["schedules"]
        ),
        "bg8": min(
            e4["burgers_pde"]["schedules"][k]["test_500ep_10seeds"]["mean"]
            for k in e4["burgers_pde"]["schedules"]
        ),
    }

    holm_n6 = {}
    for tk in ["fourier_1d_a0.0", "fourier_1d_a1.0", "mackey_glass", "burgers_pde"]:
        p_map = {
            k: s12[tk]["contrasts_vs_1x8"][k]["p_raw"]
            for k, _ in ORIG9
            if k != "B1_1x8"
        }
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
            dag = (
                ("$^\\dagger$" if st["mean"] < m1x8 else "$^\\ddagger$") if sig else ""
            )
            txt = fmt_pm_sci(st["mean"], st["std"]) if is_sci else scaled(st, tk)
            if abs(st["mean"] - mins[mkey]) < 1e-12:
                cells.append(f"{{\\boldmath${txt}$}}{dag}")
            else:
                cells.append(f"${txt}${dag}")

        for tk, mkey in [("mackey_glass", "mg8"), ("burgers_pde", "bg8")]:
            if key in e4[tk]["schedules"]:
                st = e4[tk]["schedules"][key]["test_500ep_10seeds"]
                sig = (
                    key != "B1_1x8" and e4[tk]["contrasts_vs_1x8"][key]["p_holm"] < 0.05
                )
                dag = "$^\\dagger$" if sig else ""
                txt = scaled(st, tk)
                if abs(st["mean"] - mins[mkey]) < 1e-12:
                    cells.append(f"{{\\boldmath${txt}$}}{dag}")
                else:
                    cells.append(f"${txt}${dag}")
            else:
                cells.append("---")
        rows.append(f"\\sched{{{lbl}}} & " + " & ".join(cells) + " \\\\")

    # Classical reference uses a separate validation budget.
    m_f0 = mlp["fourier_1d_a0"]
    m_f1 = mlp["fourier_1d_a1"]
    m_mg = mlp["mackey_glass"]
    m_bg = mlp["burgers_pde"]
    mlp_row = (
        f"MLP (ref.) & ${m_f0['mean']:.5f}\\pm {m_f0['std']:.5f}$ & ${m_f1['mean']:.5f}\\pm {m_f1['std']:.5f}$ & "
        f"${scaled(m_mg, 'mackey_glass')}$ & ${scaled(m_bg, 'burgers_pde')}$ & --- & --- \\\\"
    )

    return (
        r"""\begin{table}[tbp]
\centering
\caption{Test MSE after 500 epochs (mean $\pm$ standard deviation over ten seeds, $\varepsilon=0.25$). The six-qubit quantum results for Mackey--Glass and Burgers use the common 13-rate protocol. Fourier, eight-qubit and MLP results use separate searches. Bold marks the lowest quantum mean shown per column. Daggers indicate lower ($\dagger$) or higher ($\ddagger$) error than \sched{1x8} in paired tests after Holm correction ($p<0.05$).}
\label{tab:regression}
\setlength{\tabcolsep}{3pt}
\resizebox{\textwidth}{!}{%
\begin{tabular}{lcccccc}
\toprule
& \multicolumn{2}{c}{Fourier ($n=6$)} & \multicolumn{2}{c}{Common protocol ($n=6$)} & \multicolumn{2}{c}{Width check ($n=8$)} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}
Schedule & $\alpha=0$ & $\alpha=1$ & Mackey--Glass & Burgers & Mackey--Glass & Burgers \\
 & & & ($\times 10^{-4}$) & ($\times 10^{-3}$) & ($\times 10^{-4}$) & ($\times 10^{-3}$) \\
\midrule
"""
        + "\n".join(rows)
        + "\n\\midrule\n"
        + mlp_row
        + "\n\\bottomrule\n\\end{tabular}}\n\\end{table}\n"
    )


def build_table4() -> str:
    order = [
        ("matched_bg", "Burgers (65)", True),
        ("matched_mg", "Mackey--Glass (65)", True),
        (
            "matched_pooled",
            "Both tasks (130)",
            True,
        ),
    ]
    rows = []
    for key, lbl, show_c in order:
        m = D14[key]["models"]
        a_r2, a_rh = (
            m["A_combinatorial"]["strict_loso_R2"],
            m["A_combinatorial"]["strict_loso_spearman_rho"],
        )
        b_r2, b_rh = (
            m["B_spectral_qfim"]["strict_loso_R2"],
            m["B_spectral_qfim"]["strict_loso_spearman_rho"],
        )
        c_r2, c_rh = (
            m["C_combined_AB"]["strict_loso_R2"],
            m["C_combined_AB"]["strict_loso_spearman_rho"],
        )
        c_str = f"${c_r2:.3f}$ & ${c_rh:.3f}$" if show_c else "--- & ---"
        rows.append(
            f"{lbl} & ${a_r2:.3f}$ & ${a_rh:.3f}$ & ${b_r2:.3f}$ & ${b_rh:.3f}$ & {c_str} \\\\"
        )

    return r"""\begin{table}[tbp]
\centering
\caption{Leave-one-schedule-out prediction of log test MSE under the common protocol. We use the 65 schedules with complete diagnostics and hold out both tasks together in the pooled analysis. Model A uses stage sizes and count, B uses spectral and geometric measurements, and C combines both. Higher $R^2$ and Spearman $\rho$ indicate better predictions. Appendix~\ref{app:protocol} gives the fitting procedure.}
\label{tab:loso}
\setlength{\tabcolsep}{3pt}
\resizebox{\textwidth}{!}{%
\begin{tabular}{lcccccc}
\toprule
Regression panel (cells) & \multicolumn{2}{c}{A (stage sizes)} & \multicolumn{2}{c}{B (spectrum and QFIM)} & \multicolumn{2}{c}{C (A and B)} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}
 & LOSO $R^2$ & LOSO $\rho$ & LOSO $R^2$ & LOSO $\rho$ & LOSO $R^2$ & LOSO $\rho$ \\
\midrule
""" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}}\n\\end{table}\n"


def build_table5() -> str:
    e3 = D13["e3_tuned_psr"]["by_shots"]
    scheds = [
        ("B1_1x8", "1x8"),
        ("B3_4x2", "4-4"),
        ("R1_4_3_1", "4-3-1"),
        ("R2_5_2_1", "5-2-1"),
        ("P2_1_2_5", "1-2-5"),
    ]
    blocks = []
    for sk, slbl in [("S10", "$S=10$"), ("S25", "$S=25$"), ("S100", "$S=100$")]:
        sd = e3[sk]["schedules"]
        ct = e3[sk]["contrasts_vs_1x8"]
        min_mse = min(sd[k]["test_200ep_10seeds"]["mean"] for k, _ in scheds)
        max_snr = max(sd[k]["snr"]["l2_norm_snr"] for k, _ in scheds)
        min_s2 = min(
            sd[k]["shots_to_target"]["2e-3"]["median_total_shots_if_reached"]
            for k, _ in scheds
        )
        min_s1 = min(
            sd[k]["shots_to_target"]["1e-3"]["median_total_shots_if_reached"]
            for k, _ in scheds
        )
        brows = []
        for idx, (k, lbl) in enumerate(scheds):
            x = sd[k]
            st = x["test_200ep_10seeds"]
            mse_txt = f"{st['mean']*1e3:.3f}\\pm {st['std']*1e3:.3f}"
            mse_cell = (
                f"\\textbf{{${mse_txt}$}}"
                if abs(st["mean"] - min_mse) < 1e-12
                else f"${mse_txt}$"
            )
            snr_v = x["snr"]["l2_norm_snr"]
            snr_cell = (
                f"\\textbf{{{snr_v:.3f}}}"
                if abs(snr_v - max_snr) < 1e-12
                else f"{snr_v:.3f}"
            )
            if k == "B1_1x8":
                ph_cell = "---"
            else:
                ph = ct[k]["p_holm"]
                ph_cell = f"{ph:.4f}$^*$" if ph < 0.05 else f"{ph:.4f}"
            s2 = x["shots_to_target"]["2e-3"]
            s1 = x["shots_to_target"]["1e-3"]
            s2_v = s2["median_total_shots_if_reached"] / 1e8
            s1_v = s1["median_total_shots_if_reached"] / 1e8
            s2_str = (
                f"\\textbf{{{s2_v:.2f}}}"
                if abs(s2["median_total_shots_if_reached"] - min_s2) < 1.0
                else f"{s2_v:.2f}"
            )
            s1_str = (
                f"\\textbf{{{s1_v:.2f}}}"
                if abs(s1["median_total_shots_if_reached"] - min_s1) < 1.0
                else f"{s1_v:.2f}"
            )
            prefix = slbl if idx == 0 else ""
            brows.append(
                f"{prefix} & \\sched{{{lbl}}} & {x['val_selected_lr']:.2f} & {mse_cell} & {snr_cell} & {ph_cell} & "
                f"{s2_str} ({s2['n_reached_of_10']}/10) & {s1_str} ({s1['n_reached_of_10']}/10) \\\\"
            )
        blocks.append("\n".join(brows))

    return r"""\begin{table}[tbp]
\centering
\caption{Mackey--Glass forecasting with limited measurements (six qubits, 200 epochs, ten seeds). We report mean test MSE $\pm$ standard deviation and initial gradient signal-to-noise ratio (SNR). Shot counts are medians in units of $10^8$ among runs reaching each target (successes in parentheses). Counts exclude tuning and stopping costs. Asterisks indicate Holm-adjusted $p<0.05$ against \sched{1x8} at the same budget. Bold marks the best value per budget.}
\label{tab:psr}
\setlength{\tabcolsep}{3pt}
\resizebox{\textwidth}{!}{%
\begin{tabular}{llcccccc}
\toprule
$S$ & Schedule & LR & Test MSE & $\ell_2$-SNR & Holm $p$ & \multicolumn{2}{c}{Shots to target ($\times10^8$)} \\
\cmidrule(lr){7-8}
 & & & ($\times10^{-3}$) & & & $2\times10^{-3}$ & $10^{-3}$ \\
\midrule
""" + "\n\\midrule\n".join(blocks) + "\n\\bottomrule\n\\end{tabular}}\n\\end{table}\n"


def build_matched() -> str:
    panels = json.loads((ROOT / "data/21_formal128/summary.json").read_text())
    rows = []
    for key, label, n in [
        ("paper65", "Original 65", 65),
        ("new65", "Same 65, common protocol", 65),
        ("new128", "All 128, common protocol", 128),
    ]:
        cells = [label]
        for task in ("burgers_pde", "mackey_glass"):
            panel = panels[task][key]
            cells.extend(
                [
                    f"{panel['lower_than_uniform']}/{n-1}",
                    f"{panel['larger_first_wins']}/{panel['pairs']}",
                ]
            )
        rows.append(" & ".join(cells) + r" \\")
    return (
        r"""\begin{table}[tbp]
\centering
\caption{Grouping and order at fixed gate count. Each task shows the number of grouped schedules with lower mean MSE than \sched{1x8} and the number of reversed pairs favouring the larger opening stage. Counts describe the schedules tested. The middle row is a subset of the last row.}
\label{tab:matched}
\small
\begin{tabular}{lcccc}
\toprule
& \multicolumn{2}{c}{Burgers} & \multicolumn{2}{c}{Mackey--Glass}\\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}
Schedule panel & Grouped & Larger first & Grouped & Larger first\\
\midrule
"""
        + "\n".join(rows)
        + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    )


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    tables = [
        build_table1(),
        build_matched(),
        build_table3(),
        build_table4(),
        build_table5(),
    ]
    OUT.write_text("\n\n".join(tables) + "\n")
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
