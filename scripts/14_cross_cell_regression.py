#!/usr/bin/env python3
"""E5 (Strict Revision): Leak-Free Inside-Fold LOSO Cross-Cell Regression & Incremental Comparison.

Fixes both statistical issues caught in review:
  1. Strict inside-fold Leave-One-Schedule-Out (LOSO) CV: task intercepts and feature
     standardization (mean/std) are estimated ONLY on the training fold (N-1 schedules),
     then applied to the held-out schedule.
  2. Exact average-rank tie handling in Spearman rho (identical to scipy.stats.spearmanr).

Compares three feature sets across the matched and historical panels:
  - Model A (Combinatorial): [M, u_1, u_M, max(u_m)]
  - Model B (Spectral+QFIM): [log10(E_hi_n6), log10(lambda_min+_eps1), log10(ENC_k90_eps1), log10(Thm1_rank)]
  - Model C (Combined A+B):  all 8 features (tests incremental explanatory power of QFIM/spectral over combinatorics)
"""
from __future__ import annotations

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
D12 = json.loads((ROOT / "data" / "12_structural_revision_experiments.json").read_text())
D13 = json.loads((ROOT / "data" / "13_predictive_mechanism_tests.json").read_text())
OUT = ROOT / "data" / "14_cross_cell_regression.json"

ORIG9 = [
    "B0_8_8", "B3_4x2", "B2_2x4", "B1_1x8",
    "P1_1_3_4", "P2_1_2_5", "M1_2_5_1", "R1_4_3_1", "R2_5_2_1",
]

TABLE2_FIXED = {
    "fourier_a0": {
        "B0_8_8": 1.50e-5, "B3_4x2": 7.00e-6, "B2_2x4": 6.94e-4, "B1_1x8": 3.63e-3,
        "P1_1_3_4": 2.70e-5, "P2_1_2_5": 9.20e-5, "M1_2_5_1": 3.10e-5, "R1_4_3_1": 1.00e-5, "R2_5_2_1": 1.50e-5,
    },
    "fourier_a1": {
        "B0_8_8": 4.00e-6, "B3_4x2": 2.00e-6, "B2_2x4": 2.10e-5, "B1_1x8": 3.26e-4,
        "P1_1_3_4": 2.00e-6, "P2_1_2_5": 6.00e-6, "M1_2_5_1": 4.00e-6, "R1_4_3_1": 1.00e-6, "R2_5_2_1": 1.00e-6,
    },
    "mackey_glass": {
        "B0_8_8": 0.00086, "B3_4x2": 0.00023, "B2_2x4": 0.00054, "B1_1x8": 0.00071,
        "P1_1_3_4": 0.00020, "P2_1_2_5": 0.00046, "M1_2_5_1": 0.00073, "R1_4_3_1": 0.00027, "R2_5_2_1": 0.00023,
    },
    "burgers_pde": {
        "B0_8_8": 0.00090, "B3_4x2": 0.00118, "B2_2x4": 0.00253, "B1_1x8": 0.00419,
        "P1_1_3_4": 0.00169, "P2_1_2_5": 0.00302, "M1_2_5_1": 0.00320, "R1_4_3_1": 0.00118, "R2_5_2_1": 0.00113,
    },
    "cluster_ising": {
        "B0_8_8": 0.00034, "B3_4x2": 0.00030, "B2_2x4": 0.00042, "B1_1x8": 0.00075,
        "P1_1_3_4": 0.00049, "P2_1_2_5": 0.00046, "M1_2_5_1": 0.00045, "R1_4_3_1": 0.00034, "R2_5_2_1": 0.00041,
    },
}


def solve_linear(A: list[list[float]], b: list[float]) -> list[float]:
    n = len(b)
    M = [row[:] + [b[i]] for i, row in enumerate(A)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(M[r][col]))
        M[col], M[piv] = M[piv], M[col]
        diag = M[col][col]
        if abs(diag) < 1e-14:
            diag = 1e-14
        for j in range(col, n + 1):
            M[col][j] /= diag
        for r in range(n):
            if r != col:
                f = M[r][col]
                for j in range(col, n + 1):
                    M[r][j] -= f * M[col][j]
    return [M[i][n] for i in range(n)]


def ols_fit(X: list[list[float]], y: list[float], ridge: float = 1e-10) -> list[float]:
    p = len(X[0])
    XtX = [[0.0] * p for _ in range(p)]
    Xty = [0.0] * p
    for row, yi in zip(X, y):
        for j in range(p):
            Xty[j] += row[j] * yi
            for k in range(p):
                XtX[j][k] += row[j] * row[k]
    for j in range(p):
        XtX[j][j] += ridge
    return solve_linear(XtX, Xty)


def ordered_sum(values):
    """Preserve the archive's left-to-right float addition across Python versions."""
    total = 0.0
    for value in values:
        total += value
    return total


def average_ranks(vals: list[float]) -> list[float]:
    """Exact average ranks for ties (matches scipy.stats.rankdata(method='average'))."""
    n = len(vals)
    order = sorted(range(n), key=lambda i: vals[i])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and vals[order[j + 1]] == vals[order[i]]:
            j += 1
        avg_r = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg_r
        i = j + 1
    return ranks


def spearman(xs: list[float], ys: list[float]) -> float:
    rx = average_ranks(xs)
    ry = average_ranks(ys)
    n = len(xs)
    mx = ordered_sum(rx) / n
    my = ordered_sum(ry) / n
    num = ordered_sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = math.sqrt(ordered_sum((a - mx) ** 2 for a in rx) * ordered_sum((b - my) ** 2 for b in ry))
    return num / den if den > 0 else 0.0


def get_comb_features(sname: str) -> list[float]:
    info = D13["e1_diag"]["schedules"][sname]
    parts = info["parts"]
    return [float(info["M"]), float(parts[0]), float(parts[-1]), float(max(parts))]


def get_qfim_features(sname: str) -> list[float]:
    info = D13["e1_diag"]["schedules"][sname]
    return [
        math.log10(max(info["e_hi"]["mean"], 1e-12)),
        math.log10(max(info["single_eps1.0"]["min_nz_median"], 1e-15)),
        math.log10(max(info["multi_enc"]["eps_1.00"]["k90_mean"], 1e-12)),
        math.log10(float(info["thm1_cap"])),
    ]


FEATURE_SETS = {
    "A_combinatorial": (["M", "u1", "uM", "max_u"], get_comb_features),
    "B_spectral_qfim": (["log10_Ehi_n6", "log10_lmin_eps1", "log10_k90_eps1", "log10_thm1_rank"], get_qfim_features),
    "C_combined_AB": (
        ["M", "u1", "uM", "max_u", "log10_Ehi_n6", "log10_lmin_eps1", "log10_k90_eps1", "log10_thm1_rank"],
        lambda s: get_comb_features(s) + get_qfim_features(s),
    ),
}


def fit_and_eval_feature_set(
    tasks_dict: dict[str, dict[str, float]], schedules: list[str], feat_names: list[str], feat_fn
) -> dict:
    tkeys = list(tasks_dict.keys())
    T = len(tkeys)
    p = len(feat_names)
    raw_F = {s: feat_fn(s) for s in schedules}
    raw_Y = {tk: {s: math.log10(tasks_dict[tk][s]) for s in schedules} for tk in tkeys}

    # --- In-sample within-task OLS (exact task fixed effects) ---
    mu_all = [ordered_sum(raw_F[s][j] for s in schedules) / len(schedules) for j in range(p)]
    sd_all = [max(math.sqrt(ordered_sum((raw_F[s][j] - mu_all[j]) ** 2 for s in schedules) / len(schedules)), 1e-12) for j in range(p)]
    X_in, y_in = [], []
    for tk in tkeys:
        ym = ordered_sum(raw_Y[tk][s] for s in schedules) / len(schedules)
        for s in schedules:
            X_in.append([(raw_F[s][j] - mu_all[j]) / sd_all[j] for j in range(p)])
            y_in.append(raw_Y[tk][s] - ym)
    beta_in = ols_fit(X_in, y_in)
    yhat_in = [ordered_sum(b * x for b, x in zip(beta_in, row)) for row in X_in]
    ss_tot_in = ordered_sum(yi ** 2 for yi in y_in)  # y_in has mean 0 within each task
    r2_in = 1.0 - ordered_sum((yi - yhi) ** 2 for yi, yhi in zip(y_in, yhat_in)) / ss_tot_in
    rho_in = spearman(yhat_in, y_in)

    # --- STRICT inside-fold Leave-One-Schedule-Out (LOSO) CV ---
    # Baseline null predictor: training-fold task mean only (no features)
    # Full model: training-fold task mean + training-fold OLS on training-fold standardized features
    ss_res_model = 0.0
    ss_res_null = 0.0
    loso_pred_resid = []
    loso_true_resid = []
    for s_hold in schedules:
        tr_scheds = [s for s in schedules if s != s_hold]
        n_tr = len(tr_scheds)
        mu_f = [ordered_sum(raw_F[s][j] for s in tr_scheds) / n_tr for j in range(p)]
        sd_f = [max(math.sqrt(ordered_sum((raw_F[s][j] - mu_f[j]) ** 2 for s in tr_scheds) / n_tr), 1e-12) for j in range(p)]
        # Training design: explicit task intercepts + standardized features
        X_tr, y_tr = [], []
        task_mu_tr = {}
        for ti, tk in enumerate(tkeys):
            tm = ordered_sum(raw_Y[tk][s] for s in tr_scheds) / n_tr
            task_mu_tr[tk] = tm
            for s in tr_scheds:
                row = [1.0 if k == ti else 0.0 for k in range(T)] + [
                    (raw_F[s][j] - mu_f[j]) / sd_f[j] for j in range(p)
                ]
                X_tr.append(row)
                y_tr.append(raw_Y[tk][s])
        theta = ols_fit(X_tr, y_tr)
        z_hold = [(raw_F[s_hold][j] - mu_f[j]) / sd_f[j] for j in range(p)]
        for ti, tk in enumerate(tkeys):
            y_true = raw_Y[tk][s_hold]
            y_null = task_mu_tr[tk]
            y_pred = theta[ti] + ordered_sum(theta[T + j] * z_hold[j] for j in range(p))
            ss_res_model += (y_true - y_pred) ** 2
            ss_res_null += (y_true - y_null) ** 2
            loso_pred_resid.append(y_pred - y_null)
            loso_true_resid.append(y_true - y_null)

    # Strict out-of-sample within-task R^2 relative to training-fold task-mean null
    loso_r2_strict = 1.0 - ss_res_model / ss_res_null
    loso_rho_strict = spearman(loso_pred_resid, loso_true_resid)

    return {
        "within_task_R2_in_sample": round(r2_in, 4),
        "in_sample_spearman_rho": round(rho_in, 4),
        "strict_loso_R2": round(loso_r2_strict, 4),
        "strict_loso_spearman_rho": round(loso_rho_strict, 4),
        "std_coefficients": {feat_names[j]: round(beta_in[j], 4) for j in range(p)},
    }


def main():
    all65 = list(D13["e1_diag"]["schedules"].keys())
    s12_tasks = D12["part1_interior_lr_sweep"]["tasks"]
    e1_tasks = D13["e1_train"]["tasks"]

    p1_tasks = {}
    for tk in ["mackey_glass", "burgers_pde"]:
        p1_tasks[tk] = {}
        for s in all65:
            if s in e1_tasks[tk]["schedules"]:
                p1_tasks[tk][s] = e1_tasks[tk]["schedules"][s]["test_500ep_10seeds"]["mean"]
            else:
                p1_tasks[tk][s] = s12_tasks[tk]["schedules"][s]["test_500ep_10seeds"]["mean"]

    p2_tasks = {
        tk: {s: s12_tasks[tk]["schedules"][s]["test_500ep_10seeds"]["mean"] for s in ORIG9}
        for tk in ["fourier_1d_a0.0", "fourier_1d_a1.0", "mackey_glass", "burgers_pde"]
    }

    additional = [k for k in all65 if k not in ORIG9]
    without_uniform = [k for k in ORIG9 if k != "B1_1x8"]
    # Only the original 65 schedules have all four diagnostic features.
    rows = json.loads((ROOT / 'data/21_formal128/results.json').read_text())
    ids = {'-'.join(map(str, v['parts'])): k for k,v in D13['e1_diag']['schedules'].items()}
    matched = {task: {ids[r['schedule']]: r['mean'] for r in rows
                      if r['task'] == task and r['schedule'] in ids}
               for task in p1_tasks}
    assert all(set(t) == set(all65) for t in matched.values())
    panels = {
        "matched_bg": ({"burgers_pde": matched["burgers_pde"]}, all65),
        "matched_mg": ({"mackey_glass": matched["mackey_glass"]}, all65),
        "matched_pooled": (matched, all65),
        "panel_65x2_lr_tuned_130cells": (p1_tasks, all65),
        "panel_65x1_mg_only": ({"mackey_glass": p1_tasks["mackey_glass"]}, all65),
        "panel_65x1_bg_only": ({"burgers_pde": p1_tasks["burgers_pde"]}, all65),
        "panel_9x4_lr_tuned_36cells": (p2_tasks, ORIG9),
        "panel_9x5_fixed_lr_45cells": (TABLE2_FIXED, ORIG9),
        "panel_56x1_bg_only": ({"burgers_pde": p1_tasks["burgers_pde"]}, additional),
        "panel_56x1_mg_only": ({"mackey_glass": p1_tasks["mackey_glass"]}, additional),
        "without_uniform_8x4_tuned": (p2_tasks, without_uniform),
        "without_uniform_8x5_fixed": (TABLE2_FIXED, without_uniform),
    }

    out = {}
    for pname, (tdict, scheds) in panels.items():
        out[pname] = {
            "n_schedules": len(scheds),
            "n_tasks": len(tdict),
            "n_cells": len(scheds) * len(tdict),
            "models": {},
        }
        for mname, (fnames, ffn) in FEATURE_SETS.items():
            out[pname]["models"][mname] = fit_and_eval_feature_set(tdict, scheds, fnames, ffn)

    OUT.write_text(json.dumps(out, indent=2) + "\n")
    print(f"{'Panel':30s} | {'Model':16s} | {'In R2':>7s} | {'LOSO R2':>8s} | {'LOSO rho':>8s}")
    print("-" * 82)
    for pname, pdata in out.items():
        for mname, mdata in pdata["models"].items():
            print(
                f"{pname:30s} | {mname:16s} | {mdata['within_task_R2_in_sample']:7.4f} | "
                f"{mdata['strict_loso_R2']:8.4f} | {mdata['strict_loso_spearman_rho']:8.4f}"
            )
        print("-" * 82)


if __name__ == "__main__":
    main()
