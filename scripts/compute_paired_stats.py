#!/usr/bin/env python3
"""Compute exact paired statistical tests (Wilcoxon + Holm-Bonferroni + paired bootstrap 95% CI),
medians/IQRs, train-vs-test gaps, and OLS slope uncertainties on archived local benchmark & scaling JSONs."""
import json
import pathlib
import numpy as np
from scipy.stats import wilcoxon

ROOT = pathlib.Path("/Users/ccc/.gemini/antigravity/scratch/nonuniform-dru-pqc")
DATA = ROOT / "data"

ALL9 = ["B0_8_8", "B3_4x2", "B2_2x4", "B1_1x8", "P1_1_3_4", "P2_1_2_5", "M1_2_5_1", "R1_4_3_1", "R2_5_2_1"]
TASKS = [
    ("fourier_1d_a0", "loss", False),
    ("fourier_1d_a1", "loss", False),
    ("mackey_glass", "loss", False),
    ("burgers_pde", "loss", False),
    ("cluster_ising_svn", "loss", False),
    ("breast_cancer_8d", "metric", True),
    ("hypersphere_8d", "metric", True),
]

PAIRS = [
    ("R2_5_2_1", "B1_1x8"),
    ("R1_4_3_1", "B1_1x8"),
    ("B3_4x2",   "B1_1x8"),
    ("R2_5_2_1", "P2_1_2_5"),
    ("R2_5_2_1", "M1_2_5_1"),
    ("R1_4_3_1", "P1_1_3_4"),
    ("R2_5_2_1", "B3_4x2"),
]

def holm_bonferroni(pvals):
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.zeros(m)
    prev = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * pvals[idx])
        val = max(val, prev)
        adj[idx] = val
        prev = val
    return adj

def paired_bootstrap_ci(a, b, n_boot=5000, seed=42):
    rng = np.random.default_rng(seed)
    diff = a - b
    n = len(diff)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = diff[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(np.mean(diff)), float(lo), float(hi)

def main():
    bdir = DATA / "benchmarks_v2_brickwall_cz_z_mean_is0.25"
    b251 = DATA / "benchmarks_v2_251_brickwall_cz_z_mean_is0.25"

    out = {"benchmarks_all9": {}, "paired_tests": {}, "scaling_ols": {}}

    for tname, field, higher_better in TASKS:
        d = json.loads((bdir / f"{tname}.json").read_text())
        d2 = json.loads((b251 / f"{tname}.json").read_text())
        d.update(d2)

        out["benchmarks_all9"][tname] = {}
        key_arr = "per_seed_final_test_loss" if field == "loss" else "per_seed_final_test_metric"
        for s in ALL9:
            arr = np.asarray(d[s][key_arr], dtype=np.float64)
            q25, med, q75 = np.percentile(arr, [25, 50, 75])
            out["benchmarks_all9"][tname][s] = {
                "mean": float(np.mean(arr)),
                "std": float(np.std(arr)),
                "median": float(med),
                "iqr": float(q75 - q25),
                "train_loss_mean": float(d[s]["final_train_loss_mean"]),
                "ep20_loss_mean": float(d[s]["ep20_test_loss_mean"]),
            }

        # Paired tests across 7 tasks
        out["paired_tests"][tname] = {}
        raw_p = []
        pair_keys = []
        for sA, sB in PAIRS:
            a = np.asarray(d[sA][key_arr], dtype=np.float64)
            b = np.asarray(d[sB][key_arr], dtype=np.float64)
            diff = a - b
            if np.allclose(diff, 0.0):
                p_val = 1.0
            else:
                _, p_val = wilcoxon(a, b, alternative="two-sided", zero_method="wilcox")
            md, ci_lo, ci_hi = paired_bootstrap_ci(a, b)
            wins = int(np.sum(a > b) if higher_better else np.sum(a < b))
            ties = int(np.sum(np.isclose(a, b, atol=1e-12)))
            pk = f"{sA}_vs_{sB}"
            out["paired_tests"][tname][pk] = {
                "mean_diff": md, "ci95": [ci_lo, ci_hi],
                "wilcoxon_p": float(p_val), "wins_of_10": wins, "ties": ties,
            }
            raw_p.append(float(p_val))
            pair_keys.append(pk)

        adj_p = holm_bonferroni(raw_p)
        for pk, ap in zip(pair_keys, adj_p):
            out["paired_tests"][tname][pk]["holm_p"] = float(ap)

    # Also global Holm-Bonferroni across the 7 tasks per pair!
    out["paired_tests_by_contrast_holm7"] = {}
    for sA, sB in PAIRS:
        pk = f"{sA}_vs_{sB}"
        p7 = [out["paired_tests"][t][pk]["wilcoxon_p"] for t, _, _ in TASKS]
        adj7 = holm_bonferroni(p7)
        out["paired_tests_by_contrast_holm7"][pk] = {
            t: {
                "p_raw": round(p7[i], 5),
                "p_holm7": round(float(adj7[i]), 5),
                "wins": out["paired_tests"][t][pk]["wins_of_10"],
            }
            for i, (t, _, _) in enumerate(TASKS)
        }

    # Scaling OLS fit uncertainties from 05_joint_depth_width_scaling.json
    sc = json.loads((DATA / "05_joint_depth_width_scaling.json").read_text())
    ns = np.array([4, 6, 8, 10, 12], dtype=np.float64)
    for part in ["part_a_zmean_is025", "part_a_z0_is025", "part_a_z0_is100"]:
        out["scaling_ols"][part] = {}
        per_n = sc[part]["per_n"]
        for fam, ndict in per_n.items():
            # enc_rms -> var = rms^2
            y = np.array([np.log2(float(ndict[str(int(nn))]["enc_rms"]) ** 2 + 1e-30) for nn in ns])
            slope, intercept = np.polyfit(ns, y, 1)
            yhat = slope * ns + intercept
            ss_res = np.sum((y - yhat) ** 2)
            ss_tot = np.sum((y - np.mean(y)) ** 2) + 1e-30
            r2 = 1.0 - ss_res / ss_tot
            se = np.sqrt(ss_res / max(len(ns) - 2, 1) / np.sum((ns - np.mean(ns)) ** 2))
            out["scaling_ols"][part][fam] = {
                "beta_enc": round(float(-slope), 4),
                "se": round(float(se), 4),
                "r2": round(float(r2), 4),
            }
    out["n10_L10_training"] = sc.get("part_c_n10_L10_training", {})

    (DATA / "paired_stats_summary.json").write_text(json.dumps(out, indent=2) + "\n")

    print("=== PAIRED WILCOXON (Holm-Bonferroni across 7 tasks) ===")
    for pk, d in out["paired_tests_by_contrast_holm7"].items():
        s = " | ".join(f"{t[:6]}:w={v['wins']}/10,p={v['p_holm7']:.3f}" for t, v in d.items())
        print(f"  {pk:22s}: {s}")

    print("\n=== JOINT SCALING OLS (z_mean, eps=0.25) ===")
    for fam, v in out["scaling_ols"]["part_a_zmean_is025"].items():
        print(f"  {fam:10s}: beta_enc = {v['beta_enc']:.3f} +/- {v['se']:.3f} (R^2 = {v['r2']:.4f})")

    print("\n=== n=L=10 TRAINING FULL MEAN +/- STD ===")
    for task, td in out["n10_L10_training"].items():
        print(f"  {task}:")
        for fam, fd in td.items():
            print(f"    {fam:10s}: {fd}")

if __name__ == "__main__":
    main()
