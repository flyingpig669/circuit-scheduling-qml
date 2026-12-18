#!/usr/bin/env python3
"""Targeted reviewer controls on cuda-dev (~2-3 min total):
  1. Cohort-matched (seed_base=8100, 11-pt LR grid) 1x8 + representative M=5,6,7 ladder
     on Mackey-Glass and Burgers PDE, directly addressing cohort alignment and M=5..7 coverage.
  2. 500-epoch cosine LR-selection sensitivity on {1x8, 4-4, 4-3-1, 5-2-1} (MG & BG).
  3. Purged Mackey-Glass split (removing horizon=10 overlapping boundary points at both
     train/val and train/test boundaries) on {1x8, 4-4, 4-3-1, 5-2-1}.
"""
from __future__ import annotations

import json
import runpy
import time
from pathlib import Path

import jax
import numpy as np
from scipy.stats import wilcoxon

jax.config.update("jax_enable_x64", False)

ROOT = Path(__file__).resolve().parents[1]
LRS_11 = [0.008, 0.015, 0.03, 0.06, 0.15, 0.25, 0.40, 0.60, 0.90, 1.30, 1.80]


def main():
    t0 = time.time()
    mod = runpy.run_path(str(ROOT / "scripts" / "13_predictive_mechanism_tests.py"))
    StandardDRUPQC = mod["StandardDRUPQC"]
    make_mackey_glass = mod["make_mackey_glass"]
    make_burgers_pde = mod["make_burgers_pde"]
    make_val_split = mod["make_val_split"]
    train_vmap = mod["train_reg_lrs_vmap_f32"]
    summarize = mod["summarize"]

    d13 = json.loads((ROOT / "data" / "13_predictive_mechanism_tests.json").read_text())
    e1_tasks = d13["e1_train"]["tasks"]

    mg = make_mackey_glass()
    bg = make_burgers_pde()

    out = {"lrs_11": LRS_11}

    # ------------------------------------------------------------------
    # Control 1: Cohort-matched 1x8 + M=5,6,7 ladder in seed_base=8100
    # ------------------------------------------------------------------
    print("\n=== Control 1: Cohort-matched 1x8 & M=5,6,7 ladder (seed_base=8100) ===", flush=True)
    ladder = {
        "B1_1x8_8100": [(1, 1)] * 8,
        "M5_2_1_2_1_2": [(2, 2), (1, 1), (2, 2), (1, 1), (2, 2)],
        "M5_4_1_1_1_1": [(4, 4), (1, 1), (1, 1), (1, 1), (1, 1)],
        "M6_2_2_1_1_1_1": [(2, 2), (2, 2), (1, 1), (1, 1), (1, 1), (1, 1)],
        "M7_2_1_1_1_1_1_1": [(2, 2), (1, 1), (1, 1), (1, 1), (1, 1), (1, 1), (1, 1)],
    }
    c1 = {}
    for task in [mg, bg]:
        tk = task["name"]
        x_tr, y_tr = task["x_train"], task["y_train"]
        x_te, y_te = task["x_test"], task["y_test"]
        x_sub, y_sub, x_val, y_val = make_val_split(task)
        c1[tk] = {"schedules": {}}
        for sname, sched in ladder.items():
            ts = time.time()
            model = StandardDRUPQC(n_qubits=6, schedule=sched, entangler="brickwall_cz")
            vms = train_vmap(model, x_sub, y_sub, x_val, y_val, LRS_11, epochs=250, n_seeds=5, seed_base=7100)
            best_i = int(np.argmin([float(np.mean(vms[i])) for i in range(len(LRS_11))]))
            best_lr = LRS_11[best_i]
            tms = train_vmap(model, x_tr, y_tr, x_te, y_te, [best_lr], epochs=500, n_seeds=10, seed_base=8100)[0]
            c1[tk]["schedules"][sname] = {
                "M": len(sched),
                "val_selected_lr": best_lr,
                "at_boundary": best_i in (0, len(LRS_11) - 1),
                "test_500ep_10seeds": summarize(tms),
            }
            print(f"  [C1 {tk:12s}] {sname:18s} M={len(sched)} lr={best_lr:4.2f} MSE={np.mean(tms):.6f} ({time.time()-ts:.1f}s)", flush=True)

        # Within-cohort (8100) rank of 1x8 vs the 56 unseen schedules
        m_1x8 = c1[tk]["schedules"]["B1_1x8_8100"]["test_500ep_10seeds"]["mean"]
        unseen_means = [v["test_500ep_10seeds"]["mean"] for v in e1_tasks[tk]["schedules"].values()]
        n_better = sum(1 for m in unseen_means if m < m_1x8)
        c1[tk]["within_cohort_8100_vs_56"] = {
            "1x8_mean": m_1x8,
            "n_of_56_beating_1x8": n_better,
            "1x8_rank_of_57": n_better + 1,
        }
        print(f"  [C1 {tk:12s}] Within-cohort 8100: {n_better}/56 unseen schedules beat 1x8 (rank {n_better+1}/57)", flush=True)
    out["control1_cohort8100_and_M567"] = c1

    # ------------------------------------------------------------------
    # Control 2: 500-epoch LR selection sensitivity
    # ------------------------------------------------------------------
    print("\n=== Control 2: 500-epoch LR selection sensitivity ===", flush=True)
    rep4 = {
        "B1_1x8": [(1, 1)] * 8,
        "B3_4x2": [(4, 4), (4, 4)],
        "R1_4_3_1": [(4, 4), (3, 3), (1, 1)],
        "R2_5_2_1": [(5, 5), (2, 2), (1, 1)],
    }
    c2 = {}
    for task in [mg, bg]:
        tk = task["name"]
        x_tr, y_tr = task["x_train"], task["y_train"]
        x_te, y_te = task["x_test"], task["y_test"]
        x_sub, y_sub, x_val, y_val = make_val_split(task)
        c2[tk] = {}
        for sname, sched in rep4.items():
            ts = time.time()
            model = StandardDRUPQC(n_qubits=6, schedule=sched, entangler="brickwall_cz")
            vms = train_vmap(model, x_sub, y_sub, x_val, y_val, LRS_11, epochs=500, n_seeds=5, seed_base=7100)
            best_i = int(np.argmin([float(np.mean(vms[i])) for i in range(len(LRS_11))]))
            best_lr = LRS_11[best_i]
            tms = train_vmap(model, x_tr, y_tr, x_te, y_te, [best_lr], epochs=500, n_seeds=10, seed_base=8100)[0]
            c2[tk][sname] = {
                "val500_selected_lr": best_lr,
                "at_boundary": best_i in (0, len(LRS_11) - 1),
                "test_500ep_10seeds": summarize(tms),
            }
            print(f"  [C2 {tk:12s}] {sname:10s} lr500={best_lr:4.2f} MSE={np.mean(tms):.6f} ({time.time()-ts:.1f}s)", flush=True)
    out["control2_lr_select_500ep"] = c2

    # ------------------------------------------------------------------
    # Control 3: Purged Mackey-Glass boundary sensitivity (purge=10)
    # ------------------------------------------------------------------
    print("\n=== Control 3: Purged Mackey-Glass split (horizon=10 purged at both boundaries) ===", flush=True)
    purge = 10
    x_tr_p = mg["x_train"][:-purge]
    y_tr_p = mg["y_train"][:-purge]
    x_te_p = mg["x_test"]
    y_te_p = mg["y_test"]
    n_sub = int(0.8 * len(x_tr_p))
    x_sub_p, y_sub_p = x_tr_p[: n_sub - purge], y_tr_p[: n_sub - purge]
    x_val_p, y_val_p = x_tr_p[n_sub:], y_tr_p[n_sub:]

    c3 = {"purge_horizon": purge, "n_train_purged": int(len(x_tr_p)), "n_sub_purged": int(len(x_sub_p)), "n_val": int(len(x_val_p)), "schedules": {}, "contrasts_vs_1x8": {}}
    per_seed = {}
    for sname, sched in rep4.items():
        ts = time.time()
        model = StandardDRUPQC(n_qubits=6, schedule=sched, entangler="brickwall_cz")
        vms = train_vmap(model, x_sub_p, y_sub_p, x_val_p, y_val_p, LRS_11, epochs=250, n_seeds=5, seed_base=7100)
        best_i = int(np.argmin([float(np.mean(vms[i])) for i in range(len(LRS_11))]))
        best_lr = LRS_11[best_i]
        tms = train_vmap(model, x_tr_p, y_tr_p, x_te_p, y_te_p, [best_lr], epochs=500, n_seeds=10, seed_base=8100)[0]
        per_seed[sname] = np.asarray(tms, dtype=np.float64)
        c3["schedules"][sname] = {
            "val_selected_lr": best_lr,
            "test_500ep_10seeds": summarize(tms),
        }
        print(f"  [C3 MG-purged] {sname:10s} lr={best_lr:4.2f} MSE={np.mean(tms):.6f} ({time.time()-ts:.1f}s)", flush=True)

    for sname in ["B3_4x2", "R1_4_3_1", "R2_5_2_1"]:
        p = float(wilcoxon(per_seed[sname], per_seed["B1_1x8"]).pvalue)
        geo = float(np.exp(np.mean(np.log(per_seed["B1_1x8"] / per_seed[sname]))))
        c3["contrasts_vs_1x8"][sname] = {"wilcoxon_p": p, "geo_ratio_1x8_over_s": geo}
        print(f"  [C3 contrast] {sname} vs 1x8: geo={geo:.2f}x, p={p:.5f}", flush=True)
    out["control3_purged_mackey_glass"] = c3
    out["elapsed_sec"] = round(time.time() - t0, 2)

    out_path = ROOT / "data" / "16_reviewer_controls.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nALL CONTROLS DONE in {out['elapsed_sec']}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
