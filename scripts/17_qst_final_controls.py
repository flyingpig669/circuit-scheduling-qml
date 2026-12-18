#!/usr/bin/env python3
"""Final QST targeted controls (~4-5 min on cuda-dev):
  Part A: n=8, eps=0.25 float64 single-input encoding-parameter QFIM lambda_min+
          across the 6 n=8 schedules (matching training initialization scale).
  Part B: LR-tuned (seed_base=8100, 11-pt LR grid, 500 ep, 10 seeds) decoupled
          reversal pairs on Burgers PDE and Mackey-Glass:
            (u=5-2-1, b=1-2-5) vs (u=1-2-5, b=5-2-1)
            (u=4-3-1, b=1-3-4) vs (u=1-3-4, b=4-3-1)
          to separate opening encoding thickness u_1 from b_1=1 / trailing light-cone b_M.
"""
from __future__ import annotations

import json
import runpy
import time
from pathlib import Path

import jax
import numpy as np
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
LRS_11 = [0.008, 0.015, 0.03, 0.06, 0.15, 0.25, 0.40, 0.60, 0.90, 1.30, 1.80]


def main():
    t0 = time.time()
    mod = runpy.run_path(str(ROOT / "scripts" / "13_predictive_mechanism_tests.py"))
    StandardDRUPQC = mod["StandardDRUPQC"]
    compute_diag = mod["compute_diagnostics_for_schedule"]
    make_mackey_glass = mod["make_mackey_glass"]
    make_burgers_pde = mod["make_burgers_pde"]
    make_val_split = mod["make_val_split"]
    train_vmap = mod["train_reg_lrs_vmap_f32"]
    summarize = mod["summarize"]

    out = {"lrs_11": LRS_11}

    # ------------------------------------------------------------------
    # Part A: n=8, eps=0.25 float64 single-input QFIM lambda_min+
    # ------------------------------------------------------------------
    print("\n=== Part A: n=8, eps=0.25 float64 single-input QFIM ===", flush=True)
    jax.config.update("jax_enable_x64", True)
    n8_scheds = {
        "B1_1x8": [(1, 1)] * 8,
        "B2_2x4": [(2, 2)] * 4,
        "P2_1_2_5": [(1, 1), (2, 2), (5, 5)],
        "R2_5_2_1": [(5, 5), (2, 2), (1, 1)],
        "R1_4_3_1": [(4, 4), (3, 3), (1, 1)],
        "B3_4x2": [(4, 4), (4, 4)],
    }
    part_a = {}
    for sname, sched in n8_scheds.items():
        ts = time.time()
        res = compute_diag(
            sched, n=8, hi_max=52, n_spec_seeds=1,
            n_single_seeds=2, n_single_inputs=2,
            do_multi=False, do_eps025_single=True,
        )
        part_a[sname] = {
            "thm1_cap": int(res["thm1_cap"]),
            "single_eps0.25": res["single_eps0.25"],
            "single_eps1.0": res["single_eps1.0"],
        }
        r025 = res["single_eps0.25"]
        print(f"  [n=8 eps=0.25] {sname:10s} cap={res['thm1_cap']:3d} ranks={r025['unique_ranks']} lmin_med={r025['min_nz_median']:.4e} ({time.time()-ts:.1f}s)", flush=True)

    ratio_025 = part_a["B3_4x2"]["single_eps0.25"]["min_nz_median"] / part_a["B1_1x8"]["single_eps0.25"]["min_nz_median"]
    print(f"  [n=8 eps=0.25] 4-4 / 1x8 lambda_min+ ratio = {ratio_025:.1f}x", flush=True)
    out["part_a_n8_eps025"] = {"schedules": part_a, "ratio_44_over_1x8_eps025": float(ratio_025)}

    # ------------------------------------------------------------------
    # Part B: LR-tuned decoupled reversal controls (MG & BG, seed_base=8100)
    # ------------------------------------------------------------------
    print("\n=== Part B: LR-tuned decoupled reversal controls ===", flush=True)
    jax.config.update("jax_enable_x64", False)
    decoupled = {
        "u521_b125": [(5, 1), (2, 2), (1, 5)],
        "u125_b521": [(1, 5), (2, 2), (5, 1)],
        "u431_b134": [(4, 1), (3, 3), (1, 4)],
        "u134_b431": [(1, 4), (3, 3), (4, 1)],
    }
    mg = make_mackey_glass()
    bg = make_burgers_pde()
    part_b = {}
    for task in [bg, mg]:
        tk = task["name"]
        x_tr, y_tr = task["x_train"], task["y_train"]
        x_te, y_te = task["x_test"], task["y_test"]
        x_sub, y_sub, x_val, y_val = make_val_split(task)
        part_b[tk] = {"schedules": {}, "pair_contrasts": {}}
        per_seed = {}
        for sname, sched in decoupled.items():
            ts = time.time()
            model = StandardDRUPQC(n_qubits=6, schedule=sched, entangler="brickwall_cz")
            vms = train_vmap(model, x_sub, y_sub, x_val, y_val, LRS_11, epochs=250, n_seeds=5, seed_base=7100)
            best_i = int(np.argmin([float(np.mean(vms[i])) for i in range(len(LRS_11))]))
            best_lr = LRS_11[best_i]
            tms = train_vmap(model, x_tr, y_tr, x_te, y_te, [best_lr], epochs=500, n_seeds=10, seed_base=8100)[0]
            per_seed[sname] = np.asarray(tms, dtype=np.float64)
            part_b[tk]["schedules"][sname] = {
                "schedule": sched,
                "val_selected_lr": best_lr,
                "at_boundary": best_i in (0, len(LRS_11) - 1),
                "test_500ep_10seeds": summarize(tms),
            }
            print(f"  [Dec {tk:12s}] {sname:10s} lr={best_lr:4.2f} MSE={np.mean(tms):.6f} ({time.time()-ts:.1f}s)", flush=True)

        for fa, fb in [("u521_b125", "u125_b521"), ("u431_b134", "u134_b431")]:
            p = float(wilcoxon(per_seed[fa], per_seed[fb]).pvalue)
            geo = float(np.exp(np.mean(np.log(per_seed[fb] / per_seed[fa]))))
            part_b[tk]["pair_contrasts"][f"{fa}_vs_{fb}"] = {"wilcoxon_p": p, "geo_ratio_fb_over_fa": geo}
            print(f"  [Pair {tk:12s}] {fa} vs {fb}: geo({fb}/{fa})={geo:.2f}x, p={p:.5f}", flush=True)

    out["part_b_decoupled_lr_tuned"] = part_b
    out["elapsed_sec"] = round(time.time() - t0, 2)
    out_path = ROOT / "data" / "17_qst_final_controls.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nALL QST CONTROLS DONE in {out['elapsed_sec']}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
