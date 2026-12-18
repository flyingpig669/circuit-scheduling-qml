#!/usr/bin/env python3
"""Archived float64 JAX rank saturation audit across ALL 128 coupled compositions
of R = B = 8 at n = 6 qubits (plus consecutive-interface decoupled control),
reusing the exact JAX float64 eigensolver from scripts/13_predictive_mechanism_tests.py.
"""
from __future__ import annotations

import json
import runpy
import time
from itertools import combinations
from pathlib import Path

import jax
jax.config.update("jax_enable_x64", True)

ROOT = Path(__file__).resolve().parents[1]


def all_compositions(total: int) -> list[tuple[int, ...]]:
    out = []
    for M in range(1, total + 1):
        for cuts in combinations(range(1, total), M - 1):
            pts = (0,) + cuts + (total,)
            out.append(tuple(pts[i + 1] - pts[i] for i in range(M)))
    return out


def main():
    t0 = time.time()
    mod = runpy.run_path(str(ROOT / "scripts" / "13_predictive_mechanism_tests.py"))
    compute_diag = mod["compute_diagnostics_for_schedule"]

    comps = all_compositions(8)
    assert len(comps) == 128
    coupled_results = {}
    mismatches = 0
    by_triggers = {0: 0, 1: 0, 2: 0}
    two_trigger_list = []

    for idx, u in enumerate(comps):
        sched = [(x, x) for x in u]
        name = "-".join(str(x) for x in u)
        res = compute_diag(
            sched,
            n=6,
            hi_max=42,
            n_spec_seeds=1,
            n_single_seeds=2,
            n_single_inputs=2,
            do_multi=False,
            do_eps025_single=False,
        )
        cap = int(res["thm1_cap"])
        ranks = res["single_eps1.0"]["unique_ranks"]
        match = ranks == [cap]
        if not match:
            mismatches += 1
        k = sum(1 for m in range(1, len(sched) - 1) if sched[m][1] == 1 and sched[m + 1][0] >= 2)
        by_triggers[k] = by_triggers.get(k, 0) + 1
        coupled_results[name] = {
            "schedule": sched,
            "M": len(sched),
            "n_internal_reductions": k,
            "thm1_cap": cap,
            "unique_ranks": ranks,
            "exact_match": match,
            "min_nz_median": res["single_eps1.0"]["min_nz_median"],
        }
        if k >= 2:
            two_trigger_list.append({"name": name, "thm1_cap": cap, "unique_ranks": ranks})
        if (idx + 1) % 32 == 0 or k >= 2:
            print(f"[{idx+1:3d}/128] {name:16s} M={len(sched)} trig={k} cap={cap} ranks={ranks} match={match}", flush=True)

    # Decoupled consecutive-interface control: u=(2,2,2,2), b=(3,1,1,3) -> 2 consecutive b_m=1 triggers
    dec_sched = [(2, 3), (2, 1), (2, 1), (2, 3)]
    dec_res = compute_diag(
        dec_sched, n=6, hi_max=42, n_spec_seeds=1, n_single_seeds=2, n_single_inputs=2,
        do_multi=False, do_eps025_single=False,
    )
    dec_cap = int(dec_res["thm1_cap"])
    dec_ranks = dec_res["single_eps1.0"]["unique_ranks"]
    dec_ctrl = {
        "schedule": dec_sched,
        "n_internal_reductions": 2,
        "thm1_cap": dec_cap,
        "unique_ranks": dec_ranks,
        "exact_match": dec_ranks == [dec_cap],
        "min_nz_median": dec_res["single_eps1.0"]["min_nz_median"],
    }
    print(f"[DECOUPLED] u=(2,2,2,2), b=(3,1,1,3): cap={dec_cap} ranks={dec_ranks} match={dec_ctrl['exact_match']}", flush=True)

    out = {
        "n_qubits": 6,
        "R": 8,
        "B": 8,
        "tol": 1e-10,
        "evals_per_schedule": 4,
        "total_coupled_schedules": len(comps),
        "total_coupled_evals": len(comps) * 4,
        "coupled_mismatches": mismatches,
        "trigger_distribution": by_triggers,
        "two_trigger_schedules": two_trigger_list,
        "decoupled_consecutive_control": dec_ctrl,
        "coupled_schedules": coupled_results,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    out_path = ROOT / "data" / "15_rank_audit_128.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"DONE in {out['elapsed_sec']}s: 128/128 coupled mismatches={mismatches}, triggers={by_triggers}")


if __name__ == "__main__":
    main()
