#!/usr/bin/env python3
"""Targeted Fast Exact 64x64 DM Suite on 192.168.11.117 (~5 min total, vmap(5) fits cleanly in 8GB):
  1. Missing Table 3 DM Depolarizing schedules (P1_1_3_4, M1_2_5_1) at p=0.01, 0.02 (10 seeds = 2x5 vmap)
  2. Classical Affine Rescaling (alpha*y_hat + beta) on Exact DM Depolarizing (p=0.02) across CORE7 (5 seeds)
  3. Composite Hardware Noise (T1/T2 + 1Q/2Q Depol + Asymmetric Readout + Affine Rescaling) across CORE7 (5 seeds)
Resumes runs/08c_part23_table3_and_composite.json (preserving 2A DQC, 2B ring_cnot/init1.0, and 3B Pauli survival).
"""
import json
import sys
import time
from pathlib import Path
import numpy as np
import jax
import jax.numpy as jnp

jax.config.update("jax_default_matmul_precision", "highest")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from dru_pqc.schedules import SCHEDULES_8_8
from dru_pqc.circuit import StandardDRUPQC
from importlib import import_module

mod = import_module("08c_part23_117")
fast = import_module("08c_fast_dm_117")

CORE7 = mod.CORE7
atomic_write_json = mod.atomic_write_json
summarize_arr = mod.summarize_arr
adam_init = mod.adam_init
adam_step = mod.adam_step
make_mackey_glass = mod.make_mackey_glass
make_cluster_ising = mod.make_cluster_ising
fit_affine_rescaled_mse = mod.fit_affine_rescaled_mse
dm_forward_fast = fast.dm_forward_fast


def run_dm_job(model, task, mode, p_depol, n_seeds=5, epochs=120, seed_base=6500):
    x_tr_j, y_tr_j = jnp.asarray(task["x_train"]), jnp.asarray(task["y_train"])
    x_te_j, y_te_j = jnp.asarray(task["x_test"]), jnp.asarray(task["y_test"])
    y_tr_np, y_te_np = np.asarray(task["y_train"]), np.asarray(task["y_test"])
    n_tr, bsz = len(y_tr_j), 64
    n_batches = max(1, n_tr // bsz)
    n_use = n_batches * bsz
    tot_steps = epochs * n_batches

    def train_one(k):
        ik, lk = jax.random.split(k)
        p = model.init_params(ik, init_scale=0.25)
        ost = adam_init(p)
        def ep_fn(c, ek):
            pp, oo = c
            perm = jax.random.permutation(ek, n_tr)[:n_use].reshape(n_batches, bsz)
            def b_fn(bc, idx):
                p2, o2 = bc
                xb, yb = x_tr_j[idx], y_tr_j[idx]
                _, g = jax.value_and_grad(
                    lambda pin: jnp.mean((dm_forward_fast(model, pin, xb, mode=mode, p_depol=p_depol)[0] - yb) ** 2)
                )(p2)
                return adam_step(p2, o2, g, 0.03, tot_steps), None
            (pp, oo), _ = jax.lax.scan(b_fn, (pp, oo), perm)
            return (pp, oo), None
        (fp, _), _ = jax.lax.scan(ep_fn, (p, ost), jax.random.split(lk, epochs))
        pred_tr, _ = dm_forward_fast(model, fp, x_tr_j, mode=mode, p_depol=p_depol)
        pred_te, _ = dm_forward_fast(model, fp, x_te_j, mode=mode, p_depol=p_depol)
        return jnp.mean((pred_te - y_te_j) ** 2), pred_tr, pred_te

    fn = jax.jit(jax.vmap(train_one))
    all_keys = jax.random.split(jax.random.PRNGKey(seed_base), n_seeds)
    r_list, tr_list, te_list = [], [], []
    step_sz = min(5, n_seeds)
    for i in range(0, n_seeds, step_sz):
        rm, trp, tep = jax.device_get(fn(all_keys[i:i+step_sz]))
        r_list.append(rm); tr_list.append(trp); te_list.append(tep)
    raw_mses = np.concatenate(r_list, axis=0)
    tr_preds = np.concatenate(tr_list, axis=0)
    te_preds = np.concatenate(te_list, axis=0)
    aff_mses = [fit_affine_rescaled_mse(tr_preds[i], y_tr_np, te_preds[i], y_te_np) for i in range(n_seeds)]
    return {"raw": summarize_arr(raw_mses), "affine_rescaled": summarize_arr(aff_mses)}


def main():
    t0 = time.time()
    out_path = ROOT / "runs/08c_part23_table3_and_composite.json"
    out = json.loads(out_path.read_text()) if out_path.exists() else {}
    out["exact_dm_depol_missing2"] = {}
    out["exact_dm_depol_p002_affine_core7"] = {}
    out["composite_nisq_noise"] = {}

    mg, ci = make_mackey_glass(), make_cluster_ising()

    print("=== 1. Missing Table 3 DM Depolarizing (P1_1_3_4 & M1_2_5_1, p=0.01/0.02, 10 seeds) ===", flush=True)
    for task in [mg, ci]:
        tname = task["name"]
        out["exact_dm_depol_missing2"][tname] = {}
        for sname in ["P1_1_3_4", "M1_2_5_1"]:
            model = StandardDRUPQC(n_qubits=6, schedule=SCHEDULES_8_8[sname], entangler="brickwall_cz")
            out["exact_dm_depol_missing2"][tname][sname] = {}
            for p_err in [0.01, 0.02]:
                ts = time.time()
                r = run_dm_job(model, task, "depol", p_err, n_seeds=10, epochs=120, seed_base=6500)
                out["exact_dm_depol_missing2"][tname][sname][f"p_{p_err:.2f}"] = r
                print(f"  MissingDM {tname:16s} {sname:9s} p={p_err:.2f} ({time.time()-ts:.1f}s): raw={r['raw']['mean']:.5f}+/-{r['raw']['std']:.5f} aff={r['affine_rescaled']['mean']:.5f}", flush=True)
        atomic_write_json(out_path, out)

    print("\n=== 2. Depol p=0.02 Affine-Rescaling Control Across CORE7 (5 seeds) ===", flush=True)
    for task in [mg, ci]:
        tname = task["name"]
        out["exact_dm_depol_p002_affine_core7"][tname] = {}
        for sname in CORE7:
            ts = time.time()
            model = StandardDRUPQC(n_qubits=6, schedule=SCHEDULES_8_8[sname], entangler="brickwall_cz")
            r = run_dm_job(model, task, "depol", 0.02, n_seeds=5, epochs=120, seed_base=6500)
            out["exact_dm_depol_p002_affine_core7"][tname][sname] = r
            print(f"  DepolAff {tname:16s} {sname:9s} ({time.time()-ts:.1f}s): raw={r['raw']['mean']:.5f} -> aff={r['affine_rescaled']['mean']:.5f}", flush=True)
        atomic_write_json(out_path, out)

    print("\n=== 3. Composite Hardware Noise (T1/T2 + 1Q/2Q Depol + Readout + Affine, CORE7, 5 seeds) ===", flush=True)
    for task in [mg, ci]:
        tname = task["name"]
        out["composite_nisq_noise"][tname] = {}
        for sname in CORE7:
            ts = time.time()
            model = StandardDRUPQC(n_qubits=6, schedule=SCHEDULES_8_8[sname], entangler="brickwall_cz")
            r = run_dm_job(model, task, "composite", 0.0, n_seeds=5, epochs=120, seed_base=6800)
            out["composite_nisq_noise"][tname][sname] = r
            print(f"  Composite {tname:16s} {sname:9s} ({time.time()-ts:.1f}s): raw={r['raw']['mean']:.5f}+/-{r['raw']['std']:.5f} | aff={r['affine_rescaled']['mean']:.5f}+/-{r['affine_rescaled']['std']:.5f}", flush=True)
        atomic_write_json(out_path, out)

    out["elapsed_sec_fast"] = round(time.time() - t0, 1)
    atomic_write_json(out_path, out)
    print(f"\nDONE targeted DM + composite suite on 117 in {out['elapsed_sec_fast']}s", flush=True)


if __name__ == "__main__":
    main()
