#!/usr/bin/env python3
"""Topology rank controls and composite noise on Mackey-Glass."""
import json
import sys
import time
from pathlib import Path
import numpy as np
from scipy.stats import wilcoxon
import jax
import jax.numpy as jnp
import optax

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dru_pqc.schedules import SCHEDULES_8_8
from dru_pqc.circuit import StandardDRUPQC, _rx, _ry, _rz
from dru_pqc.tasks import (
    make_mackey_glass,
)

ALL9 = ["B0_8_8", "B3_4x2", "B2_2x4", "B1_1x8", "P1_1_3_4", "P2_1_2_5", "M1_2_5_1", "R1_4_3_1", "R2_5_2_1"]
ALL8 = ["B0_8_8", "B3_4x2", "B1_1x8", "P1_1_3_4", "P2_1_2_5", "M1_2_5_1", "R1_4_3_1", "R2_5_2_1"]


def atomic_write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    tmp.replace(path)


def summarize_arr(arr):
    a = np.asarray(arr, dtype=np.float64)
    q25, med, q75 = np.percentile(a, [25, 50, 75])
    return {
        "mean": round(float(np.mean(a)), 6),
        "std": round(float(np.std(a)), 6),
        "median": round(float(med), 6),
        "iqr": round(float(q75 - q25), 6),
        "per_seed": [round(float(x), 6) for x in a],
    }


def paired_wilcoxon(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    diff = a - b
    wins = int(np.sum(diff < 0))
    if np.allclose(diff, 0.0):
        return {"p_raw": 1.0, "wins": wins, "n": len(a)}
    res = wilcoxon(diff, alternative="two-sided", method="exact")
    return {"p_raw": round(float(res.pvalue), 6), "wins": wins, "n": len(a)}


# ==============================================================================
# PART 9A: float64 Single-Input QFIM at true tol=1e-10 (and tol=1e-6)
# ==============================================================================
def run_part_9a():
    jax.config.update("jax_enable_x64", True)
    print("\n=== PART 9A: float64 Single-Input QFIM (tol=1e-10 vs 1e-6, ALL9) ===", flush=True)
    n = 6
    rng = np.random.default_rng(77)
    xs_single = rng.uniform(-np.pi, np.pi, size=(4, n))
    out = {}

    def _metrics(F_mat, tol):
        evals = np.linalg.eigvalsh(0.5 * (F_mat + F_mat.T))
        evals = np.sort(np.maximum(evals, 0.0))[::-1]
        hard_rank = int(np.sum(evals > tol))
        lam_min_pos = float(evals[hard_rank - 1]) if hard_rank > 0 else 0.0
        lam_max_zero = float(evals[hard_rank]) if hard_rank < len(evals) else 0.0
        return hard_rank, lam_min_pos, lam_max_zero

    def state_f64(model, params, x_one):
        x_q = x_one[jnp.arange(n) % n]
        st = jnp.zeros((1 << n,), dtype=jnp.complex128).at[0].set(1.0 + 0.0j)
        enc_a, var_a = params["enc_angles"].astype(jnp.float64), params["var_angles"].astype(jnp.float64)
        u_ptr, b_ptr = 0, 0
        for u_cnt, b_cnt in model.schedule:
            for _ in range(u_cnt):
                g = jnp.matmul(_rz(enc_a[u_ptr, :, 1]), jnp.matmul(_ry(enc_a[u_ptr, :, 0]), _rx(x_q)))
                for q in range(n):
                    left, right = 1 << q, 1 << (n - 1 - q)
                    st = jnp.einsum("ij,ljr->lir", g[q], st.reshape(left, 2, right)).reshape(-1)
                u_ptr += 1
            for _ in range(b_cnt):
                if model.entangler == "brickwall_cz":
                    st = st * model.cz_phases[b_ptr].astype(jnp.complex128)
                else:
                    stride = (b_ptr % max(1, n - 1)) + 1
                    for c in range(n):
                        t = (c + stride) % n
                        lo, hi = min(c, t), max(c, t)
                        s0, s1, s2 = 1 << lo, 1 << (hi - lo - 1), 1 << (n - 1 - hi)
                        blk = st.reshape(s0, 2, s1, 2, s2)
                        if c < t:
                            blk = blk.at[:, 1, :, :, :].set(blk[:, 1, :, ::-1, :])
                        else:
                            blk = blk.at[:, :, :, 1, :].set(blk[:, ::-1, :, 1, :])
                        st = blk.reshape(-1)
                g = jnp.matmul(_rz(var_a[b_ptr, :, 2]), jnp.matmul(_ry(var_a[b_ptr, :, 1]), _rx(var_a[b_ptr, :, 0])))
                for q in range(n):
                    left, right = 1 << q, 1 << (n - 1 - q)
                    st = jnp.einsum("ij,ljr->lir", g[q], st.reshape(left, 2, right)).reshape(-1)
                b_ptr += 1
        return st

    for ent in ["brickwall_cz", "ring_cnot"]:
        out[ent] = {}
        for sname in ALL9:
            model = StandardDRUPQC(n_qubits=n, schedule=SCHEDULES_8_8[sname], entangler=ent)
            def enc_fn(ef, va, x_one):
                st = state_f64(model, {"enc_angles": ef.reshape(8, n, 2), "var_angles": va}, x_one)
                return jnp.concatenate([jnp.real(st), jnp.imag(st)])
            jac_fn = jax.jit(jax.jacrev(enc_fn, argnums=0))
            r10, p10, z10, r6, p6, z6 = [], [], [], [], [], []
            for s in range(4):
                p = model.init_params(jax.random.PRNGKey(300 + s), init_scale=1.0)
                ef = p["enc_angles"].astype(jnp.float64).reshape(-1)
                va = p["var_angles"].astype(jnp.float64)
                for xi in xs_single:
                    J = np.asarray(jac_fn(ef, va, jnp.asarray(xi)))
                    dim = 1 << n
                    dpsi = J[:dim, :] + 1j * J[dim:, :]
                    psi = np.asarray(state_f64(model, p, jnp.asarray(xi)))
                    ov = np.conj(psi) @ dpsi
                    F = 4.0 * np.real(dpsi.conj().T @ dpsi - np.outer(ov.conj(), ov))
                    a, b, c = _metrics(F, 1e-10)
                    r10.append(a); p10.append(b); z10.append(c)
                    a2, b2, c2 = _metrics(F, 1e-6)
                    r6.append(a2); p6.append(b2); z6.append(c2)
            out[ent][sname] = {
                "tol_1e10": {"hard_rank_unique": sorted(list(set(r10))), "min_nonzero_eval": float(np.min(p10)), "max_zero_eval": float(np.max(z10))},
                "tol_1e6":  {"hard_rank_unique": sorted(list(set(r6))),  "min_nonzero_eval": float(np.min(p6)),  "max_zero_eval": float(np.max(z6))},
            }
            print(f"  {ent:12s} {sname:9s}: tol1e-10={out[ent][sname]['tol_1e10']['hard_rank_unique']} [{out[ent][sname]['tol_1e10']['max_zero_eval']:.2e}, {out[ent][sname]['tol_1e10']['min_nonzero_eval']:.2e}] | tol1e-6={out[ent][sname]['tol_1e6']['hard_rank_unique']}", flush=True)
    jax.config.update("jax_enable_x64", False)
    return out


# ==============================================================================
# Composite noise control
# ==============================================================================
def run_part_9c_dm():
    jax.config.update("jax_default_matmul_precision", "highest")
    print("\n=== PART 9C-2: n=10 Seeds Exact 64x64 DM Composite Noise (ALL8, 120 ep) ===", flush=True)
    # Import fast DM forward from 08c_fast_dm_117
    sys.path.insert(0, str(ROOT / "scripts"))
    from importlib import import_module
    fast = import_module("08c_fast_dm_117")
    dm_forward_fast = fast.dm_forward_fast

    out = {"results": {}, "paired_wilcoxon_affine": {}}
    for task in [make_mackey_glass()]:
        tname = task["name"]
        out["results"][tname] = {}
        x_tr_j, y_tr_j = jnp.asarray(task["x_train"]), jnp.asarray(task["y_train"])
        x_te_j, y_te_j = jnp.asarray(task["x_test"]), jnp.asarray(task["y_test"])
        y_tr_np, y_te_np = np.asarray(task["y_train"]), np.asarray(task["y_test"])
        n_tr, bsz = len(y_tr_j), 64
        n_batches = max(1, n_tr // bsz)
        n_use = n_batches * bsz
        epochs = 120
        tot_steps = epochs * n_batches
        lr_sched = optax.cosine_decay_schedule(0.03, tot_steps, alpha=0.05)
        optim = optax.chain(optax.clip_by_global_norm(2.0), optax.adam(lr_sched))

        for sname in ALL8:
            t_s = time.time()
            model = StandardDRUPQC(n_qubits=6, schedule=SCHEDULES_8_8[sname], entangler="brickwall_cz")
            def train_one(k):
                ik, lk = jax.random.split(k)
                p = model.init_params(ik, init_scale=0.25)
                ost = optim.init(p)
                def ep_fn(c, ek):
                    pp, oo = c
                    perm = jax.random.permutation(ek, n_tr)[:n_use].reshape(n_batches, bsz)
                    def b_fn(bc, idx):
                        p2, o2 = bc
                        xb, yb = x_tr_j[idx], y_tr_j[idx]
                        _, g = jax.value_and_grad(
                            lambda pin: jnp.mean((dm_forward_fast(model, pin, xb, mode="composite", p_depol=0.01)[0] - yb) ** 2)
                        )(p2)
                        u, o2 = optim.update(g, o2, p2)
                        return (optax.apply_updates(p2, u), o2), None
                    (pp, oo), _ = jax.lax.scan(b_fn, (pp, oo), perm)
                    return (pp, oo), None
                (fp, _), _ = jax.lax.scan(ep_fn, (p, ost), jax.random.split(lk, epochs))
                pred_tr, _ = dm_forward_fast(model, fp, x_tr_j, mode="composite", p_depol=0.01)
                pred_te, _ = dm_forward_fast(model, fp, x_te_j, mode="composite", p_depol=0.01)
                return jnp.mean((pred_te - y_te_j) ** 2), pred_tr, pred_te

            raw_mses, tr_preds, te_preds = jax.device_get(
                jax.jit(jax.vmap(train_one))(jax.random.split(jax.random.PRNGKey(6500), 10))
            )
            aff_mses, alphas, betas = [], [], []
            for i in range(10):
                A = np.column_stack([tr_preds[i], np.ones_like(tr_preds[i])])
                coef, _, _, _ = np.linalg.lstsq(A, y_tr_np, rcond=None)
                alphas.append(float(coef[0]))
                betas.append(float(coef[1]))
                aff_mses.append(float(np.mean((coef[0] * te_preds[i] + coef[1] - y_te_np) ** 2)))

            out["results"][tname][sname] = {
                "raw": summarize_arr(raw_mses),
                "affine_rescaled": summarize_arr(aff_mses),
                "alpha_mean": round(float(np.mean(alphas)), 4),
                "alpha_std": round(float(np.std(alphas)), 4),
                "beta_mean": round(float(np.mean(betas)), 4),
                "beta_std": round(float(np.std(betas)), 4),
            }
            print(f"  DM10 {tname:17s} {sname:9s} ({time.time()-t_s:.1f}s): raw={np.mean(raw_mses):.5f} aff={np.mean(aff_mses):.5f}+/-{np.std(aff_mses):.5f} (alpha={np.mean(alphas):.2f})", flush=True)

        out["paired_wilcoxon_affine"][tname] = {}
        for hero in ["B3_4x2", "R1_4_3_1", "R2_5_2_1"]:
            for base in ["B1_1x8", "P2_1_2_5", "M1_2_5_1", "B0_8_8"]:
                out["paired_wilcoxon_affine"][tname][f"{hero}_vs_{base}"] = paired_wilcoxon(
                    out["results"][tname][hero]["affine_rescaled"]["per_seed"],
                    out["results"][tname][base]["affine_rescaled"]["per_seed"],
                )
    return out


def main():
    t0 = time.time()
    out_path = ROOT / "runs/09_final_controls.json"
    out = {}
    out["part_9a_f64_qfim"] = run_part_9a()
    atomic_write_json(out_path, out)

    out["part_9c_dm_composite_10seeds"] = run_part_9c_dm()
    out["elapsed_sec"] = round(time.time() - t0, 1)
    atomic_write_json(out_path, out)
    print(f"\nALL 09_final_controls COMPLETED in {out['elapsed_sec']}s!", flush=True)


if __name__ == "__main__":
    main()
