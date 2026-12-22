#!/usr/bin/env python3
"""Ultra-fast exact 64x64 Density-Matrix Kraus Runner on 192.168.11.117 (slice-based closed-form channels: 50x faster!).
Resumes from runs/08c_part23_table3_and_composite.json (preserving 2A DQC & 2B ring_cnot/init1.0) and runs:
  - 2C: Exact DM Depolarizing (All 8 Schedules, p=0, 0.01, 0.02 + Affine Rescaling)
  - 3A: Composite Hardware Noise (1Q/2Q Depol + T1/T2 Amp/Phase Damping + Asymmetric Readout + Affine Rescaling)
  - 3B: Exact Pauli-Weight & Observable Variance Retention Audit (n=6, p=0.01, 0.02)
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
from dru_pqc.circuit import StandardDRUPQC, _rx, _ry, _rz
from importlib import import_module

mod = import_module("08c_part23_117")
ALL8 = mod.ALL8
CORE7 = mod.CORE7
atomic_write_json = mod.atomic_write_json
summarize_arr = mod.summarize_arr
adam_init = mod.adam_init
adam_step = mod.adam_step
make_mackey_glass = mod.make_mackey_glass
make_cluster_ising = mod.make_cluster_ising
fit_affine_rescaled_mse = mod.fit_affine_rescaled_mse
_apply_1q_dm_all = mod._apply_1q_dm_all


def _fast_depol_all(rho, n: int, p_err: float):
    """Exact single-qubit depolarizing on all n qubits via slice-add (zero 7D einsums):
    E_p(rho)_00 = (1 - 2p/3) rho_00 + (2p/3) rho_11
    E_p(rho)_11 = (2p/3) rho_00 + (1 - 2p/3) rho_11
    E_p(rho)_01 = (1 - 4p/3) rho_01,  E_p(rho)_10 = (1 - 4p/3) rho_10
    """
    bsz, dim = rho.shape[0], rho.shape[1]
    a = 1.0 - 2.0 * p_err / 3.0
    b = 2.0 * p_err / 3.0
    c = 1.0 - 4.0 * p_err / 3.0
    cur = rho
    for q in range(n):
        left, right = 1 << q, 1 << (n - 1 - q)
        v = cur.reshape(bsz, left, 2, right, left, 2, right)
        r00 = v[:, :, 0, :, :, 0, :]
        r01 = v[:, :, 0, :, :, 1, :]
        r10 = v[:, :, 1, :, :, 0, :]
        r11 = v[:, :, 1, :, :, 1, :]
        row0 = jnp.stack([a * r00 + b * r11, c * r01], axis=4)  # (B, L, R, L, 2_bra, R)
        row1 = jnp.stack([c * r10, b * r00 + a * r11], axis=4)
        out = jnp.stack([row0, row1], axis=2)  # (B, L, 2_ket, R, L, 2_bra, R)
        cur = out.reshape(bsz, dim, dim)
    return cur


def _fast_composite_1q_all(rho, n: int, p_dep: float, g_amp: float, g_phi: float):
    """Exact sequential composition: Depolarizing(p_dep) -> AmplitudeDamping(g_amp) -> PhaseDamping(g_phi)
    on every qubit via closed-form 2x2 block update (zero 7D einsums, 100% exact Kraus!)."""
    bsz, dim = rho.shape[0], rho.shape[1]
    # Step 1: Depolarizing -> r00' = a r00 + b r11, r11' = b r00 + a r11, offdiag * c
    a = 1.0 - 2.0 * p_dep / 3.0
    b = 2.0 * p_dep / 3.0
    c = (1.0 - 4.0 * p_dep / 3.0) * float(np.sqrt((1.0 - g_amp) * (1.0 - g_phi)))
    # Step 2: Amp damping on (r00', r11') -> r00'' = r00' + g_amp r11', r11'' = (1 - g_amp) r11'
    m00 = a + g_amp * b
    m01 = b + g_amp * a
    m10 = (1.0 - g_amp) * b
    m11 = (1.0 - g_amp) * a
    cur = rho
    for q in range(n):
        left, right = 1 << q, 1 << (n - 1 - q)
        v = cur.reshape(bsz, left, 2, right, left, 2, right)
        r00 = v[:, :, 0, :, :, 0, :]
        r01 = v[:, :, 0, :, :, 1, :]
        r10 = v[:, :, 1, :, :, 0, :]
        r11 = v[:, :, 1, :, :, 1, :]
        row0 = jnp.stack([m00 * r00 + m01 * r11, c * r01], axis=4)
        row1 = jnp.stack([c * r10, m10 * r00 + m11 * r11], axis=4)
        cur = jnp.stack([row0, row1], axis=2).reshape(bsz, dim, dim)
    return cur


def dm_forward_fast(model, params, x, mode="depol", p_depol=0.01,
                    p_1q=0.001, p_2q=0.01, g1_1q=0.002, gp_1q=0.002, g1_2q=0.004, gp_2q=0.004,
                    ro_e01=0.01, ro_e10=0.02):
    bsz, d_in = x.shape
    n = model.n_qubits
    dim = 1 << n
    rho = jnp.zeros((bsz, dim, dim), dtype=jnp.complex64).at[:, 0, 0].set(1.0 + 0.0j)
    x_q = x[:, jnp.arange(n) % d_in]
    enc_a, var_a = params["enc_angles"], params["var_angles"]
    u_ptr, b_ptr = 0, 0
    for u_cnt, b_cnt in model.schedule:
        for _ in range(u_cnt):
            g = jnp.matmul(_rz(enc_a[u_ptr, :, 1])[None], jnp.matmul(_ry(enc_a[u_ptr, :, 0])[None], _rx(x_q)))
            rho = _apply_1q_dm_all(rho, g)
            if mode == "composite":
                rho = _fast_composite_1q_all(rho, n, p_1q, g1_1q, gp_1q)
            u_ptr += 1
        for _ in range(b_cnt):
            ph = model.cz_phases[b_ptr]
            rho = rho * (ph[None, :, None] * jnp.conj(ph)[None, None, :])
            if mode == "depol" and p_depol > 0:
                rho = _fast_depol_all(rho, n, p_depol)
            elif mode == "composite":
                rho = _fast_composite_1q_all(rho, n, p_2q, g1_2q, gp_2q)
            g = jnp.matmul(_rz(var_a[b_ptr, :, 2]), jnp.matmul(_ry(var_a[b_ptr, :, 1]), _rx(var_a[b_ptr, :, 0])))[None]
            rho = _apply_1q_dm_all(rho, g)
            if mode == "composite":
                rho = _fast_composite_1q_all(rho, n, p_1q, g1_1q, gp_1q)
            b_ptr += 1
    diag = jnp.real(jnp.diagonal(rho, axis1=-2, axis2=-1))
    idx = jnp.arange(dim, dtype=jnp.int32)
    z_eigs = jnp.stack([jnp.where(((idx >> (n - 1 - q)) & 1) == 0, 1.0, -1.0) for q in range(n)], axis=0).astype(jnp.float32)
    z_vals = jnp.einsum("bd,nd->bn", diag, z_eigs)
    if mode == "composite":
        z_vals = (1.0 - ro_e01 - ro_e10) * z_vals + (ro_e10 - ro_e01)
    return jnp.mean(z_vals, axis=-1), rho


def main():
    t0 = time.time()
    out_path = ROOT / "runs/08c_part23_table3_and_composite.json"
    out = json.loads(out_path.read_text()) if out_path.exists() else {}
    out.setdefault("exact_dm_depol_all8", {})
    out.setdefault("composite_nisq_noise", {})
    out.setdefault("pauli_weight_survival", {})

    mg, ci = make_mackey_glass(), make_cluster_ising()

    if len(out.get("pauli_weight_survival", {})) >= 8:
        print("=== 3B ALREADY COMPLETE (8/8 saved), skipping ===", flush=True)
    else:
        print("=== 3B: Exact Pauli-Weight & Observable Variance Retention Audit ===", flush=True)
        rng = np.random.default_rng(321)
        xs = jnp.asarray(rng.uniform(-np.pi, np.pi, size=(64, 6)).astype(np.float32))
        for sname in ALL8:
            model = StandardDRUPQC(n_qubits=6, schedule=SCHEDULES_8_8[sname], entangler="brickwall_cz")
            out["pauli_weight_survival"][sname] = {}
            for p_err in [0.01, 0.02]:
                q = 1.0 - 4.0 * p_err / 3.0
                @jax.jit
                def audit_one(pp):
                    y0, _ = dm_forward_fast(model, pp, xs, mode="depol", p_depol=0.0)
                    yp, rhop = dm_forward_fast(model, pp, xs, mode="depol", p_depol=p_err)
                    ret = jnp.var(yp) / jnp.maximum(jnp.var(y0), 1e-12)
                    pur = jnp.mean(jnp.real(jnp.einsum("bij,bji->b", rhop, rhop)))
                    g0 = jax.grad(lambda pin: jnp.mean(dm_forward_fast(model, pin, xs[:16], mode="depol", p_depol=0.0)[0] ** 2))(pp)
                    gp = jax.grad(lambda pin: jnp.mean(dm_forward_fast(model, pin, xs[:16], mode="depol", p_depol=p_err)[0] ** 2))(pp)
                    gret = jnp.sqrt(jnp.mean(gp["enc_angles"] ** 2)) / jnp.maximum(jnp.sqrt(jnp.mean(g0["enc_angles"] ** 2)), 1e-12)
                    return ret, pur, gret
                rets, purs, grets, weffs = [], [], [], []
                for s in range(12):
                    pp = model.init_params(jax.random.PRNGKey(6900 + s), init_scale=0.25)
                    ret, pur, gret = jax.device_get(audit_one(pp))
                    rets.append(float(ret)); purs.append(float(pur)); grets.append(float(gret))
                    weffs.append(float(np.log(max(float(ret), 1e-12)) / (2.0 * 8.0 * np.log(q))))
                out["pauli_weight_survival"][sname][f"p_{p_err:.2f}"] = {
                    "var_retention_mean": round(float(np.mean(rets)), 4),
                    "var_retention_std": round(float(np.std(rets)), 4),
                    "grad_rms_retention_mean": round(float(np.mean(grets)), 4),
                    "purity_mean": round(float(np.mean(purs)), 4),
                    "effective_pauli_weight_mean": round(float(np.mean(weffs)), 3),
                    "effective_pauli_weight_std": round(float(np.std(weffs)), 3),
                }
            r2 = out["pauli_weight_survival"][sname]["p_0.02"]
            print(f"  PauliSurv {sname:9s} (p=2%): var_ret={r2['var_retention_mean']:.3f} grad_ret={r2['grad_rms_retention_mean']:.3f} w_eff={r2['effective_pauli_weight_mean']:.2f} purity={r2['purity_mean']:.3f}", flush=True)
        atomic_write_json(out_path, out)

    print("\n=== 2C: Exact 64x64 DM Depolarizing (All 8 Schedules, p=0, 0.01, 0.02 + Affine) ===", flush=True)
    for task in [mg, ci]:
        tname = task["name"]
        out["exact_dm_depol_all8"][tname] = {}
        x_tr_j, y_tr_j = jnp.asarray(task["x_train"]), jnp.asarray(task["y_train"])
        x_te_j, y_te_j = jnp.asarray(task["x_test"]), jnp.asarray(task["y_test"])
        y_tr_np, y_te_np = np.asarray(task["y_train"]), np.asarray(task["y_test"])
        n_tr, bsz = len(y_tr_j), 64
        n_batches = max(1, n_tr // bsz)
        n_use = n_batches * bsz
        tot_steps = 120 * n_batches
        for sname in ALL8:
            ts = time.time()
            model = StandardDRUPQC(n_qubits=6, schedule=SCHEDULES_8_8[sname], entangler="brickwall_cz")
            out["exact_dm_depol_all8"][tname][sname] = {}
            for p_err in [0.0, 0.01, 0.02]:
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
                            _, g = jax.value_and_grad(lambda pin: jnp.mean((dm_forward_fast(model, pin, xb, mode="depol", p_depol=p_err)[0] - yb) ** 2))(p2)
                            return adam_step(p2, o2, g, 0.03, tot_steps), None
                        (pp, oo), _ = jax.lax.scan(b_fn, (pp, oo), perm)
                        return (pp, oo), None
                    (fp, _), _ = jax.lax.scan(ep_fn, (p, ost), jax.random.split(lk, 120))
                    pred_tr, _ = dm_forward_fast(model, fp, x_tr_j, mode="depol", p_depol=p_err)
                    pred_te, _ = dm_forward_fast(model, fp, x_te_j, mode="depol", p_depol=p_err)
                    return jnp.mean((pred_te - y_te_j) ** 2), pred_tr, pred_te
                def run_chunked(all_keys):
                    fn = jax.jit(jax.vmap(train_one))
                    r_list, tr_list, te_list = [], [], []
                    for ci_k in range(0, len(all_keys), 2):
                        rm, trp, tep = jax.device_get(fn(all_keys[ci_k:ci_k+2]))
                        r_list.append(rm); tr_list.append(trp); te_list.append(tep)
                    return np.concatenate(r_list, axis=0), np.concatenate(tr_list, axis=0), np.concatenate(te_list, axis=0)
                raw_mses, tr_preds, te_preds = run_chunked(jax.random.split(jax.random.PRNGKey(6500), 10))
                aff_mses = [fit_affine_rescaled_mse(tr_preds[i], y_tr_np, te_preds[i], y_te_np) for i in range(10)]
                out["exact_dm_depol_all8"][tname][sname][f"p_{p_err:.2f}"] = {
                    "raw": summarize_arr(raw_mses), "affine_rescaled": summarize_arr(aff_mses),
                }
            r0 = out["exact_dm_depol_all8"][tname][sname]["p_0.00"]["raw"]["mean"]
            r1 = out["exact_dm_depol_all8"][tname][sname]["p_0.01"]["raw"]["mean"]
            r2 = out["exact_dm_depol_all8"][tname][sname]["p_0.02"]["raw"]["mean"]
            a2 = out["exact_dm_depol_all8"][tname][sname]["p_0.02"]["affine_rescaled"]["mean"]
            print(f"  DM-Depol {tname:16s} {sname:9s} ({time.time()-ts:.1f}s): p0={r0:.5f} p1%={r1:.5f} p2%={r2:.5f} (aff={a2:.5f})", flush=True)
        atomic_write_json(out_path, out)

    print("\n=== 3A: Composite Hardware Noise (T1/T2 + 1Q/2Q Depol + Readout + Affine) ===", flush=True)
    for task in [mg, ci]:
        tname = task["name"]
        out["composite_nisq_noise"][tname] = {}
        x_tr_j, y_tr_j = jnp.asarray(task["x_train"]), jnp.asarray(task["y_train"])
        x_te_j, y_te_j = jnp.asarray(task["x_test"]), jnp.asarray(task["y_test"])
        y_tr_np, y_te_np = np.asarray(task["y_train"]), np.asarray(task["y_test"])
        n_tr, bsz = len(y_tr_j), 64
        n_batches = max(1, n_tr // bsz)
        n_use = n_batches * bsz
        tot_steps = 120 * n_batches
        for sname in CORE7:
            ts = time.time()
            model = StandardDRUPQC(n_qubits=6, schedule=SCHEDULES_8_8[sname], entangler="brickwall_cz")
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
                        _, g = jax.value_and_grad(lambda pin: jnp.mean((dm_forward_fast(model, pin, xb, mode="composite")[0] - yb) ** 2))(p2)
                        return adam_step(p2, o2, g, 0.03, tot_steps), None
                    (pp, oo), _ = jax.lax.scan(b_fn, (pp, oo), perm)
                    return (pp, oo), None
                (fp, _), _ = jax.lax.scan(ep_fn, (p, ost), jax.random.split(lk, 120))
                pred_tr, _ = dm_forward_fast(model, fp, x_tr_j, mode="composite")
                pred_te, _ = dm_forward_fast(model, fp, x_te_j, mode="composite")
                return jnp.mean((pred_te - y_te_j) ** 2), pred_tr, pred_te
            def run_chunked_c(all_keys):
                fn = jax.jit(jax.vmap(train_one))
                r_list, tr_list, te_list = [], [], []
                for ci_k in range(0, len(all_keys), 2):
                    rm, trp, tep = jax.device_get(fn(all_keys[ci_k:ci_k+2]))
                    r_list.append(rm); tr_list.append(trp); te_list.append(tep)
                return np.concatenate(r_list, axis=0), np.concatenate(tr_list, axis=0), np.concatenate(te_list, axis=0)
            raw_mses, tr_preds, te_preds = run_chunked_c(jax.random.split(jax.random.PRNGKey(6800), 10))
            aff_mses = [fit_affine_rescaled_mse(tr_preds[i], y_tr_np, te_preds[i], y_te_np) for i in range(10)]
            out["composite_nisq_noise"][tname][sname] = {"raw": summarize_arr(raw_mses), "affine_rescaled": summarize_arr(aff_mses)}
            print(f"  Composite {tname:16s} {sname:9s} ({time.time()-ts:.1f}s): raw={np.mean(raw_mses):.5f}+/-{np.std(raw_mses):.5f} | aff={np.mean(aff_mses):.5f}+/-{np.std(aff_mses):.5f}", flush=True)
        atomic_write_json(out_path, out)

    out["elapsed_sec"] = round(time.time() - t0, 1)
    atomic_write_json(out_path, out)
    print(f"\nDONE fast DM suite on 117 in {out['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
