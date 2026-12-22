#!/usr/bin/env python3
"""Ring-CNOT and Pauli-weight controls. Shared density-matrix helpers."""
import json
import sys
import time
from pathlib import Path
import numpy as np
from scipy.linalg import eigh
import jax
import jax.numpy as jnp

jax.config.update("jax_default_matmul_precision", "highest")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from dru_pqc.schedules import SCHEDULES_8_8
from dru_pqc.circuit import StandardDRUPQC, _rx, _ry, _rz

ALL8  = ["B0_8_8", "B3_4x2", "B1_1x8", "P1_1_3_4", "P2_1_2_5", "M1_2_5_1", "R1_4_3_1", "R2_5_2_1"]
CORE7 = ["B0_8_8", "B3_4x2", "B1_1x8", "P2_1_2_5", "M1_2_5_1", "R1_4_3_1", "R2_5_2_1"]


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


# Pure-JAX clipped Adam with cosine decay (exact match to optax)
def adam_init(params):
    m = jax.tree_util.tree_map(jnp.zeros_like, params)
    v = jax.tree_util.tree_map(jnp.zeros_like, params)
    return (m, v, jnp.int32(0))


def adam_step(params, opt_state, grads, lr_init, total_steps, alpha=0.05, max_norm=2.0, b1=0.9, b2=0.999, eps=1e-8):
    m, v, step = opt_state
    # Global norm clipping
    leaves = jax.tree_util.tree_leaves(grads)
    gnorm = jnp.sqrt(sum(jnp.sum(x ** 2) for x in leaves) + 1e-16)
    scale = jnp.minimum(1.0, max_norm / gnorm)
    grads = jax.tree_util.tree_map(lambda g: g * scale, grads)
    # Cosine decay schedule
    pct = jnp.minimum(step.astype(jnp.float32) / jnp.maximum(total_steps, 1.0), 1.0)
    lr = lr_init * (alpha + (1.0 - alpha) * 0.5 * (1.0 + jnp.cos(jnp.pi * pct)))
    step_next = step + 1
    m_new = jax.tree_util.tree_map(lambda mi, gi: b1 * mi + (1.0 - b1) * gi, m, grads)
    v_new = jax.tree_util.tree_map(lambda vi, gi: b2 * vi + (1.0 - b2) * (gi ** 2), v, grads)
    bc1 = 1.0 - b1 ** step_next
    bc2 = 1.0 - b2 ** step_next
    params_new = jax.tree_util.tree_map(
        lambda p, mi, vi: p - lr * (mi / bc1) / (jnp.sqrt(vi / bc2) + eps),
        params, m_new, v_new
    )
    return params_new, (m_new, v_new, step_next)


# Offline deterministic tasks (identical to src/dru_pqc/tasks.py, zero sklearn needed)
def make_mackey_glass(tau=17, d_in=6, stride=2, horizon=10, n_train=600, n_test=300):
    beta, gamma, n_pow, dt = 0.2, 0.1, 10, 0.1
    sub = int(round(1.0 / dt))
    delay_steps = tau * sub
    burn = 1000 * sub
    total_units = 1000 + n_train + n_test + d_in * stride + horizon + 50
    total_steps = total_units * sub
    x = np.zeros(total_steps, dtype=np.float64)
    x[: delay_steps + 1] = 1.2
    for t in range(delay_steps, total_steps - 1):
        xt, xtau = x[t], x[t - delay_steps]
        x[t + 1] = xt + dt * (beta * xtau / (1.0 + xtau ** n_pow) - gamma * xt)
    series = x[burn::sub][: n_train + n_test + (d_in - 1) * stride + horizon]
    mu = series[: n_train + (d_in - 1) * stride].mean()
    sd = series[: n_train + (d_in - 1) * stride].std() + 1e-8
    s_norm = (series - mu) / sd
    X, Y = [], []
    start = (d_in - 1) * stride
    for idx in range(start, start + n_train + n_test):
        X.append([s_norm[idx - k * stride] for k in range(d_in)])
        Y.append(s_norm[idx + horizon])
    X = (np.pi * np.tanh(np.asarray(X, dtype=np.float32) / 2.0)).astype(np.float32)
    Y = np.asarray(Y, dtype=np.float32)
    y_max = max(float(np.max(np.abs(Y[:n_train]))), 1e-6)
    Y = np.clip(0.75 * Y / y_max, -0.95, 0.95).astype(np.float32)
    return {"name": "mackey_glass", "x_train": X[:n_train], "y_train": Y[:n_train],
            "x_test": X[n_train:n_train+n_test], "y_test": Y[n_train:n_train+n_test]}


def make_cluster_ising(L=6, n_samples=480, seed=42):
    I2 = np.eye(2, dtype=np.float64)
    X2 = np.array([[0, 1], [1, 0]], dtype=np.float64)
    Z2 = np.array([[1, 0], [0, -1]], dtype=np.float64)
    def op_on(ops_dict):
        res = np.array([[1.0]])
        for q in range(L):
            res = np.kron(res, ops_dict.get(q, I2))
        return res
    H_zz = sum(op_on({i: Z2, (i + 1) % L: Z2}) for i in range(L))
    H_x  = sum(op_on({i: X2}) for i in range(L))
    H_zxz = sum(op_on({(i - 1) % L: Z2, i: X2, (i + 1) % L: Z2}) for i in range(L))
    obs_list = [
        H_x / L, H_zz / L, H_zxz / L,
        sum(op_on({i: Z2, (i + 2) % L: Z2}) for i in range(L)) / L,
        sum(op_on({i: X2, (i + 1) % L: X2}) for i in range(L)) / L,
        sum(op_on({i: Z2, (i + 3) % L: Z2}) for i in range(L)) / L,
    ]
    rng = np.random.default_rng(seed)
    h1s = rng.uniform(0.0, 2.0, size=n_samples)
    h2s = rng.uniform(-1.5, 1.5, size=n_samples)
    feats, svns = [], []
    half = 1 << (L // 2)
    for h1, h2 in zip(h1s, h2s):
        H = -H_zz - h1 * H_x - h2 * H_zxz
        _, vecs = eigh(H, subset_by_index=[0, 0])
        psi = vecs[:, 0]
        feats.append([float(psi @ (O @ psi)) for O in obs_list])
        M = psi.reshape(half, half)
        svals = np.linalg.svd(M, compute_uv=False)
        p = np.maximum(svals ** 2, 1e-15)
        svns.append(float(-np.sum(p * np.log2(p))))
    X = (np.pi * np.asarray(feats, dtype=np.float32)).astype(np.float32)
    svns = np.asarray(svns, dtype=np.float32)
    y = (1.6 * (svns / (L / 2.0)) - 0.8).astype(np.float32)
    idx = rng.permutation(n_samples)
    n_tr = int(0.67 * n_samples)
    return {"name": "cluster_ising_svn", "x_train": X[idx[:n_tr]], "y_train": y[idx[:n_tr]],
            "x_test": X[idx[n_tr:]], "y_test": y[idx[n_tr:]]}


def _apply_1q_dm_all(rho, gates):
    n = gates.shape[-3]
    bsz, dim = rho.shape[0], rho.shape[1]
    cur = rho
    for q in range(n):
        left, right = 1 << q, 1 << (n - 1 - q)
        cur = jnp.einsum("bij,bljrk->blirk", gates[:, q], cur.reshape(bsz, left, 2, right, dim)).reshape(bsz, dim, dim)
    for q in range(n):
        left, right = 1 << q, 1 << (n - 1 - q)
        cur = jnp.einsum("bij,bkljr->bklir", jnp.conj(gates[:, q]), cur.reshape(bsz, dim, left, 2, right)).reshape(bsz, dim, dim)
    return cur


def _apply_1q_kraus_all(rho, n: int, kraus_ops):
    bsz, dim = rho.shape[0], rho.shape[1]
    cur = rho
    for q in range(n):
        left, right = 1 << q, 1 << (n - 1 - q)
        v = cur.reshape(bsz, left, 2, right, left, 2, right)
        acc = jnp.zeros_like(v)
        for K in kraus_ops:
            t1 = jnp.einsum("ij,bljrmkn->blirmkn", K, v)
            acc = acc + jnp.einsum("pq,blirmqn->blirmpn", jnp.conj(K), t1)
        cur = acc.reshape(bsz, dim, dim)
    return cur


def _depol_kraus(p_err: float):
    s0 = np.sqrt(max(1.0 - p_err, 0.0))
    sp = np.sqrt(p_err / 3.0)
    I2 = np.array([[1, 0], [0, 1]], dtype=np.complex64)
    X  = np.array([[0, 1], [1, 0]], dtype=np.complex64)
    Y  = np.array([[0, -1j], [1j, 0]], dtype=np.complex64)
    Z  = np.array([[1, 0], [0, -1]], dtype=np.complex64)
    return [jnp.asarray(s0 * I2), jnp.asarray(sp * X), jnp.asarray(sp * Y), jnp.asarray(sp * Z)]


def _amp_phase_damp_kraus(g_amp: float, g_phi: float):
    ka = [jnp.asarray(np.array([[1.0, 0.0], [0.0, np.sqrt(1.0 - g_amp)]], dtype=np.complex64)),
          jnp.asarray(np.array([[0.0, np.sqrt(g_amp)], [0.0, 0.0]], dtype=np.complex64))]
    kp = [jnp.asarray(np.array([[1.0, 0.0], [0.0, np.sqrt(1.0 - g_phi)]], dtype=np.complex64)),
          jnp.asarray(np.array([[0.0, 0.0], [0.0, np.sqrt(g_phi)]], dtype=np.complex64))]
    return ka, kp


def dm_forward_channel(model, params, x, mode="depol", p_depol=0.01,
                       p_1q=0.001, p_2q=0.01, g1_1q=0.002, gp_1q=0.002, g1_2q=0.004, gp_2q=0.004,
                       ro_e01=0.01, ro_e10=0.02):
    bsz, d_in = x.shape
    n = model.n_qubits
    dim = 1 << n
    rho = jnp.zeros((bsz, dim, dim), dtype=jnp.complex64).at[:, 0, 0].set(1.0 + 0.0j)
    x_q = x[:, jnp.arange(n) % d_in]
    enc_a, var_a = params["enc_angles"], params["var_angles"]
    k_dep = _depol_kraus(p_depol) if mode == "depol" and p_depol > 0 else None
    if mode == "composite":
        k_d1 = _depol_kraus(p_1q)
        k_a1, k_p1 = _amp_phase_damp_kraus(g1_1q, gp_1q)
        k_d2 = _depol_kraus(p_2q)
        k_a2, k_p2 = _amp_phase_damp_kraus(g1_2q, gp_2q)
    u_ptr, b_ptr = 0, 0
    for u_cnt, b_cnt in model.schedule:
        for _ in range(u_cnt):
            g = jnp.matmul(_rz(enc_a[u_ptr, :, 1])[None], jnp.matmul(_ry(enc_a[u_ptr, :, 0])[None], _rx(x_q)))
            rho = _apply_1q_dm_all(rho, g)
            if mode == "composite":
                rho = _apply_1q_kraus_all(rho, n, k_d1)
                rho = _apply_1q_kraus_all(rho, n, k_a1)
                rho = _apply_1q_kraus_all(rho, n, k_p1)
            u_ptr += 1
        for _ in range(b_cnt):
            ph = model.cz_phases[b_ptr]
            rho = rho * (ph[None, :, None] * jnp.conj(ph)[None, None, :])
            if mode == "depol" and p_depol > 0:
                rho = _apply_1q_kraus_all(rho, n, k_dep)
            elif mode == "composite":
                rho = _apply_1q_kraus_all(rho, n, k_d2)
                rho = _apply_1q_kraus_all(rho, n, k_a2)
                rho = _apply_1q_kraus_all(rho, n, k_p2)
            g = jnp.matmul(_rz(var_a[b_ptr, :, 2]), jnp.matmul(_ry(var_a[b_ptr, :, 1]), _rx(var_a[b_ptr, :, 0])))[None]
            rho = _apply_1q_dm_all(rho, g)
            if mode == "composite":
                rho = _apply_1q_kraus_all(rho, n, k_d1)
                rho = _apply_1q_kraus_all(rho, n, k_a1)
                rho = _apply_1q_kraus_all(rho, n, k_p1)
            b_ptr += 1
    diag = jnp.real(jnp.diagonal(rho, axis1=-2, axis2=-1))
    idx = jnp.arange(dim, dtype=jnp.int32)
    z_eigs = jnp.stack([jnp.where(((idx >> (n - 1 - q)) & 1) == 0, 1.0, -1.0) for q in range(n)], axis=0).astype(jnp.float32)
    z_vals = jnp.einsum("bd,nd->bn", diag, z_eigs)
    if mode == "composite":
        z_vals = (1.0 - ro_e01 - ro_e10) * z_vals + (ro_e10 - ro_e01)
    return jnp.mean(z_vals, axis=-1), rho


def fit_affine_rescaled_mse(y_tr_pred, y_tr, y_te_pred, y_te):
    A = np.column_stack([y_tr_pred, np.ones_like(y_tr_pred)])
    coef, _, _, _ = np.linalg.lstsq(A, y_tr, rcond=None)
    return float(np.mean((coef[0] * y_te_pred + coef[1] - y_te) ** 2))


def main():
    t0 = time.time()
    out_path = ROOT / "runs/08c_part23_table3_and_composite.json"
    out = {"ring_cnot_all8": {}, "pauli_weight_survival": {}}
    mg = make_mackey_glass()

    print("\n=== 2B: Complete 8-Schedule ring_cnot (10 seeds) ===", flush=True)
    for cfg_name, ent, iscale in [("ring_cnot_all8", "ring_cnot", 0.25)]:
        for task in [mg]:
            tname = task["name"]
            out[cfg_name][tname] = {}
            x_tr_j, y_tr_j = jnp.asarray(task["x_train"]), jnp.asarray(task["y_train"])
            x_te_j, y_te_j = jnp.asarray(task["x_test"]), jnp.asarray(task["y_test"])
            n_tr, bsz = len(y_tr_j), 64
            n_batches = max(1, n_tr // bsz)
            n_use = n_batches * bsz
            tot_steps = 200 * n_batches
            for sname in ALL8:
                model = StandardDRUPQC(n_qubits=6, schedule=SCHEDULES_8_8[sname], entangler=ent)
                def train_one(k):
                    ik, lk = jax.random.split(k)
                    p = model.init_params(ik, init_scale=iscale)
                    ost = adam_init(p)
                    def ep_fn(c, ek):
                        pp, oo = c
                        perm = jax.random.permutation(ek, n_tr)[:n_use].reshape(n_batches, bsz)
                        def b_fn(bc, idx):
                            p2, o2 = bc
                            xb, yb = x_tr_j[idx], y_tr_j[idx]
                            _, g = jax.value_and_grad(lambda pin: jnp.mean((model.readout(pin, xb, mode="z_mean") - yb) ** 2))(p2)
                            return adam_step(p2, o2, g, 0.03, tot_steps), None
                        (pp, oo), _ = jax.lax.scan(b_fn, (pp, oo), perm)
                        return (pp, oo), None
                    (fp, _), _ = jax.lax.scan(ep_fn, (p, ost), jax.random.split(lk, 200))
                    return jnp.mean((model.readout(fp, x_te_j, mode="z_mean") - y_te_j) ** 2)
                mses = jax.device_get(jax.jit(jax.vmap(train_one))(jax.random.split(jax.random.PRNGKey(6000), 10)))
                out[cfg_name][tname][sname] = summarize_arr(mses)
            print(f"  {cfg_name} {tname}: 521={out[cfg_name][tname]['R2_5_2_1']['mean']:.5f} 251={out[cfg_name][tname]['M1_2_5_1']['mean']:.5f} 125={out[cfg_name][tname]['P2_1_2_5']['mean']:.5f} 44={out[cfg_name][tname]['B3_4x2']['mean']:.5f}", flush=True)
    atomic_write_json(out_path, out)

    print("\n=== 3B: Exact Pauli-Weight & Observable Variance Retention Audit ===", flush=True)
    rng = np.random.default_rng(321)
    xs = jnp.asarray(rng.uniform(-np.pi, np.pi, size=(64, 6)).astype(np.float32))
    for sname in ALL8:
        model = StandardDRUPQC(n_qubits=6, schedule=SCHEDULES_8_8[sname], entangler="brickwall_cz")
        out["pauli_weight_survival"][sname] = {}
        for p_err in [0.02]:
            q = 1.0 - 4.0 * p_err / 3.0
            retentions, purities, w_effs, grad_rets = [], [], [], []
            for s in range(12):
                pp = model.init_params(jax.random.PRNGKey(6900 + s), init_scale=0.25)
                y0, _ = dm_forward_channel(model, pp, xs, mode="depol", p_depol=0.0)
                yp, rhop = dm_forward_channel(model, pp, xs, mode="depol", p_depol=p_err)
                ret = float(jnp.var(yp)) / max(float(jnp.var(y0)), 1e-12)
                pur = float(jnp.mean(jnp.real(jnp.einsum("bij,bji->b", rhop, rhop))))
                w_eff = float(np.log(max(ret, 1e-12)) / (2.0 * 8.0 * np.log(q)))
                g0 = jax.grad(lambda pin: jnp.mean(dm_forward_channel(model, pin, xs[:16], mode="depol", p_depol=0.0)[0] ** 2))(pp)
                gp = jax.grad(lambda pin: jnp.mean(dm_forward_channel(model, pin, xs[:16], mode="depol", p_depol=p_err)[0] ** 2))(pp)
                gn0 = float(jnp.sqrt(jnp.mean(g0["enc_angles"] ** 2)))
                gnp = float(jnp.sqrt(jnp.mean(gp["enc_angles"] ** 2)))
                retentions.append(ret); purities.append(pur); w_effs.append(w_eff); grad_rets.append(gnp / max(gn0, 1e-12))
            out["pauli_weight_survival"][sname][f"p_{p_err:.2f}"] = {
                "var_retention_mean": round(float(np.mean(retentions)), 4),
                "var_retention_std": round(float(np.std(retentions)), 4),
                "grad_rms_retention_mean": round(float(np.mean(grad_rets)), 4),
                "purity_mean": round(float(np.mean(purities)), 4),
                "effective_pauli_weight_mean": round(float(np.mean(w_effs)), 3),
                "effective_pauli_weight_std": round(float(np.std(w_effs)), 3),
            }
        r2 = out["pauli_weight_survival"][sname]["p_0.02"]
        print(f"  PauliSurv {sname:9s} (p=2%): var_ret={r2['var_retention_mean']:.3f} grad_ret={r2['grad_rms_retention_mean']:.3f} w_eff={r2['effective_pauli_weight_mean']:.2f} purity={r2['purity_mean']:.3f}", flush=True)

    out["elapsed_sec"] = round(time.time() - t0, 1)
    atomic_write_json(out_path, out)
    print(f"\nDONE 08c_part23 on 117 in {out['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
