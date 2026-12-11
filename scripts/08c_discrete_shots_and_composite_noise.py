#!/usr/bin/env python3
"""Revision Suite 08c: True Discrete Bitstring Finite-Shot PSR Training (S in {25, 100, inf}),
Complete Table 3 (All 8 Schedules w/ per-seed arrays), Composite Hardware Noise (T1/T2 + 1Q/2Q + Readout + Affine Rescaling),
and Exact Pauli-Weight Observable Variance Survival Audit."""
import json
import sys
import time
from pathlib import Path
import numpy as np
import jax
import jax.numpy as jnp
import optax

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dru_pqc.schedules import SCHEDULES_8_8
from dru_pqc.circuit import StandardDRUPQC, _rx, _ry, _rz
from dru_pqc.tasks import make_mackey_glass, make_burgers_pde, make_cluster_ising

jax.config.update("jax_default_matmul_precision", "highest")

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


# ==============================================================================
# PART 1: TRUE DISCRETE BITSTRING SHOT-SAMPLED PSR TRAINING (S in {25, 100, inf})
# ==============================================================================
def run_true_discrete_shot_psr():
    """Exact joint bitstring categorical sampling from 2^6=64 outcome probabilities for BOTH
    shared forward predictions y_S(x) and every shifted parameter circuit theta_k +/- pi/2!
    Captures exact Cov(Z_j, Z_k), discrete shot quantization, and cross-parameter forward correlation.
    """
    print("\n=== PART 1: True Discrete Bitstring Finite-Shot PSR (S=25, 100, inf; 200 ep, 5 seeds) ===", flush=True)
    n_qubits = 6
    dim = 1 << n_qubits
    idx = jnp.arange(dim, dtype=jnp.int32)
    z_mean_per_bitstring = jnp.mean(
        jnp.stack([jnp.where(((idx >> (n_qubits - 1 - q)) & 1) == 0, 1.0, -1.0) for q in range(n_qubits)], axis=0),
        axis=0,
    ).astype(jnp.float32)  # (64,)

    def sample_zmean_from_probs(key, probs, shots: int):
        # probs: (B, 64) -> sample (S, B) bitstrings via categorical on log(probs)
        logp = jnp.log(jnp.maximum(probs, 1e-12))
        bits = jax.random.categorical(key, logp[None, :, :], axis=-1, shape=(shots, probs.shape[0]))
        return jnp.mean(z_mean_per_bitstring[bits], axis=0)  # (B,)

    out = {}
    tasks = [make_mackey_glass(), make_burgers_pde()]
    for task in tasks:
        tname = task["name"]
        out[tname] = {}
        x_tr, y_tr = jnp.asarray(task["x_train"]), jnp.asarray(task["y_train"])
        x_te, y_te = jnp.asarray(task["x_test"]), jnp.asarray(task["y_test"])
        n_tr = len(y_tr)
        bsz = 64
        n_batches = max(1, n_tr // bsz)
        n_use = n_batches * bsz
        epochs = 200
        total_steps = epochs * n_batches

        for sname in CORE7:
            t_s = time.time()
            model = StandardDRUPQC(n_qubits=n_qubits, schedule=SCHEDULES_8_8[sname], entangler="brickwall_cz")
            lr_sched = optax.cosine_decay_schedule(0.03, total_steps, alpha=0.05)
            optim = optax.chain(optax.clip_by_global_norm(2.0), optax.adam(lr_sched))
            n_enc = 8 * n_qubits * 2  # 96
            n_var = 8 * n_qubits * 3  # 144
            n_tot = n_enc + n_var     # 240
            eye_shift = jnp.eye(n_tot, dtype=jnp.float32) * (0.5 * jnp.pi)

            def flat_to_params(flat):
                return {
                    "enc_angles": flat[:n_enc].reshape(8, n_qubits, 2),
                    "var_angles": flat[n_enc:].reshape(8, n_qubits, 3),
                }

            def probs_fn(flat, xb):
                st = model.statevector(flat_to_params(flat), xb)
                return jnp.abs(st) ** 2  # (B, 64)

            def make_runner(shots: int):
                def train_one(seed_key):
                    ik, lk = jax.random.split(seed_key)
                    p0 = model.init_params(ik, init_scale=0.25)
                    flat0 = jnp.concatenate([p0["enc_angles"].reshape(-1), p0["var_angles"].reshape(-1)])
                    ost0 = optim.init(flat0)

                    def ep_fn(carry, ek):
                        fl, ost = carry
                        pk, nk = jax.random.split(ek)
                        perm = jax.random.permutation(pk, n_tr)[:n_use].reshape(n_batches, bsz)
                        bks = jax.random.split(nk, n_batches)

                        def batch_fn(bc, item):
                            f_cur, o_cur = bc
                            b_idx, bk = item
                            xb, yb = x_tr[b_idx], y_tr[b_idx]
                            if shots > 0:
                                kf, kp, km = jax.random.split(bk, 3)
                                # Shared forward discrete bitstring measurement (exact Cov + cross-param corr)
                                pr0 = probs_fn(f_cur, xb)
                                y_hat_s = sample_zmean_from_probs(kf, pr0, shots)
                                resid = y_hat_s - yb  # (B,)

                                # True discrete bitstring PSR over all 240 params via chunked scan (low mem, fast GPU)
                                # Process in 12 chunks of 20 params
                                idx_chunks = jnp.arange(n_tot).reshape(12, 20)
                                k_chunks = jax.random.split(kp, 12)

                                def chunk_psr(_, ch_item):
                                    c_idx, ck = ch_item
                                    ck_p, ck_m = jax.random.split(ck)
                                    kps = jax.random.split(ck_p, 20)
                                    kms = jax.random.split(ck_m, 20)
                                    shifts = eye_shift[c_idx]  # (20, 240)
                                    def one_param(sh, k1, k2):
                                        pp = probs_fn(f_cur + sh, xb)
                                        pm = probs_fn(f_cur - sh, xb)
                                        yp = sample_zmean_from_probs(k1, pp, shots)
                                        ym = sample_zmean_from_probs(k2, pm, shots)
                                        dy = 0.5 * (yp - ym)
                                        return jnp.mean(2.0 * resid * dy)
                                    g_ch = jax.vmap(one_param)(shifts, kps, kms)
                                    return None, g_ch

                                _, g_chunks = jax.lax.scan(chunk_psr, None, (idx_chunks, k_chunks))
                                grad_f = g_chunks.reshape(n_tot)
                            else:
                                def lfn(f_in):
                                    pr = probs_fn(f_in, xb)
                                    pred = pr @ z_mean_per_bitstring
                                    return jnp.mean((pred - yb) ** 2)
                                grad_f = jax.grad(lfn)(f_cur)

                            upd, o_cur = optim.update(grad_f, o_cur, f_cur)
                            f_cur = optax.apply_updates(f_cur, upd)
                            return (f_cur, o_cur), None

                        (fl, ost), _ = jax.lax.scan(batch_fn, (fl, ost), (perm, bks))
                        return (fl, ost), None

                    (f_fin, _), _ = jax.lax.scan(ep_fn, (flat0, ost0), jax.random.split(lk, epochs))
                    pr_te = probs_fn(f_fin, x_te)
                    pred_te = pr_te @ z_mean_per_bitstring
                    return jnp.mean((pred_te - y_te) ** 2)

                return jax.jit(jax.vmap(train_one))

            out[tname][sname] = {}
            keys = jax.random.split(jax.random.PRNGKey(4000), 5)
            row = []
            for sh in [25, 100, 0]:
                tag = "inf" if sh == 0 else f"S{sh}"
                mses = jax.device_get(make_runner(sh)(keys))
                r = summarize_arr(mses)
                out[tname][sname][tag] = r
                row.append(f"{tag}={r['mean']:.5f}+/-{r['std']:.5f}")
            print(f"  TruePSR {tname:12s} {sname:9s} ({time.time()-t_s:.1f}s): " + " | ".join(row), flush=True)
    return out


# ==============================================================================
# DENSITY MATRIX KRAUS CHANNELS (DEPOLARIZING + COMPOSITE HARDWARE NOISE)
# ==============================================================================
def _apply_1q_dm_all(rho, gates):
    n = gates.shape[-3]
    bsz = rho.shape[0]
    dim = 1 << n
    cur = rho
    for q in range(n):
        left, right = 1 << q, 1 << (n - 1 - q)
        g = gates[:, q, :, :]
        cur = jnp.einsum("bij,bljrk->blirk", g, cur.reshape(bsz, left, 2, right, dim)).reshape(bsz, dim, dim)
    for q in range(n):
        left, right = 1 << q, 1 << (n - 1 - q)
        gc = jnp.conj(gates[:, q, :, :])
        cur = jnp.einsum("bij,bkljr->bklir", gc, cur.reshape(bsz, dim, left, 2, right)).reshape(bsz, dim, dim)
    return cur


def _apply_1q_kraus_all(rho, n: int, kraus_ops):
    """Apply identical single-qubit Kraus channel [K_0, K_1, ...] to every qubit sequentially."""
    bsz = rho.shape[0]
    dim = 1 << n
    cur = rho
    for q in range(n):
        left, right = 1 << q, 1 << (n - 1 - q)
        v = cur.reshape(bsz, left, 2, right, left, 2, right)
        acc = jnp.zeros_like(v)
        for K in kraus_ops:
            Kc = jnp.conj(K)
            # K on ket (axis 2), K* on bra (axis 5)
            t1 = jnp.einsum("ij,bljrmkn->blirmkn", K, v)
            t2 = jnp.einsum("pq,blirmqn->blirmpn", Kc, t1)
            acc = acc + t2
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
    # Amplitude damping (T1): K0=[[1,0],[0,sqrt(1-g)]], K1=[[0,sqrt(g)],[0,0]]
    # Phase damping (T2):     P0=[[1,0],[0,sqrt(1-gp)]], P1=[[0,0],[0,sqrt(gp)]]
    ka = [
        jnp.asarray(np.array([[1.0, 0.0], [0.0, np.sqrt(1.0 - g_amp)]], dtype=np.complex64)),
        jnp.asarray(np.array([[0.0, np.sqrt(g_amp)], [0.0, 0.0]], dtype=np.complex64)),
    ]
    kp = [
        jnp.asarray(np.array([[1.0, 0.0], [0.0, np.sqrt(1.0 - g_phi)]], dtype=np.complex64)),
        jnp.asarray(np.array([[0.0, 0.0], [0.0, np.sqrt(g_phi)]], dtype=np.complex64)),
    ]
    return ka, kp


def dm_forward_channel(model, params, x, mode="depol", p_depol=0.01,
                       p_1q=0.001, p_2q=0.01, g1_1q=0.002, gp_1q=0.002, g1_2q=0.004, gp_2q=0.004,
                       ro_e01=0.01, ro_e10=0.02):
    bsz, d_in = x.shape
    n = model.n_qubits
    dim = 1 << n
    rho = jnp.zeros((bsz, dim, dim), dtype=jnp.complex64).at[:, 0, 0].set(1.0 + 0.0j)
    enc_idx = jnp.arange(n) % d_in
    x_q = x[:, enc_idx]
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
            g_x = _rx(x_q)
            g_y = _ry(enc_a[u_ptr, :, 0])[None, :, :, :]
            g_z = _rz(enc_a[u_ptr, :, 1])[None, :, :, :]
            g = jnp.matmul(g_z, jnp.matmul(g_y, g_x))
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
            gx = _rx(var_a[b_ptr, :, 0])
            gy = _ry(var_a[b_ptr, :, 1])
            gz = _rz(var_a[b_ptr, :, 2])
            g = jnp.matmul(gz, jnp.matmul(gy, gx))[None, :, :, :]
            rho = _apply_1q_dm_all(rho, g)
            if mode == "composite":
                rho = _apply_1q_kraus_all(rho, n, k_d1)
                rho = _apply_1q_kraus_all(rho, n, k_a1)
                rho = _apply_1q_kraus_all(rho, n, k_p1)
            b_ptr += 1

    diag = jnp.real(jnp.diagonal(rho, axis1=-2, axis2=-1))  # (B, 64)
    idx = jnp.arange(dim, dtype=jnp.int32)
    z_eigs = jnp.stack([jnp.where(((idx >> (n - 1 - q)) & 1) == 0, 1.0, -1.0) for q in range(n)], axis=0).astype(jnp.float32)
    z_vals = jnp.einsum("bd,nd->bn", diag, z_eigs)  # (B, n)
    if mode == "composite":
        # Asymmetric readout error: P(0|0)=1-e01, P(1|0)=e01, P(0|1)=e10, P(1|1)=1-e10
        # <Z>_meas = (1 - e01 - e10) <Z>_true + (e10 - e01)
        z_vals = (1.0 - ro_e01 - ro_e10) * z_vals + (ro_e10 - ro_e01)
    return jnp.mean(z_vals, axis=-1), rho


def fit_affine_rescaled_mse(y_tr_pred, y_tr, y_te_pred, y_te):
    """Fit classical scalar affine map alpha * y_hat + beta strictly on training predictions."""
    A = np.column_stack([y_tr_pred, np.ones_like(y_tr_pred)])
    coef, _, _, _ = np.linalg.lstsq(A, y_tr, rcond=None)
    pred_adj = coef[0] * y_te_pred + coef[1]
    return float(np.mean((pred_adj - y_te) ** 2))


# ==============================================================================
# PART 2: COMPLETE TABLE 3 (ALL 8 SCHEDULES W/ PER-SEED ARRAYS & MEDIAN/IQR)
# ==============================================================================
def run_complete_table3_and_composite_noise():
    print("\n=== PART 2A: Complete 8-Schedule DQC Riccati (10 seeds, per-seed) ===", flush=True)
    out = {"dqc_riccati_all8": {}, "exact_dm_depol_all8": {}, "ring_cnot_all8": {}, "init10_all8": {},
           "composite_nisq_noise": {}, "pauli_weight_survival": {}}

    def u_exact(x):
        return 0.45 * jnp.sin(2.0 * jnp.pi * x) + 0.25 * jnp.cos(6.0 * jnp.pi * x) - 0.15 * jnp.sin(10.0 * jnp.pi * x)
    def du_exact(x):
        return (0.45 * 2.0 * jnp.pi * jnp.cos(2.0 * jnp.pi * x)
                - 0.25 * 6.0 * jnp.pi * jnp.sin(6.0 * jnp.pi * x)
                - 0.15 * 10.0 * jnp.pi * jnp.cos(10.0 * jnp.pi * x))
    x_col = jnp.linspace(0.0, 1.0, 64, endpoint=False)
    f_col = du_exact(x_col) + 2.0 * (u_exact(x_col) ** 2)
    u0_bc = float(u_exact(0.0))
    x_te = jnp.linspace(0.0, 1.0, 256, endpoint=False)
    y_te = u_exact(x_te)

    for sname in ALL8:
        model = StandardDRUPQC(n_qubits=6, schedule=SCHEDULES_8_8[sname], entangler="brickwall_cz")
        lr_sched = optax.cosine_decay_schedule(0.02, 400, alpha=0.05)
        optim = optax.chain(optax.clip_by_global_norm(2.0), optax.adam(lr_sched))
        def u_scalar(p, x_s):
            return model.readout(p, jnp.array([[2.0 * jnp.pi * x_s]]), mode="z_mean")[0]
        du_dx_fn = jax.grad(u_scalar, argnums=1)
        def loss_fn(p):
            u_c = jax.vmap(lambda xx: u_scalar(p, xx))(x_col)
            du_c = jax.vmap(lambda xx: du_dx_fn(p, xx))(x_col)
            res = du_c + 2.0 * (u_c ** 2) - f_col
            bc = u_scalar(p, 0.0) - u0_bc
            return jnp.mean(res ** 2) / 100.0 + 10.0 * (bc ** 2)
        def train_one(k):
            p = model.init_params(k, init_scale=0.25)
            ost = optim.init(p)
            def step(c, _):
                pp, oo = c
                l, g = jax.value_and_grad(loss_fn)(pp)
                u, oo = optim.update(g, oo, pp)
                return (optax.apply_updates(pp, u), oo), None
            (fp, _), _ = jax.lax.scan(step, (p, ost), None, length=400)
            pred = model.readout(fp, 2.0 * jnp.pi * x_te[:, None], mode="z_mean")
            return jnp.mean((pred - y_te) ** 2)
        keys = jax.random.split(jax.random.PRNGKey(5000), 10)
        mses = jax.device_get(jax.jit(jax.vmap(train_one))(keys))
        r = summarize_arr(mses)
        out["dqc_riccati_all8"][sname] = r
        print(f"  DQC {sname:9s}: mean={r['mean']:.5f}+/-{r['std']:.5f} med={r['median']:.5f} [IQR={r['iqr']:.5f}]", flush=True)

    print("\n=== PART 2B: Complete 8-Schedule ring_cnot & init=1.0 (10 seeds, per-seed) ===", flush=True)
    for cfg_name, ent, iscale in [("ring_cnot_all8", "ring_cnot", 0.25), ("init10_all8", "brickwall_cz", 1.0)]:
        for task in [make_mackey_glass(), make_burgers_pde(), make_cluster_ising()]:
            tname = task["name"]
            out[cfg_name][tname] = {}
            x_tr_j, y_tr_j = jnp.asarray(task["x_train"]), jnp.asarray(task["y_train"])
            x_te_j, y_te_j = jnp.asarray(task["x_test"]), jnp.asarray(task["y_test"])
            n_tr = len(y_tr_j)
            bsz = 64
            n_batches = max(1, n_tr // bsz)
            n_use = n_batches * bsz
            for sname in ALL8:
                model = StandardDRUPQC(n_qubits=6, schedule=SCHEDULES_8_8[sname], entangler=ent)
                lr_sched = optax.cosine_decay_schedule(0.03, 200 * n_batches, alpha=0.05)
                optim = optax.chain(optax.clip_by_global_norm(2.0), optax.adam(lr_sched))
                def train_one(k):
                    ik, lk = jax.random.split(k)
                    p = model.init_params(ik, init_scale=iscale)
                    ost = optim.init(p)
                    def ep_fn(c, ek):
                        pp, oo = c
                        perm = jax.random.permutation(ek, n_tr)[:n_use].reshape(n_batches, bsz)
                        def b_fn(bc, idx):
                            p2, o2 = bc
                            xb, yb = x_tr_j[idx], y_tr_j[idx]
                            l, g = jax.value_and_grad(lambda pin: jnp.mean((model.readout(pin, xb, mode="z_mean") - yb) ** 2))(p2)
                            u, o2 = optim.update(g, o2, p2)
                            return (optax.apply_updates(p2, u), o2), None
                        (pp, oo), _ = jax.lax.scan(b_fn, (pp, oo), perm)
                        return (pp, oo), None
                    (fp, _), _ = jax.lax.scan(ep_fn, (p, ost), jax.random.split(lk, 200))
                    return jnp.mean((model.readout(fp, x_te_j, mode="z_mean") - y_te_j) ** 2)
                keys = jax.random.split(jax.random.PRNGKey(6000), 10)
                mses = jax.device_get(jax.jit(jax.vmap(train_one))(keys))
                r = summarize_arr(mses)
                out[cfg_name][tname][sname] = r
            print(f"  {cfg_name} {tname}: 5-2-1={out[cfg_name][tname]['R2_5_2_1']['mean']:.5f} 2-5-1={out[cfg_name][tname]['M1_2_5_1']['mean']:.5f} 1-2-5={out[cfg_name][tname]['P2_1_2_5']['mean']:.5f} 4-4={out[cfg_name][tname]['B3_4x2']['mean']:.5f}", flush=True)

    print("\n=== PART 2C: Exact DM Depolarizing (All 8 Schedules, p=0, 0.01, 0.02 + Affine Rescaling) ===", flush=True)
    for task in [make_mackey_glass(), make_cluster_ising()]:
        tname = task["name"]
        out["exact_dm_depol_all8"][tname] = {}
        x_tr_j, y_tr_j = jnp.asarray(task["x_train"]), jnp.asarray(task["y_train"])
        x_te_j, y_te_j = jnp.asarray(task["x_test"]), jnp.asarray(task["y_test"])
        y_tr_np, y_te_np = np.asarray(task["y_train"]), np.asarray(task["y_test"])
        n_tr = len(y_tr_j)
        bsz = 64
        n_batches = max(1, n_tr // bsz)
        n_use = n_batches * bsz
        for sname in ALL8:
            model = StandardDRUPQC(n_qubits=6, schedule=SCHEDULES_8_8[sname], entangler="brickwall_cz")
            out["exact_dm_depol_all8"][tname][sname] = {}
            for p_err in [0.0, 0.01, 0.02]:
                lr_sched = optax.cosine_decay_schedule(0.03, 120 * n_batches, alpha=0.05)
                optim = optax.chain(optax.clip_by_global_norm(2.0), optax.adam(lr_sched))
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
                            def lf(pin):
                                pred, _ = dm_forward_channel(model, pin, xb, mode="depol", p_depol=p_err)
                                return jnp.mean((pred - yb) ** 2)
                            l, g = jax.value_and_grad(lf)(p2)
                            u, o2 = optim.update(g, o2, p2)
                            return (optax.apply_updates(p2, u), o2), None
                        (pp, oo), _ = jax.lax.scan(b_fn, (pp, oo), perm)
                        return (pp, oo), None
                    (fp, _), _ = jax.lax.scan(ep_fn, (p, ost), jax.random.split(lk, 120))
                    pred_tr, _ = dm_forward_channel(model, fp, x_tr_j, mode="depol", p_depol=p_err)
                    pred_te, _ = dm_forward_channel(model, fp, x_te_j, mode="depol", p_depol=p_err)
                    return jnp.mean((pred_te - y_te_j) ** 2), pred_tr, pred_te
                keys = jax.random.split(jax.random.PRNGKey(6500), 10)
                raw_mses, tr_preds, te_preds = jax.device_get(jax.jit(jax.vmap(train_one))(keys))
                aff_mses = [fit_affine_rescaled_mse(tr_preds[i], y_tr_np, te_preds[i], y_te_np) for i in range(10)]
                out["exact_dm_depol_all8"][tname][sname][f"p_{p_err:.2f}"] = {
                    "raw": summarize_arr(raw_mses),
                    "affine_rescaled": summarize_arr(aff_mses),
                }
            r1 = out["exact_dm_depol_all8"][tname][sname]["p_0.01"]["raw"]["mean"]
            r2 = out["exact_dm_depol_all8"][tname][sname]["p_0.02"]["raw"]["mean"]
            a2 = out["exact_dm_depol_all8"][tname][sname]["p_0.02"]["affine_rescaled"]["mean"]
            print(f"  DM-Depol {tname:16s} {sname:9s}: p1%={r1:.5f} p2%={r2:.5f} (affine={a2:.5f})", flush=True)

    print("\n=== PART 3A: Composite Hardware Noise (1Q/2Q Depol + T1/T2 + Asymmetric Readout + Affine Rescaling) ===", flush=True)
    for task in [make_mackey_glass(), make_cluster_ising()]:
        tname = task["name"]
        out["composite_nisq_noise"][tname] = {}
        x_tr_j, y_tr_j = jnp.asarray(task["x_train"]), jnp.asarray(task["y_train"])
        x_te_j, y_te_j = jnp.asarray(task["x_test"]), jnp.asarray(task["y_test"])
        y_tr_np, y_te_np = np.asarray(task["y_train"]), np.asarray(task["y_test"])
        n_tr = len(y_tr_j)
        bsz = 64
        n_batches = max(1, n_tr // bsz)
        n_use = n_batches * bsz
        for sname in CORE7:
            model = StandardDRUPQC(n_qubits=6, schedule=SCHEDULES_8_8[sname], entangler="brickwall_cz")
            lr_sched = optax.cosine_decay_schedule(0.03, 120 * n_batches, alpha=0.05)
            optim = optax.chain(optax.clip_by_global_norm(2.0), optax.adam(lr_sched))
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
                        def lf(pin):
                            pred, _ = dm_forward_channel(model, pin, xb, mode="composite")
                            return jnp.mean((pred - yb) ** 2)
                        l, g = jax.value_and_grad(lf)(p2)
                        u, o2 = optim.update(g, o2, p2)
                        return (optax.apply_updates(p2, u), o2), None
                    (pp, oo), _ = jax.lax.scan(b_fn, (pp, oo), perm)
                    return (pp, oo), None
                (fp, _), _ = jax.lax.scan(ep_fn, (p, ost), jax.random.split(lk, 120))
                pred_tr, _ = dm_forward_channel(model, fp, x_tr_j, mode="composite")
                pred_te, _ = dm_forward_channel(model, fp, x_te_j, mode="composite")
                return jnp.mean((pred_te - y_te_j) ** 2), pred_tr, pred_te
            keys = jax.random.split(jax.random.PRNGKey(6800), 10)
            raw_mses, tr_preds, te_preds = jax.device_get(jax.jit(jax.vmap(train_one))(keys))
            aff_mses = [fit_affine_rescaled_mse(tr_preds[i], y_tr_np, te_preds[i], y_te_np) for i in range(10)]
            out["composite_nisq_noise"][tname][sname] = {
                "raw": summarize_arr(raw_mses),
                "affine_rescaled": summarize_arr(aff_mses),
            }
            print(f"  Composite {tname:16s} {sname:9s}: raw={np.mean(raw_mses):.5f}+/-{np.std(raw_mses):.5f} | affine={np.mean(aff_mses):.5f}+/-{np.std(aff_mses):.5f}", flush=True)

    print("\n=== PART 3B: Exact Pauli-Weight & Observable Variance Retention Audit (n=6, p=0.01, 0.02) ===", flush=True)
    rng = np.random.default_rng(321)
    xs = jnp.asarray(rng.uniform(-np.pi, np.pi, size=(64, 6)).astype(np.float32))
    for sname in ALL8:
        model = StandardDRUPQC(n_qubits=6, schedule=SCHEDULES_8_8[sname], entangler="brickwall_cz")
        out["pauli_weight_survival"][sname] = {}
        for p_err in [0.01, 0.02]:
            q = 1.0 - 4.0 * p_err / 3.0
            retentions, purities, w_effs, grad_retentions = [], [], [], []
            for s in range(12):
                pp = model.init_params(jax.random.PRNGKey(6900 + s), init_scale=0.25)
                y0, _ = dm_forward_channel(model, pp, xs, mode="depol", p_depol=0.0)
                yp, rhop = dm_forward_channel(model, pp, xs, mode="depol", p_depol=p_err)
                var0 = float(jnp.var(y0))
                varp = float(jnp.var(yp))
                ret = varp / max(var0, 1e-12)
                pur = float(jnp.mean(jnp.real(jnp.einsum("bij,bji->b", rhop, rhop))))
                # Variance scales as q^(2 * w_eff * B) -> w_eff = ln(ret) / (2 * B * ln(q))
                w_eff = float(np.log(max(ret, 1e-12)) / (2.0 * 8.0 * np.log(q)))
                # Also exact gradient-norm retention on encoding params
                g0 = jax.grad(lambda pin: jnp.mean(dm_forward_channel(model, pin, xs[:16], mode="depol", p_depol=0.0)[0] ** 2))(pp)
                gp = jax.grad(lambda pin: jnp.mean(dm_forward_channel(model, pin, xs[:16], mode="depol", p_depol=p_err)[0] ** 2))(pp)
                gn0 = float(jnp.sqrt(jnp.mean(g0["enc_angles"] ** 2)))
                gnp = float(jnp.sqrt(jnp.mean(gp["enc_angles"] ** 2)))
                retentions.append(ret); purities.append(pur); w_effs.append(w_eff); grad_retentions.append(gnp / max(gn0, 1e-12))
            out["pauli_weight_survival"][sname][f"p_{p_err:.2f}"] = {
                "var_retention_mean": round(float(np.mean(retentions)), 4),
                "var_retention_std": round(float(np.std(retentions)), 4),
                "grad_rms_retention_mean": round(float(np.mean(grad_retentions)), 4),
                "purity_mean": round(float(np.mean(purities)), 4),
                "effective_pauli_weight_mean": round(float(np.mean(w_effs)), 3),
                "effective_pauli_weight_std": round(float(np.std(w_effs)), 3),
            }
        r2 = out["pauli_weight_survival"][sname]["p_0.02"]
        print(f"  PauliSurv {sname:9s} (p=2%): var_ret={r2['var_retention_mean']:.3f} grad_ret={r2['grad_rms_retention_mean']:.3f} w_eff={r2['effective_pauli_weight_mean']:.2f} purity={r2['purity_mean']:.3f}", flush=True)
    return out


if __name__ == "__main__":
    t0 = time.time()
    out_path = ROOT / "runs/08c_discrete_shots_and_noise.json"
    res = {}
    res["true_discrete_psr"] = run_true_discrete_shot_psr()
    atomic_write_json(out_path, res)
    res["table3_and_composite"] = run_complete_table3_and_composite_noise()
    res["elapsed_sec"] = round(time.time() - t0, 1)
    atomic_write_json(out_path, res)
    print(f"\nDONE 08c in {res['elapsed_sec']}s", flush=True)
EOF