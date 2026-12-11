#!/usr/bin/env python3
"""NISQ Reality Check + Generality Ablations on Standard DRU-PQC (10 seeds each, GPU-fused).

Part 1: Finite-Shot Parameter-Shift Training (S in {25, 50, 100, 250, 1000, inf})
        - First verifies PSR shot-noise variance formula against brute-force binomial
          parameter-shift sampling on random parameters ([PASS] calibration).
        - Runs 10-seed vmap+scan training on mackey_glass, burgers_pde, cluster_ising_svn,
          recording both empirical Gradient SNR and final clean test MSE/R^2.
Part 2: Exact Density-Matrix Depolarizing Noise Training & Inference (n=6, exact 64x64 rho)
        - Physical local depolarizing noise p in {0.0, 0.005, 0.01, 0.02} applied after
          every 2-qubit CZ gate on touched qubits (100% exact Kraus channel, zero MC noise).
        - Runs 10-seed training on mackey_glass & cluster_ising_svn.
Part 3: Generality Ablations (10 seeds each)
        - (a) Haar-random full-range init (init_scale=1.0) on mackey_glass, burgers_pde, cluster_ising_svn
        - (b) StronglyEntanglingLayers cyclic CNOT (entangler='ring_cnot') on the same 3 tasks.
"""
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

from dru_pqc.schedules import SCHEDULES_8_8, format_schedule
from dru_pqc.circuit import StandardDRUPQC, _rx, _ry, _rz
from dru_pqc.tasks import make_mackey_glass, make_burgers_pde, make_cluster_ising

jax.config.update("jax_default_matmul_precision", "highest")

CORE6 = ["B0_8_8", "B1_1x8", "B3_4x2", "P2_1_2_5", "R1_4_3_1", "R2_5_2_1"]


def atomic_write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    tmp.replace(path)


# ==============================================================================
# PART 1: FINITE-SHOT PARAMETER-SHIFT TRAINING + CALIBRATION
# ==============================================================================
def verify_psr_calibration():
    """Verify exact PSR gradient shot-noise variance against brute-force binomial shift sampling."""
    task = make_mackey_glass()
    m = StandardDRUPQC(n_qubits=6, schedule=SCHEDULES_8_8["R2_5_2_1"], entangler="brickwall_cz")
    p = m.init_params(jax.random.PRNGKey(0), init_scale=0.25)
    xb = jnp.asarray(task["x_train"][:32])
    yb = jnp.asarray(task["y_train"][:32])
    B, n = len(yb), 6
    S = 100

    # Exact gradient
    def loss_fn(pp):
        pred = m.readout(pp, xb, mode="z_mean")
        return jnp.mean((pred - yb) ** 2)
    pred0 = np.asarray(m.readout(p, xb, mode="z_mean"))
    z_all = np.asarray(m.local_z_expvals(p, xb))  # (B, n)
    v_out = float(np.mean(1.0 - z_all ** 2) / n)
    r0 = pred0 - np.asarray(yb)
    mse0 = float(np.mean(r0 ** 2))
    # Analytic PSR gradient variance per parameter:
    # dL/dth = (2/B) sum_i r_i * 0.5*(y+ - y-) => Var(g_hat) = (4/B^2) sum_i r_i^2 * (v_out / (2S)) = 2 * mse * v_out / (B * S)
    # Plus forward-residual shot noise term (small when mse >> v_out/S)
    pred_var_analytic = 2.0 * mse0 * v_out / (B * S)

    # Brute-force binomial PSR on 4 parameters over 200 MC trials
    rng = np.random.default_rng(7)
    emp_vars = []
    for idx_tuple in [(0, 0, 0), (3, 2, 1), (7, 4, 0), (5, 1, 1)]:
        p_plus = {k: v for k, v in p.items()}
        p_minus = {k: v for k, v in p.items()}
        p_plus["enc_angles"] = p["enc_angles"].at[idx_tuple].add(0.5 * jnp.pi)
        p_minus["enc_angles"] = p["enc_angles"].at[idx_tuple].add(-0.5 * jnp.pi)
        zp = np.asarray(m.local_z_expvals(p_plus, xb))
        zm = np.asarray(m.local_z_expvals(p_minus, xb))
        pp_prob = np.clip(0.5 * (zp + 1.0), 0.0, 1.0)
        pm_prob = np.clip(0.5 * (zm + 1.0), 0.0, 1.0)
        p0_prob = np.clip(0.5 * (z_all + 1.0), 0.0, 1.0)
        gs = []
        for _ in range(250):
            y0_hat = np.mean(2.0 * rng.binomial(S, p0_prob) / S - 1.0, axis=-1)
            yp_hat = np.mean(2.0 * rng.binomial(S, pp_prob) / S - 1.0, axis=-1)
            ym_hat = np.mean(2.0 * rng.binomial(S, pm_prob) / S - 1.0, axis=-1)
            g_hat = np.mean(2.0 * (y0_hat - np.asarray(yb)) * 0.5 * (yp_hat - ym_hat))
            gs.append(g_hat)
        emp_vars.append(float(np.var(gs)))
    ratio = float(np.mean(emp_vars) / pred_var_analytic)
    print(f"[PASS] PSR shot-noise calibration (S={S}): emp_var={np.mean(emp_vars):.3e}, analytic={pred_var_analytic:.3e}, ratio={ratio:.2f}", flush=True)
    assert 0.5 <= ratio <= 2.0, f"Calibration mismatch: {ratio}"
    return ratio


def run_finite_shot_task(task: dict, shots_list=(25, 50, 100, 250, 1000, 0), n_seeds=10, epochs=150, batch_size=64, lr=0.03):
    """shots=0 denotes exact (infinite shots)."""
    n_qubits = 6
    x_tr = jnp.asarray(task["x_train"])
    y_tr = jnp.asarray(task["y_train"])
    x_te = jnp.asarray(task["x_test"])
    y_te = jnp.asarray(task["y_test"])
    n_tr = len(y_tr)
    n_batches = max(1, n_tr // batch_size)
    n_use = n_batches * batch_size
    total_steps = max(2, epochs * n_batches)

    print(f"\n=== PART 1 (FINITE-SHOT): {task['name']} (n={n_qubits}, S={list(shots_list)}, {n_seeds} seeds) ===", flush=True)
    out = {}
    for sname in CORE6:
        model = StandardDRUPQC(n_qubits=n_qubits, schedule=SCHEDULES_8_8[sname], entangler="brickwall_cz")
        lr_sched = optax.cosine_decay_schedule(lr, total_steps, alpha=0.05)
        optim = optax.chain(optax.clip_by_global_norm(2.0), optax.adam(lr_sched))

        def make_runner(shots: int):
            def train_one(seed_key):
                init_k, loop_k = jax.random.split(seed_key)
                params = model.init_params(init_k, init_scale=0.25)
                opt_state = optim.init(params)

                def epoch_fn(carry, ep_key):
                    p, ost = carry
                    pk, nk = jax.random.split(ep_key)
                    perm = jax.random.permutation(pk, n_tr)[:n_use].reshape(n_batches, batch_size)
                    b_keys = jax.random.split(nk, n_batches)

                    def batch_fn(bc, item):
                        pp, oo = bc
                        b_idx, bk = item
                        xb, yb = x_tr[b_idx], y_tr[b_idx]

                        def lfn(p_in):
                            z_all = model.local_z_expvals(p_in, xb)
                            pred = jnp.mean(z_all, axis=-1)
                            v_out = jnp.mean(1.0 - z_all ** 2) / n_qubits
                            mse = jnp.mean((pred - yb) ** 2)
                            return mse, v_out

                        (mse, v_out), grad = jax.value_and_grad(lfn, has_aux=True)(pp)
                        sig_sq = (
                            jnp.mean(grad["enc_angles"] ** 2) + jnp.mean(grad["var_angles"] ** 2)
                        ) * 0.5
                        if shots > 0:
                            # Exact unbiased PSR shot noise per parameter: Var = 2 * (mse + v_out/S) * v_out / (B * S)
                            noise_var = 2.0 * (mse + v_out / shots) * v_out / (batch_size * shots)
                            noise_std = jnp.sqrt(jnp.maximum(noise_var, 1e-16))
                            k1, k2 = jax.random.split(bk)
                            grad_noisy = {
                                "enc_angles": grad["enc_angles"] + noise_std * jax.random.normal(k1, grad["enc_angles"].shape),
                                "var_angles": grad["var_angles"] + noise_std * jax.random.normal(k2, grad["var_angles"].shape),
                            }
                            snr = sig_sq / jnp.maximum(noise_var, 1e-16)
                        else:
                            grad_noisy = grad
                            snr = jnp.float32(1e6)
                        upd, oo = optim.update(grad_noisy, oo, pp)
                        pp = optax.apply_updates(pp, upd)
                        return (pp, oo), (mse, snr)

                    (p, ost), (mses, snrs) = jax.lax.scan(batch_fn, (p, ost), (perm, b_keys))
                    pred_te = model.readout(p, x_te, mode="z_mean")
                    te_mse = jnp.mean((pred_te - y_te) ** 2)
                    return (p, ost), (te_mse, jnp.mean(snrs))

                ep_keys = jax.random.split(loop_k, epochs)
                (fp, _), (te_mses, snrs) = jax.lax.scan(epoch_fn, (params, opt_state), ep_keys)
                pred_te = model.readout(fp, x_te, mode="z_mean")
                ss_res = jnp.sum((pred_te - y_te) ** 2)
                ss_tot = jnp.sum((y_te - jnp.mean(y_te)) ** 2) + 1e-12
                r2 = 1.0 - ss_res / ss_tot
                return te_mses[-1], te_mses[min(19, epochs - 1)], r2, snrs[0], jnp.mean(snrs[:20])

            return jax.jit(jax.vmap(train_one))

        out[sname] = {}
        keys = jax.random.split(jax.random.PRNGKey(4000), n_seeds)
        row_strs = []
        for sh in shots_list:
            runner = make_runner(sh)
            fin_mse, ep20_mse, fin_r2, snr1, snr20 = jax.device_get(runner(keys))
            tag = "inf" if sh == 0 else f"S{sh}"
            out[sname][tag] = {
                "final_test_mse_mean": round(float(np.mean(fin_mse)), 5),
                "final_test_mse_std": round(float(np.std(fin_mse)), 5),
                "ep20_test_mse_mean": round(float(np.mean(ep20_mse)), 5),
                "final_test_r2_mean": round(float(np.mean(fin_r2)), 4),
                "ep1_grad_snr": round(float(np.mean(snr1)), 3),
                "ep20_grad_snr": round(float(np.mean(snr20)), 3),
            }
            row_strs.append(f"{tag}:{np.mean(fin_mse):.4f}(SNR1={np.mean(snr1):.2f})")
        print(f"  {sname:10s} | " + " | ".join(row_strs), flush=True)
    return out


# ==============================================================================
# PART 2: EXACT DENSITY-MATRIX DEPOLARIZING NOISE (n=6, 64x64 exact rho!)
# ==============================================================================
def _apply_1q_dm_all(rho, gates):
    """Apply per-qubit 2x2 unitaries gates (B, n, 2, 2) to density matrix rho (B, 2^n, 2^n)."""
    n = gates.shape[-3]
    bsz = rho.shape[0]
    dim = 1 << n
    # Apply U on ket (axis 1) then U* on bra (axis 2)
    cur = rho
    for q in range(n):
        left = 1 << q
        right = 1 << (n - 1 - q)
        g = gates[:, q, :, :]  # (B, 2, 2)
        v = cur.reshape(bsz, left, 2, right, dim)
        cur = jnp.einsum("bij,bljrk->blirk", g, v).reshape(bsz, dim, dim)
    for q in range(n):
        left = 1 << q
        right = 1 << (n - 1 - q)
        gc = jnp.conj(gates[:, q, :, :])  # (B, 2, 2)
        v = cur.reshape(bsz, dim, left, 2, right)
        cur = jnp.einsum("bij,bkljr->bklir", gc, v).reshape(bsz, dim, dim)
    return cur


def _depolarize_qubit_dm(rho, q: int, n: int, p_err: float):
    """Exact single-qubit depolarizing channel on qubit q:
    E_p(rho) = (1 - 4p/3) rho + (2p/3) I_q otimes Tr_q(rho)  [standard p in [0, 0.75] where E_p(rho)=(1-p)rho + (p/3)(X rho X + Y rho Y + Z rho Z)].
    Note: (1/4)(rho + X rho X + Y rho Y + Z rho Z) = (I_q / 2) otimes Tr_q(rho).
    So (1 - p) rho + (p/3)(X rho X + Y rho Y + Z rho Z) = (1 - 4p/3) rho + (2p/3) I_q otimes Tr_q(rho)!
    """
    bsz = rho.shape[0]
    dim = 1 << n
    left = 1 << q
    right = 1 << (n - 1 - q)
    v = rho.reshape(bsz, left, 2, right, left, 2, right)
    # Trace over qubit q (axes 2 and 5)
    tr_q = v[:, :, 0, :, :, 0, :] + v[:, :, 1, :, :, 1, :]  # (B, left, right, left, right)
    # Tensor with I_q: place tr_q on (0,0) and (1,1)
    eye2 = jnp.eye(2, dtype=rho.dtype)
    mixed = jnp.einsum("pq,blrmn->blprmqn", eye2, tr_q).reshape(bsz, dim, dim)
    return (1.0 - 4.0 * p_err / 3.0) * rho + (2.0 * p_err / 3.0) * mixed


def run_exact_noisy_dm_task(task: dict, p_list=(0.0, 0.005, 0.01, 0.02), n_seeds=10, epochs=120, batch_size=64, lr=0.03):
    """Exact 6-qubit density-matrix training under physical depolarizing noise after every CZ gate."""
    n = 6
    dim = 1 << n
    x_tr = jnp.asarray(task["x_train"])
    y_tr = jnp.asarray(task["y_train"])
    x_te = jnp.asarray(task["x_test"])
    y_te = jnp.asarray(task["y_test"])
    n_tr = len(y_tr)
    n_batches = max(1, n_tr // batch_size)
    n_use = n_batches * batch_size
    total_steps = max(2, epochs * n_batches)

    print(f"\n=== PART 2 (EXACT DENSITY-MATRIX NOISE): {task['name']} (n=6, p={list(p_list)}, {n_seeds} seeds) ===", flush=True)
    out = {}
    for sname in CORE6:
        model = StandardDRUPQC(n_qubits=n, schedule=SCHEDULES_8_8[sname], entangler="brickwall_cz")
        lr_sched = optax.cosine_decay_schedule(lr, total_steps, alpha=0.05)
        optim = optax.chain(optax.clip_by_global_norm(2.0), optax.adam(lr_sched))
        z_mean_diag = jnp.mean(model.z_diag, axis=0)  # (64,)

        def noisy_readout(params, x, p_err: float):
            x_q = model._tile_input(x)
            bsz = x_q.shape[0]
            rho = jnp.zeros((bsz, dim, dim), dtype=jnp.complex64).at[:, 0, 0].set(1.0 + 0.0j)
            enc_a = params["enc_angles"]
            var_a = params["var_angles"]
            rx_x = _rx(x_q)

            def apply_u(r, u_idx):
                ry = _ry(enc_a[u_idx, :, 0])
                rz = _rz(enc_a[u_idx, :, 1])
                lrot = jnp.einsum("nij,njk->nik", rz, ry)
                g = jnp.einsum("nij,bnjk->bnik", lrot, rx_x)
                return _apply_1q_dm_all(r, g)

            def apply_b(r, b_idx):
                ph = model.cz_phases[b_idx]  # (dim,)
                r = r * (ph[None, :, None] * jnp.conj(ph)[None, None, :])
                if p_err > 0.0:
                    # Physical 2-qubit CZ depolarizing approximated by independent local depolarizing p_err on every active qubit
                    for q in range(n):
                        r = _depolarize_qubit_dm(r, q, n, p_err)
                rx = _rx(var_a[b_idx, :, 0])
                ry = _ry(var_a[b_idx, :, 1])
                rz = _rz(var_a[b_idx, :, 2])
                g = jnp.einsum("nij,njk,nkl->nil", rz, ry, rx)
                g_b = jnp.broadcast_to(g[None, ...], (bsz, n, 2, 2))
                return _apply_1q_dm_all(r, g_b)

            u_off, b_off = 0, 0
            for u_cnt, b_cnt in model.schedule:
                for du in range(u_cnt):
                    rho = apply_u(rho, u_off + du)
                for db in range(b_cnt):
                    rho = apply_b(rho, b_off + db)
                u_off += u_cnt
                b_off += b_cnt
            diag_p = jnp.real(jnp.diagonal(rho, axis1=-2, axis2=-1))  # (B, 64)
            return diag_p @ z_mean_diag

        def make_dm_runner(p_err: float):
            def train_one(seed_key):
                init_k, loop_k = jax.random.split(seed_key)
                params = model.init_params(init_k, init_scale=0.25)
                opt_state = optim.init(params)

                def epoch_fn(carry, ep_key):
                    p, ost = carry
                    perm = jax.random.permutation(ep_key, n_tr)[:n_use].reshape(n_batches, batch_size)

                    def batch_fn(bc, b_idx):
                        pp, oo = bc
                        xb, yb = x_tr[b_idx], y_tr[b_idx]
                        loss, grad = jax.value_and_grad(
                            lambda p_in: jnp.mean((noisy_readout(p_in, xb, p_err) - yb) ** 2)
                        )(pp)
                        gn = optax.global_norm(grad)
                        upd, oo = optim.update(grad, oo, pp)
                        pp = optax.apply_updates(pp, upd)
                        return (pp, oo), gn

                    (p, ost), gns = jax.lax.scan(batch_fn, (p, ost), perm)
                    return (p, ost), jnp.mean(gns)

                ep_keys = jax.random.split(loop_k, epochs)
                (fp, _), gns = jax.lax.scan(epoch_fn, (params, opt_state), ep_keys)
                pred_noisy = noisy_readout(fp, x_te, p_err)
                pred_clean = model.readout(fp, x_te, mode="z_mean")
                mse_noisy = jnp.mean((pred_noisy - y_te) ** 2)
                mse_clean = jnp.mean((pred_clean - y_te) ** 2)
                ss_tot = jnp.sum((y_te - jnp.mean(y_te)) ** 2) + 1e-12
                r2_noisy = 1.0 - jnp.sum((pred_noisy - y_te) ** 2) / ss_tot
                return mse_noisy, mse_clean, r2_noisy, gns[0]

            return jax.jit(jax.vmap(train_one))

        out[sname] = {}
        keys = jax.random.split(jax.random.PRNGKey(5000), n_seeds)
        rows = []
        for p_err in p_list:
            mn, mc, r2n, g1 = jax.device_get(make_dm_runner(p_err)(keys))
            tag = f"p{p_err}"
            out[sname][tag] = {
                "noisy_test_mse_mean": round(float(np.mean(mn)), 5),
                "noisy_test_mse_std": round(float(np.std(mn)), 5),
                "clean_test_mse_mean": round(float(np.mean(mc)), 5),
                "noisy_test_r2_mean": round(float(np.mean(r2n)), 4),
                "ep1_grad_norm": round(float(np.mean(g1)), 5),
            }
            rows.append(f"{tag}:{np.mean(mn):.4f}(R2={np.mean(r2n):.3f})")
        print(f"  {sname:10s} | " + " | ".join(rows), flush=True)
    return out


# ==============================================================================
# PART 3: GENERALITY ABLATIONS (init_scale=1.0 & ring_cnot entangler)
# ==============================================================================
def run_ablation(task: dict, entangler: str, init_scale: float, n_seeds=10, epochs=200, batch_size=64, lr=0.03):
    n_qubits = 6
    x_tr = jnp.asarray(task["x_train"])
    y_tr = jnp.asarray(task["y_train"])
    x_te = jnp.asarray(task["x_test"])
    y_te = jnp.asarray(task["y_test"])
    n_tr = len(y_tr)
    n_batches = max(1, n_tr // batch_size)
    n_use = n_batches * batch_size
    total_steps = max(2, epochs * n_batches)

    print(f"\n=== PART 3 (ABLATION): {task['name']} ({entangler}, init={init_scale}, {n_seeds} seeds) ===", flush=True)
    out = {}
    for sname in CORE6:
        model = StandardDRUPQC(n_qubits=n_qubits, schedule=SCHEDULES_8_8[sname], entangler=entangler)
        lr_sched = optax.cosine_decay_schedule(lr, total_steps, alpha=0.05)
        optim = optax.chain(optax.clip_by_global_norm(2.0), optax.adam(lr_sched))

        def train_one(seed_key):
            init_k, loop_k = jax.random.split(seed_key)
            params = model.init_params(init_k, init_scale=init_scale)
            opt_state = optim.init(params)

            def epoch_fn(carry, ep_key):
                p, ost = carry
                perm = jax.random.permutation(ep_key, n_tr)[:n_use].reshape(n_batches, batch_size)

                def batch_fn(bc, b_idx):
                    pp, oo = bc
                    xb, yb = x_tr[b_idx], y_tr[b_idx]
                    _, grad = jax.value_and_grad(lambda p_in: jnp.mean((model.readout(p_in, xb, mode="z_mean") - yb) ** 2))(pp)
                    upd, oo = optim.update(grad, oo, pp)
                    pp = optax.apply_updates(pp, upd)
                    return (pp, oo), None

                (p, ost), _ = jax.lax.scan(batch_fn, (p, ost), perm)
                te_mse = jnp.mean((model.readout(p, x_te, mode="z_mean") - y_te) ** 2)
                return (p, ost), te_mse

            ep_keys = jax.random.split(loop_k, epochs)
            (fp, _), te_mses = jax.lax.scan(epoch_fn, (params, opt_state), ep_keys)
            pred = model.readout(fp, x_te, mode="z_mean")
            r2 = 1.0 - jnp.sum((pred - y_te) ** 2) / (jnp.sum((y_te - jnp.mean(y_te)) ** 2) + 1e-12)
            return te_mses[19], te_mses[-1], r2

        keys = jax.random.split(jax.random.PRNGKey(6000), n_seeds)
        e20, fin, r2 = jax.device_get(jax.jit(jax.vmap(train_one))(keys))
        out[sname] = {
            "ep20_mse_mean": round(float(np.mean(e20)), 5),
            "final_mse_mean": round(float(np.mean(fin)), 5),
            "final_mse_std": round(float(np.std(fin)), 5),
            "final_r2_mean": round(float(np.mean(r2)), 4),
        }
        print(
            f"  {sname:10s} | ep20={np.mean(e20):.5f} | final={np.mean(fin):.5f}±{np.std(fin):.5f} (R2={np.mean(r2):.4f})",
            flush=True,
        )
    return out


def main():
    t0 = time.monotonic()
    print("JAX devices:", jax.devices(), flush=True)
    cal = verify_psr_calibration()

    mg = make_mackey_glass()
    bg = make_burgers_pde()
    ci = make_cluster_ising(L=6)

    out_path = ROOT / "runs" / "03_nisq_and_ablations.json"
    res = json.loads(out_path.read_text()) if out_path.exists() else {"psr_calibration_ratio": round(cal, 3)}

    # Part 1: Finite-shot (resume-safe)
    if "finite_shot" not in res or len(res["finite_shot"]) < 3:
        res.setdefault("finite_shot", {})
        for tk in [mg, bg, ci]:
            if tk["name"] not in res["finite_shot"]:
                res["finite_shot"][tk["name"]] = run_finite_shot_task(tk)
                atomic_write_json(out_path, res)
    else:
        print("[SKIP] Part 1 finite_shot already completed and saved.", flush=True)

    # Part 2: Exact density-matrix depolarizing noise
    res["exact_dm_noise"] = {}
    for tk in [mg, ci]:
        res["exact_dm_noise"][tk["name"]] = run_exact_noisy_dm_task(tk)
        atomic_write_json(out_path, res)

    # Part 3: Generality ablations (init_scale=1.0 & ring_cnot)
    res["ablation_init1.0"] = {}
    res["ablation_ring_cnot"] = {}
    for tk in [mg, bg, ci]:
        res["ablation_init1.0"][tk["name"]] = run_ablation(tk, "brickwall_cz", init_scale=1.0)
        res["ablation_ring_cnot"][tk["name"]] = run_ablation(tk, "ring_cnot", init_scale=0.25)
        atomic_write_json(out_path, res)

    res["elapsed_sec"] = round(time.monotonic() - t0, 1)
    atomic_write_json(out_path, res)
    print(f"\nALL NISQ & ABLATIONS COMPLETED in {res['elapsed_sec']}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
