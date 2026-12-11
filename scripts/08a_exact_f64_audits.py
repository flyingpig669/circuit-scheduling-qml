#!/usr/bin/env python3
"""Exact float64 Audits for Revision (Light-Cone Fourier Cutoffs, QFIM Gap, Full-Parameter QFIM)."""
import json
import sys
import time
from pathlib import Path
import numpy as np
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dru_pqc.schedules import SCHEDULES_8_8
from dru_pqc.circuit import StandardDRUPQC, _rx, _ry, _rz, _apply_1q_all

ALL9 = ["B0_8_8", "B3_4x2", "B2_2x4", "B1_1x8", "P1_1_3_4", "P2_1_2_5", "M1_2_5_1", "R1_4_3_1", "R2_5_2_1"]


def atomic_write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    tmp.replace(path)


def statevector_f64(model: StandardDRUPQC, params: dict, x: jnp.ndarray) -> jnp.ndarray:
    single = (x.ndim == 1)
    if single:
        x = x[None, :]
    bsz, d_in = x.shape
    n = model.n_qubits
    dim = 1 << n
    state = jnp.zeros((bsz, dim), dtype=jnp.complex128).at[:, 0].set(1.0 + 0.0j)
    enc_idx = jnp.arange(n) % d_in
    x_q = x[:, enc_idx].astype(jnp.float64)
    enc_a = params["enc_angles"].astype(jnp.float64)
    var_a = params["var_angles"].astype(jnp.float64)

    u_ptr, b_ptr = 0, 0
    for u_cnt, b_cnt in model.schedule:
        for _ in range(u_cnt):
            g_x = _rx(x_q)
            g_y = _ry(enc_a[u_ptr, :, 0])[None, :, :, :]
            g_z = _rz(enc_a[u_ptr, :, 1])[None, :, :, :]
            g = jnp.matmul(g_z, jnp.matmul(g_y, g_x))
            state = _apply_1q_all(state, g)
            u_ptr += 1
        for _ in range(b_cnt):
            if model.entangler in ("brickwall_cz", "ring_cz"):
                phase = model.cz_phases[b_ptr].astype(jnp.complex128)
                state = state * phase[None, :]
            else:
                perm = model.cnot_perms[b_ptr]
                state = state[:, perm]
            gx = _rx(var_a[b_ptr, :, 0])
            gy = _ry(var_a[b_ptr, :, 1])
            gz = _rz(var_a[b_ptr, :, 2])
            g = jnp.matmul(gz, jnp.matmul(gy, gx))[None, :, :, :]
            state = _apply_1q_all(state, g)
            b_ptr += 1
    return state[0] if single else state


def readout_zmean_f64(model: StandardDRUPQC, params: dict, x: jnp.ndarray) -> jnp.ndarray:
    st = statevector_f64(model, params, x)
    probs = jnp.abs(st) ** 2
    n = model.n_qubits
    idx = jnp.arange(1 << n)
    z_eigs = jnp.stack([jnp.where(((idx >> (n - 1 - q)) & 1) == 0, 1.0, -1.0) for q in range(n)], axis=0).astype(jnp.float64)
    z_vals = jnp.einsum("bd,nd->bn", probs, z_eigs)
    return jnp.mean(z_vals, axis=-1)


def run_lightcone_fft():
    print("=== 1A: Exact float64 Light-Cone FFT Verification (n=4, n=6) ===", flush=True)
    res = {}
    for n in [4, 6]:
        res[f"n{n}"] = {}
        x_grid = jnp.linspace(0.0, 2.0 * np.pi, 256, endpoint=False)[:, None]
        for sname in ALL9:
            sched = SCHEDULES_8_8[sname]
            model = StandardDRUPQC(n_qubits=n, schedule=sched, entangler="brickwall_cz")
            D = [sum(b for _, b in sched[i:]) for i in range(len(sched))]
            w_lc = sum(u * min(n, 2 * d) for (u, _), d in zip(sched, D))
            w_full = n * 8
            pows = []
            for seed in range(8):
                p = model.init_params(jax.random.PRNGKey(100 + seed), init_scale=1.0)
                y = np.asarray(readout_zmean_f64(model, p, x_grid))
                fft_mag = np.abs(np.fft.rfft(y)) / len(y)
                pows.append(fft_mag)
            pows = np.mean(pows, axis=0)
            res[f"n{n}"][sname] = {
                "w_lc_theory": int(w_lc),
                "w_full": int(w_full),
                "amp_at_w_lc": float(pows[w_lc]),
                "amp_at_w_lc_plus1": float(pows[w_lc + 1]),
                "amp_at_w_full": float(pows[w_full]),
                "amp_at_w_full_plus1": float(pows[w_full + 1]),
            }
            print(f"  n={n} {sname:9s}: w_lc={w_lc:2d} amp[w_lc]={pows[w_lc]:.2e} amp[w_lc+1]={pows[w_lc+1]:.2e} amp[nR]={pows[w_full]:.2e}", flush=True)

    print("=== 1B: Shared Interior Band E_hi [13, 30] at n=4, eps=0.25 (32 seeds) ===", flush=True)
    x_grid = jnp.linspace(0.0, 2.0 * np.pi, 128, endpoint=False)[:, None]
    res["shared_band_n4_eps025"] = {}
    for sname in ALL9:
        model = StandardDRUPQC(n_qubits=4, schedule=SCHEDULES_8_8[sname], entangler="brickwall_cz")
        e_lo, e_mid, e_hi30, e_hi32, wbar = [], [], [], [], []
        for seed in range(32):
            p = model.init_params(jax.random.PRNGKey(200 + seed), init_scale=0.25)
            y = np.asarray(readout_zmean_f64(model, p, x_grid))
            pwr = np.abs(np.fft.rfft(y)) ** 2
            tot = np.sum(pwr[1:33]) + 1e-30
            tot30 = np.sum(pwr[1:31]) + 1e-30
            e_lo.append(np.sum(pwr[1:5]) / tot)
            e_mid.append(np.sum(pwr[5:13]) / tot)
            e_hi30.append(np.sum(pwr[13:31]) / tot30)
            e_hi32.append(np.sum(pwr[13:33]) / tot)
            wbar.append(np.sum(np.arange(1, 33) * pwr[1:33]) / tot)
        r = {
            "e_lo_mean": round(float(np.mean(e_lo) * 100), 3),
            "e_mid_mean": round(float(np.mean(e_mid) * 100), 3),
            "e_hi_13_30_mean": round(float(np.mean(e_hi30) * 100), 3),
            "e_hi_13_30_std": round(float(np.std(e_hi30) * 100), 3),
            "e_hi_13_32_mean": round(float(np.mean(e_hi32) * 100), 3),
            "e_hi_13_32_std": round(float(np.std(e_hi32) * 100), 3),
            "wbar_mean": round(float(np.mean(wbar)), 3),
        }
        res["shared_band_n4_eps025"][sname] = r
        print(f"  {sname:9s}: E_hi[13..30]={r['e_hi_13_30_mean']:.2f}+/-{r['e_hi_13_30_std']:.2f}%  E_hi[13..32]={r['e_hi_13_32_mean']:.2f}%", flush=True)
    return res


def compute_qfim_metrics(F_mat: np.ndarray, tol: float = 1e-6):
    evals = np.linalg.eigvalsh(0.5 * (F_mat + F_mat.T))
    evals = np.sort(np.maximum(evals, 0.0))[::-1]
    tr = float(np.sum(evals))
    hard_rank = int(np.sum(evals > tol))
    lam_min_pos = float(evals[hard_rank - 1]) if hard_rank > 0 else 0.0
    lam_max_zero = float(evals[hard_rank]) if hard_rank < len(evals) else 0.0
    p = evals / (tr + 1e-30)
    p_pos = p[p > 1e-15]
    r_eff = float(np.exp(-np.sum(p_pos * np.log(p_pos))))
    csum = np.cumsum(p)
    k90 = int(np.searchsorted(csum, 0.90) + 1)
    k90 = min(k90, len(evals))
    kappa90 = float(evals[0] / max(evals[k90 - 1], 1e-15))
    return {
        "trace": tr, "hard_rank": hard_rank,
        "lam_min_pos": lam_min_pos, "lam_max_zero": lam_max_zero,
        "r_eff": r_eff, "k90_idx": k90, "kappa90": kappa90,
    }


def run_qfim_audits():
    print("\n=== 2A: float64 Single-Input QFIM Spectral Gap (n=6, brickwall_cz & ring_cnot) ===", flush=True)
    n = 6
    out = {"single_input_f64": {}, "multi_input_full_and_enc": {}}
    rng = np.random.default_rng(77)
    xs_single = rng.uniform(-np.pi, np.pi, size=(4, n))
    for ent in ["brickwall_cz", "ring_cnot"]:
        out["single_input_f64"][ent] = {}
        for sname in ALL9:
            model = StandardDRUPQC(n_qubits=n, schedule=SCHEDULES_8_8[sname], entangler=ent)
            ranks, min_pos, max_zero = [], [], []
            def enc_state_fn(enc_flat, var_a, x_one):
                pp = {"enc_angles": enc_flat.reshape(8, n, 2), "var_angles": var_a}
                st = statevector_f64(model, pp, x_one)
                return jnp.concatenate([jnp.real(st), jnp.imag(st)])
            jac_fn = jax.jit(jax.jacrev(enc_state_fn, argnums=0))
            for s in range(4):
                p = model.init_params(jax.random.PRNGKey(300 + s), init_scale=1.0)
                ef = p["enc_angles"].astype(jnp.float64).reshape(-1)
                va = p["var_angles"].astype(jnp.float64)
                for xi in xs_single:
                    J = np.asarray(jac_fn(ef, va, jnp.asarray(xi)))
                    dim = 1 << n
                    dpsi = J[:dim, :] + 1j * J[dim:, :]
                    psi = np.asarray(statevector_f64(model, p, jnp.asarray(xi)))
                    ov = np.conj(psi) @ dpsi
                    F = 4.0 * np.real(dpsi.conj().T @ dpsi - np.outer(ov.conj(), ov))
                    m = compute_qfim_metrics(F)
                    ranks.append(m["hard_rank"])
                    min_pos.append(m["lam_min_pos"])
                    max_zero.append(m["lam_max_zero"])
            r = {
                "hard_rank_unique": sorted(list(set(ranks))),
                "min_nonzero_eval": float(np.min(min_pos)),
                "max_zero_eval": float(np.max(max_zero)),
            }
            out["single_input_f64"][ent][sname] = r
            print(f"  {ent:12s} {sname:9s}: rank={r['hard_rank_unique']} gap=[{r['max_zero_eval']:.2e}, {r['min_nonzero_eval']:.2e}]", flush=True)

    print("\n=== 2B: Multi-Input FULL (240x240) + ENC (96x96) QFIM (n=6, 12 seeds, 16 inputs) ===", flush=True)
    xs_multi = jnp.asarray(rng.uniform(-np.pi, np.pi, size=(16, n)))
    for eps in [0.25, 1.0]:
        key_eps = f"eps_{eps:.2f}"
        out["multi_input_full_and_enc"][key_eps] = {}
        for sname in ALL9:
            model = StandardDRUPQC(n_qubits=n, schedule=SCHEDULES_8_8[sname], entangler="brickwall_cz")
            def full_state_fn(flat_all, x_one):
                ea = flat_all[:96].reshape(8, n, 2)
                va = flat_all[96:].reshape(8, n, 3)
                st = statevector_f64(model, {"enc_angles": ea, "var_angles": va}, x_one)
                return jnp.concatenate([jnp.real(st), jnp.imag(st)])
            jac_one = jax.jacrev(full_state_fn, argnums=0)
            def batch_F_avg(flat_all):
                def one_F(x_one):
                    J = jac_one(flat_all, x_one)
                    dim = 1 << n
                    dpsi = J[:dim, :] + 1j * J[dim:, :]
                    ea = flat_all[:96].reshape(8, n, 2)
                    va = flat_all[96:].reshape(8, n, 3)
                    psi = statevector_f64(model, {"enc_angles": ea, "var_angles": va}, x_one)
                    ov = jnp.conj(psi) @ dpsi
                    return 4.0 * jnp.real(jnp.conj(dpsi).T @ dpsi - jnp.outer(jnp.conj(ov), ov))
                return jnp.mean(jax.vmap(one_F)(xs_multi), axis=0)
            batch_F_jit = jax.jit(batch_F_avg)

            enc_reff, enc_k90, full_reff, full_k90, full_tr, enc_tr = [], [], [], [], [], []
            for s in range(12):
                p = model.init_params(jax.random.PRNGKey(500 + s), init_scale=eps)
                flat_all = jnp.concatenate([p["enc_angles"].astype(jnp.float64).reshape(-1),
                                            p["var_angles"].astype(jnp.float64).reshape(-1)])
                F_full = np.asarray(batch_F_jit(flat_all))
                F_enc = F_full[:96, :96]
                mf = compute_qfim_metrics(F_full)
                me = compute_qfim_metrics(F_enc)
                enc_reff.append(me["r_eff"]); enc_k90.append(me["kappa90"]); enc_tr.append(me["trace"])
                full_reff.append(mf["r_eff"]); full_k90.append(mf["kappa90"]); full_tr.append(mf["trace"])
            r = {
                "enc_reff_mean": round(float(np.mean(enc_reff)), 2),
                "enc_reff_std": round(float(np.std(enc_reff)), 2),
                "enc_k90_mean": round(float(np.mean(enc_k90)), 2),
                "enc_k90_std": round(float(np.std(enc_k90)), 2),
                "full_reff_mean": round(float(np.mean(full_reff)), 2),
                "full_reff_std": round(float(np.std(full_reff)), 2),
                "full_k90_mean": round(float(np.mean(full_k90)), 2),
                "full_k90_std": round(float(np.std(full_k90)), 2),
                "enc_trace_mean": round(float(np.mean(enc_tr)), 2),
                "full_trace_mean": round(float(np.mean(full_tr)), 2),
            }
            out["multi_input_full_and_enc"][key_eps][sname] = r
            print(f"  {key_eps} {sname:9s}: ENC r={r['enc_reff_mean']:.2f}+/-{r['enc_reff_std']:.2f} k90={r['enc_k90_mean']:.2f}+/-{r['enc_k90_std']:.2f} | FULL r={r['full_reff_mean']:.2f}+/-{r['full_reff_std']:.2f} k90={r['full_k90_mean']:.2f}+/-{r['full_k90_std']:.2f}", flush=True)
    return out


if __name__ == "__main__":
    t0 = time.time()
    out = {
        "lightcone_fft": run_lightcone_fft(),
        "qfim_audits": run_qfim_audits(),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    atomic_write_json(ROOT / "runs/08a_exact_f64_audits.json", out)
    print(f"\nDONE 08a in {out['elapsed_sec']}s", flush=True)
