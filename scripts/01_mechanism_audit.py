#!/usr/bin/env python3
"""Fast, Complete Mechanism Audit on Standard Hardware-Efficient DRU-PQC.

Tests:
  Part A: Exact Fourier Spectrum Support & Prior Energy (n=4, init_scale in {1.0, 0.25}, 32 seeds)
  Part B: Qubit-Count Gradient Scaling (n in {4, 6, 8, 10}, 16 seeds)
          comparing init_scale=1.0 (Haar) vs init_scale=0.25 (trainable small-angle),
          plus in-lightcone qubit-0 gradient u7[q=0] vs mean_q across schedules!
  Part C: Exact Parameter-Space QFIM Spectrum (n=6, 240 params, 12 seeds, jacrev)
          at both init_scale=1.0 and init_scale=0.25 + Meyer-Wallach entanglement Q.
"""
import json
import sys
import time
from pathlib import Path
import numpy as np
import jax
import jax.numpy as jnp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dru_pqc.schedules import SCHEDULES_8_8, format_schedule
from dru_pqc.circuit import StandardDRUPQC

jax.config.update("jax_default_matmul_precision", "highest")

CORE_SCHEDULES = [
    "B0_8_8",
    "B3_4x2",
    "B2_2x4",
    "B1_1x8",
    "P1_1_3_4",
    "P2_1_2_5",
    "R1_4_3_1",
    "R2_5_2_1",
]


def _qfim_stats(F: np.ndarray) -> dict:
    F = 0.5 * (F + F.T)
    eigs = np.maximum(np.linalg.eigvalsh(F), 0.0)
    tr = float(eigs.sum())
    if tr <= 1e-12:
        return {"trace": 0.0, "eff_rank": 0.0, "kappa_90": float("inf")}
    p = eigs / tr
    p_nz = p[p > 1e-12]
    eff_rank = float(np.exp(-np.sum(p_nz * np.log(p_nz))))
    desc = np.sort(eigs)[::-1]
    k90 = min(int(np.searchsorted(np.cumsum(desc) / tr, 0.90)), len(desc) - 1)
    kappa_90 = float(desc[0] / max(desc[k90], 1e-12))
    return {"trace": tr, "eff_rank": eff_rank, "kappa_90": kappa_90}


def meyer_wallach_q(psi_batch: jnp.ndarray, n: int) -> jnp.ndarray:
    bsz = psi_batch.shape[0]
    purity_sum = jnp.zeros((bsz,), dtype=jnp.float32)
    for q in range(n):
        left = 1 << q
        right = 1 << (n - 1 - q)
        t = psi_batch.reshape(bsz, left, 2, right).transpose(0, 2, 1, 3).reshape(bsz, 2, left * right)
        rho = jnp.einsum("bia,bja->bij", t, jnp.conj(t))
        purity_sum = purity_sum + jnp.real(jnp.einsum("bij,bji->b", rho, rho))
    return 2.0 * (1.0 - purity_sum / n)


def part_a_fourier(entangler="brickwall_cz", n_seeds=32):
    print(f"\n=== PART A: Exact Fourier Spectrum Audit (n=4, {entangler}, {n_seeds} seeds) ===", flush=True)
    xs = jnp.linspace(0.0, 2.0 * jnp.pi, 128, endpoint=False)[:, None]
    out = {}
    for init_scale in [1.0, 0.25]:
        res = {}
        print(f"--- init_scale={init_scale} ---", flush=True)
        for name in CORE_SCHEDULES:
            m = StandardDRUPQC(n_qubits=4, schedule=SCHEDULES_8_8[name], entangler=entangler)
            @jax.jit
            def eval_fn(p):
                return m.readout(p, xs, mode="z_mean")
            pwr = np.zeros(65, dtype=np.float64)
            for s in range(n_seeds):
                p = m.init_params(jax.random.PRNGKey(1000 + s), init_scale=init_scale)
                y = np.asarray(eval_fn(p))
                pwr += np.abs(np.fft.rfft(y) / len(y)) ** 2
            pwr /= n_seeds
            ac_pwr = pwr[1:]
            tot_ac = float(ac_pwr.sum()) + 1e-15
            active = np.where(pwr > 1e-12)[0]
            max_w = int(active[-1]) if len(active) else 0
            e_lo = float(pwr[1:5].sum() / tot_ac)
            e_mid = float(pwr[5:13].sum() / tot_ac)
            e_hi = float(pwr[13:].sum() / tot_ac)
            w_mean = float(np.sum(np.arange(1, len(pwr)) * ac_pwr) / tot_ac)
            res[name] = {
                "schedule": format_schedule(SCHEDULES_8_8[name]),
                "max_w": max_w,
                "tot_ac_power": round(tot_ac, 6),
                "E_lo_1_4": round(e_lo, 4),
                "E_mid_5_12": round(e_mid, 4),
                "E_hi_13_32": round(e_hi, 4),
                "w_mean": round(w_mean, 2),
            }
            print(
                f"  {name:10s} | max_w={max_w:2d} tot_ac={tot_ac:.5f} | "
                f"E_lo={e_lo*100:5.1f}% E_mid={e_mid*100:5.1f}% E_hi={e_hi*100:5.1f}% | w_mean={w_mean:5.2f}",
                flush=True,
            )
        out[f"init_{init_scale}"] = res
    return out


def part_b_scaling(entangler="brickwall_cz", readout_mode="z0", init_scale=0.25, n_list=(4, 6, 8, 10), n_seeds=16):
    print(f"\n=== PART B: Scaling ({entangler}, {readout_mode}, init={init_scale}, n={list(n_list)}) ===", flush=True)
    res = {name: {} for name in CORE_SCHEDULES}
    for n in n_list:
        x_batch = jax.random.uniform(jax.random.PRNGKey(42 + n), (16, n), minval=-jnp.pi, maxval=jnp.pi)
        for name in CORE_SCHEDULES:
            m = StandardDRUPQC(n_qubits=n, schedule=SCHEDULES_8_8[name], entangler=entangler)
            @jax.jit
            def grad_fn(p, x):
                return jax.grad(lambda p: jnp.mean(m.readout(p, x, mode=readout_mode)))(p)

            enc_v, var_v, u7_q0_v, u0_q0_v = 0.0, 0.0, 0.0, 0.0
            enc_l = np.zeros(8)
            var_l = np.zeros(8)
            for s in range(n_seeds):
                p = m.init_params(jax.random.PRNGKey(2000 + s), init_scale=init_scale)
                g = jax.device_get(grad_fn(p, x_batch))
                ge = np.asarray(g["enc_angles"], dtype=np.float64)  # (8, n, 2)
                gv = np.asarray(g["var_angles"], dtype=np.float64)  # (8, n, 3)
                enc_v += float(np.mean(ge ** 2))
                var_v += float(np.mean(gv ** 2))
                u7_q0_v += float(np.mean(ge[7, 0, :] ** 2))
                u0_q0_v += float(np.mean(ge[0, 0, :] ** 2))
                enc_l += np.mean(ge ** 2, axis=(1, 2))
                var_l += np.mean(gv ** 2, axis=(1, 2))
            enc_v /= n_seeds; var_v /= n_seeds; u7_q0_v /= n_seeds; u0_q0_v /= n_seeds
            enc_l /= n_seeds; var_l /= n_seeds
            res[name][str(n)] = {
                "enc_rms": round(float(np.sqrt(enc_v)), 5),
                "var_rms": round(float(np.sqrt(var_v)), 5),
                "u7_q0_rms": round(float(np.sqrt(u7_q0_v)), 5),
                "u0_q0_rms": round(float(np.sqrt(u0_q0_v)), 5),
                "enc_var": enc_v, "var_var": var_v, "u7_q0_var": u7_q0_v,
                "enc_layer_rms": [round(float(np.sqrt(x)), 5) for x in enc_l],
                "var_layer_rms": [round(float(np.sqrt(x)), 5) for x in var_l],
            }
    ns = np.array(n_list, dtype=np.float64)
    summary = {}
    for name in CORE_SCHEDULES:
        ev = np.array([res[name][str(n)]["enc_var"] for n in n_list])
        vv = np.array([res[name][str(n)]["var_var"] for n in n_list])
        u7v = np.array([res[name][str(n)]["u7_q0_var"] for n in n_list])
        be = float(-np.polyfit(ns, np.log2(np.maximum(ev, 1e-30)), 1)[0])
        bv = float(-np.polyfit(ns, np.log2(np.maximum(vv, 1e-30)), 1)[0])
        bu7 = float(-np.polyfit(ns, np.log2(np.maximum(u7v, 1e-30)), 1)[0])
        last = res[name][str(n_list[-1])]
        summary[name] = {
            "beta_enc": round(be, 3), "beta_var": round(bv, 3), "beta_u7_q0": round(bu7, 3),
            "n10_enc": last["enc_rms"], "n10_var": last["var_rms"],
            "n10_u7_q0": last["u7_q0_rms"], "n10_u0_q0": last["u0_q0_rms"],
        }
        print(
            f"  {name:10s} | beta(enc/var/u7q0)={be:5.3f}/{bv:5.3f}/{bu7:5.3f} | "
            f"n={n_list[-1]}: enc={last['enc_rms']:.5f} var={last['var_rms']:.5f} u7q0={last['u7_q0_rms']:.5f} u0q0={last['u0_q0_rms']:.5f}",
            flush=True,
        )
    return {"per_n": res, "scaling_summary": summary}


def part_c_qfim(entangler="brickwall_cz", init_scale=0.25, n=6, n_seeds=12):
    print(f"\n=== PART C: Exact QFIM & Entanglement (n={n}, {entangler}, init={init_scale}, {n_seeds} seeds) ===", flush=True)
    x_probe = jax.random.uniform(jax.random.PRNGKey(777), (8, n), minval=-jnp.pi, maxval=jnp.pi)
    out = {}
    for name in CORE_SCHEDULES:
        m = StandardDRUPQC(n_qubits=n, schedule=SCHEDULES_8_8[name], entangler=entangler)
        n_enc = m.R * n * 2

        def flat_to_params(theta):
            return {
                "enc_angles": theta[:n_enc].reshape(m.R, n, 2),
                "var_angles": theta[n_enc:].reshape(m.B, n, 3),
            }

        @jax.jit
        def qfim_and_q(theta):
            def psi_re_im(th, xi):
                psi = m.statevector_batch(flat_to_params(th), xi[None, :])[0]
                return jnp.concatenate([jnp.real(psi), jnp.imag(psi)], axis=0)

            def single_F(xi):
                psi = m.statevector_batch(flat_to_params(theta), xi[None, :])[0]
                J = jax.jacrev(psi_re_im)(theta, xi)
                dim = 1 << n
                dpsi = J[:dim, :] + 1j * J[dim:, :]
                ov = jnp.conj(psi) @ dpsi
                G = jnp.conj(dpsi).T @ dpsi - jnp.outer(jnp.conj(ov), ov)
                return 4.0 * jnp.real(G)

            Fs = jax.vmap(single_F)(x_probe)
            psi_b = m.statevector_batch(flat_to_params(theta), x_probe)
            Q = jnp.mean(meyer_wallach_q(psi_b, n))
            return jnp.mean(Fs, axis=0), Q

        fr, ft, fk, er, et, ek, vr, vt, qs = [], [], [], [], [], [], [], [], []
        for s in range(n_seeds):
            p = m.init_params(jax.random.PRNGKey(3000 + s), init_scale=init_scale)
            th = jnp.concatenate([p["enc_angles"].ravel(), p["var_angles"].ravel()])
            F_mat, Q_val = jax.device_get(qfim_and_q(th))
            F_np = np.asarray(F_mat, dtype=np.float64)
            sf = _qfim_stats(F_np)
            se = _qfim_stats(F_np[:n_enc, :n_enc])
            sv = _qfim_stats(F_np[n_enc:, n_enc:])
            fr.append(sf["eff_rank"]); ft.append(sf["trace"]); fk.append(sf["kappa_90"])
            er.append(se["eff_rank"]); et.append(se["trace"]); ek.append(se["kappa_90"])
            vr.append(sv["eff_rank"]); vt.append(sv["trace"])
            qs.append(float(Q_val))
        out[name] = {
            "FULL_r_eff": round(float(np.mean(fr)), 2), "FULL_tr": round(float(np.mean(ft)), 2), "FULL_k90": round(float(np.mean(fk)), 2),
            "ENC_r_eff":  round(float(np.mean(er)), 2), "ENC_tr":  round(float(np.mean(et)), 2), "ENC_k90":  round(float(np.mean(ek)), 2),
            "VAR_r_eff":  round(float(np.mean(vr)), 2), "VAR_tr":  round(float(np.mean(vt)), 2),
            "MW_Q":       round(float(np.mean(qs)), 4),
        }
        r = out[name]
        print(
            f"  {name:10s} | FULL: r_eff={r['FULL_r_eff']:6.2f} tr={r['FULL_tr']:6.1f} k90={r['FULL_k90']:5.1f} | "
            f"ENC: r_eff={r['ENC_r_eff']:5.2f} tr={r['ENC_tr']:5.1f} k90={r['ENC_k90']:5.1f} | MW_Q={r['MW_Q']:.4f}",
            flush=True,
        )
    return out


def main():
    t0 = time.monotonic()
    print("JAX devices:", jax.devices(), flush=True)
    res = {}
    res["part_a_fourier"] = part_a_fourier("brickwall_cz", n_seeds=32)
    res["part_b_bw_z0_is025"] = part_b_scaling("brickwall_cz", "z0", init_scale=0.25, n_list=(4, 6, 8, 10), n_seeds=16)
    res["part_b_bw_z0_is100"] = part_b_scaling("brickwall_cz", "z0", init_scale=1.00, n_list=(4, 6, 8, 10), n_seeds=16)
    res["part_b_rcnot_z0_is025"] = part_b_scaling("ring_cnot", "z0", init_scale=0.25, n_list=(4, 6, 8, 10), n_seeds=16)
    res["part_c_qfim_bw_is025"] = part_c_qfim("brickwall_cz", init_scale=0.25, n=6, n_seeds=12)
    res["part_c_qfim_bw_is100"] = part_c_qfim("brickwall_cz", init_scale=1.00, n=6, n_seeds=12)
    res["elapsed_sec"] = round(time.monotonic() - t0, 1)

    out_path = ROOT / "runs" / "01_mechanism_audit.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=2) + "\n")
    print(f"\nSAVED {out_path} in {res['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
