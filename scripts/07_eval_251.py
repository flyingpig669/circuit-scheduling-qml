#!/usr/bin/env python3
"""Complete comparison of M1_2_5_1 (2u2b->5u5b->1u1b) against R2_5_2_1 (5-2-1) and P2_1_2_5 (1-2-5):
  --mode cpu : Fast CPU-only audit (Fourier spectrum, exact single-x & multi-x QFIM, Theorem 3 noise budget)
  --mode gpu : Full GPU training on all 7 benchmarks (10 seeds) + mackey_glass finite-shot + exact DM noise.
"""
import argparse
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


def _qfim_stats(F: np.ndarray) -> dict:
    F = 0.5 * (F + F.T)
    eigs = np.maximum(np.linalg.eigvalsh(F), 0.0)
    tr = float(eigs.sum())
    p = eigs / tr
    p_nz = p[p > 1e-12]
    eff_rank = float(np.exp(-np.sum(p_nz * np.log(p_nz))))
    desc = np.sort(eigs)[::-1]
    k90 = min(int(np.searchsorted(np.cumsum(desc) / tr, 0.90)), len(desc) - 1)
    kappa_90 = float(desc[0] / max(desc[k90], 1e-12))
    hard_rank = int(np.sum(eigs > 1e-6))
    return {"hard_rank": hard_rank, "trace": round(tr, 2), "eff_rank": round(eff_rank, 2), "kappa_90": round(kappa_90, 2)}


def run_cpu_audit():
    print("=== CPU AUDIT: M1_2_5_1 (2-5-1) vs R2_5_2_1 (5-2-1) vs P2_1_2_5 (1-2-5) ===", flush=True)
    # 1. Exact Theorem 3 noise budget
    for nm, u in [("R2_5_2_1", [5, 2, 1]), ("M1_2_5_1", [2, 5, 1]), ("P2_1_2_5", [1, 2, 5])]:
        D = [sum(u[m:]) for m in range(len(u))]
        c1 = sum(ui * di for ui, di in zip(u, D))
        c2 = sum(ui * di * (di - 1) for ui, di in zip(u, D)) / 2.0
        r50 = sum(ui * (0.5 ** di) for ui, di in zip(u, D))
        print(f"  [Thm3] {nm:10s} D={D} | c1={c1} c2={c2:5.1f} | R_eff(q=0.5)={r50:.4f}", flush=True)

    # 2. Fourier spectrum (n=4, init_scale=0.25, 32 seeds)
    xs = jnp.linspace(0.0, 2.0 * jnp.pi, 128, endpoint=False)[:, None]
    m4 = StandardDRUPQC(4, SCHEDULES_8_8["M1_2_5_1"], "brickwall_cz")
    pwr = np.mean([
        np.abs(np.fft.rfft(np.asarray(m4.readout(m4.init_params(jax.random.PRNGKey(1000 + s), 0.25), xs, "z_mean"))) / 128) ** 2
        for s in range(32)
    ], axis=0)
    ac = pwr[1:]; tot = float(ac.sum()) + 1e-15
    print(
        f"  [Fourier n=4, is=0.25] M1_2_5_1 | E_lo={pwr[1:5].sum()/tot*100:5.1f}% "
        f"E_mid={pwr[5:13].sum()/tot*100:5.1f}% E_hi={pwr[13:].sum()/tot*100:5.1f}% | "
        f"w_mean={float(np.sum(np.arange(1, len(pwr))*ac)/tot):.2f}",
        flush=True,
    )

    # 3. Single-x hard_rank + Multi-x QFIM (n=6, 12 seeds, init=0.25 & 1.0)
    n = 6
    m6 = StandardDRUPQC(n, SCHEDULES_8_8["M1_2_5_1"], "brickwall_cz")
    n_enc = m6.R * n * 2
    x0 = jax.random.uniform(jax.random.PRNGKey(123), (n,), minval=-jnp.pi, maxval=jnp.pi)
    x_probe = jax.random.uniform(jax.random.PRNGKey(777), (8, n), minval=-jnp.pi, maxval=jnp.pi)

    def flat_to_p(th):
        return {"enc_angles": th[:n_enc].reshape(m6.R, n, 2), "var_angles": th[n_enc:].reshape(m6.B, n, 3)}

    @jax.jit
    def single_F(th, xi):
        def psi_ri(t):
            psi = m6.statevector_batch(flat_to_p(t), xi[None, :])[0]
            return jnp.concatenate([jnp.real(psi), jnp.imag(psi)], axis=0)
        psi = m6.statevector_batch(flat_to_p(th), xi[None, :])[0]
        J = jax.jacrev(psi_ri)(th)
        dim = 1 << n
        dpsi = J[:dim, :] + 1j * J[dim:, :]
        ov = jnp.conj(psi) @ dpsi
        return 4.0 * jnp.real(jnp.conj(dpsi).T @ dpsi - jnp.outer(jnp.conj(ov), ov))

    # Single-x hard rank (exact same seed/x0 as 06_verify_theorems.py)
    p0 = m6.init_params(jax.random.PRNGKey(0), init_scale=1.0)
    th0 = jnp.concatenate([p0["enc_angles"].ravel(), p0["var_angles"].ravel()])
    F0 = np.asarray(single_F(th0, x0), dtype=np.float64)
    st0 = _qfim_stats(F0[:n_enc, :n_enc])
    print(f"  [Thm2a Single-x n=6] M1_2_5_1 | ENC hard_rank={st0['hard_rank']} (predicted 42!) | eff_rank={st0['eff_rank']} | k90={st0['kappa_90']}", flush=True)

    # Multi-x QFIM (exact same seeds 3000..3011 & x_probe as 01_mechanism_audit.py)
    @jax.jit
    def avg_F(th):
        return jnp.mean(jax.vmap(lambda xi: single_F(th, xi))(x_probe), axis=0)

    out = {"single_x": st0}
    for iscale in [0.25, 1.0]:
        fr, er, ek, fk = [], [], [], []
        for s in range(12):
            p = m6.init_params(jax.random.PRNGKey(3000 + s), init_scale=iscale)
            th = jnp.concatenate([p["enc_angles"].ravel(), p["var_angles"].ravel()])
            Fm = np.asarray(avg_F(th), dtype=np.float64)
            sf = _qfim_stats(Fm)
            se = _qfim_stats(Fm[:n_enc, :n_enc])
            fr.append(sf["eff_rank"]); fk.append(sf["kappa_90"])
            er.append(se["eff_rank"]); ek.append(se["kappa_90"])
        out[f"qfim_is{iscale}"] = {
            "FULL_r_eff": round(float(np.mean(fr)), 2), "FULL_k90": round(float(np.mean(fk)), 2),
            "ENC_r_eff": round(float(np.mean(er)), 2), "ENC_k90": round(float(np.mean(ek)), 2),
        }
        r = out[f"qfim_is{iscale}"]
        print(f"  [Multi-x QFIM is={iscale}] M1_2_5_1 | FULL r_eff={r['FULL_r_eff']} k90={r['FULL_k90']} | ENC r_eff={r['ENC_r_eff']} k90={r['ENC_k90']}", flush=True)
    (ROOT / "runs" / "07_251_cpu_audit.json").write_text(json.dumps(out, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", default="cpu", choices=["cpu"])
    args = parser.parse_args()
    run_cpu_audit()


if __name__ == "__main__":
    main()
