#!/usr/bin/env python3
"""Exact density-matrix channels shared by the noise controls."""
import sys
from pathlib import Path
import numpy as np
import jax
import jax.numpy as jnp

jax.config.update("jax_default_matmul_precision", "highest")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from dru_pqc.circuit import _rx, _ry, _rz
from importlib import import_module

mod = import_module("08c_part23_117")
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
