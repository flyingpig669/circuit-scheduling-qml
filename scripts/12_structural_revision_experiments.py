#!/usr/bin/env python3
"""Decisive Structural Revision Experiments:
1. True interior-optimum validation-tuned LR sweep (ALL 9 schedules, 10 seeds, 500 ep, LR up to 0.90)
   + symmetric-grid classical MLP & Fourier-feature MLP on Fourier (alpha=0, 1) and regression tasks.
2. Exact float64 n=6 shared-band spectral audit E_hi[13,42] (and n=4 E_hi[13,30]) with median & IQR (32 seeds).
3. Exact float64 QFIM + spectral audit on decoupled u != b schedules & stage-wise Jacobian diagnosis of 2-5-1.
4. 16-seed per-seed paired slope test (Delta beta, 95% CI, exact Wilcoxon p) for joint depth-width scaling n=L=4..12,
   plus B2_2x4 fast Table 3 evaluations (DQC Riccati, Ring-CNOT MG, Init=1.0 Burgers).
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
import optax
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dru_pqc.schedules import SCHEDULES_8_8  # noqa: E402
from dru_pqc.circuit import StandardDRUPQC, _rx, _ry, _rz, _apply_1q_all  # noqa: E402
from dru_pqc.tasks import (  # noqa: E402
    make_fourier_1d,
    make_mackey_glass,
    make_burgers_pde,
    make_cluster_ising,
)

ALL9 = [
    "B0_8_8", "B3_4x2", "B2_2x4", "B1_1x8",
    "P1_1_3_4", "P2_1_2_5", "M1_2_5_1", "R1_4_3_1", "R2_5_2_1",
]

DECOUPLED_4 = {
    "u431_b134": [(4, 1), (3, 3), (1, 4)],
    "u134_b431": [(1, 4), (3, 3), (4, 1)],
    "u521_b125": [(5, 1), (2, 2), (1, 5)],
    "u125_b521": [(1, 5), (2, 2), (5, 1)],
}


def atomic_write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(path)


def summarize(arr) -> dict:
    a = np.asarray(arr, dtype=np.float64)
    q25, q75 = np.quantile(a, [0.25, 0.75])
    return {
        "mean": float(np.mean(a)),
        "std": float(np.std(a)),
        "median": float(np.median(a)),
        "iqr": float(q75 - q25),
        "per_seed": [float(x) for x in a],
    }


def paired_ratio_stats(hero_arr, base_arr, seed=42) -> dict:
    a = np.asarray(hero_arr, dtype=np.float64)
    b = np.asarray(base_arr, dtype=np.float64)
    wins = int(np.sum(a < b))
    _, p_raw = wilcoxon(a - b, alternative="two-sided") if np.any(a != b) else (0.0, 1.0)
    ratios = b / np.maximum(a, 1e-15)
    log_r = np.log(np.maximum(b, 1e-15) / np.maximum(a, 1e-15))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(10000, len(a)))
    boot_med = np.median(ratios[idx], axis=1)
    boot_gmean = np.exp(np.mean(log_r[idx], axis=1))
    return {
        "p_raw": float(p_raw),
        "wins": wins,
        "n": int(len(a)),
        "mean_ratio": float(np.mean(b) / max(np.mean(a), 1e-15)),
        "median_paired_ratio": float(np.median(ratios)),
        "geom_mean_ratio": float(np.exp(np.mean(log_r))),
        "geom_ratio_ci95": [float(np.quantile(boot_gmean, 0.025)), float(np.quantile(boot_gmean, 0.975))],
        "med_ratio_ci95": [float(np.quantile(boot_med, 0.025)), float(np.quantile(boot_med, 0.975))],
    }


# ==============================================================================
# PART 1: Interior-Optimum Validation-Tuned LR Sweep (ALL 9 schedules, 10 seeds)
# ==============================================================================
def train_reg_lrs_vmap_f32(model, x_tr, y_tr, x_ev, y_ev, lrs_list, epochs=250, batch_size=64, n_seeds=5, seed_base=7100):
    x_tr = jnp.asarray(x_tr, dtype=jnp.float32)
    y_tr = jnp.asarray(y_tr, dtype=jnp.float32)
    x_ev = jnp.asarray(x_ev, dtype=jnp.float32)
    y_ev = jnp.asarray(y_ev, dtype=jnp.float32)
    lrs_j = jnp.asarray(lrs_list, dtype=jnp.float32)
    n_tr = len(y_tr)
    bsz = min(batch_size, n_tr)
    n_batches = max(1, n_tr // bsz)
    n_use = n_batches * bsz
    total_steps = max(2, epochs * n_batches)

    def run_for_lr(lr_val):
        lr_sched = optax.cosine_decay_schedule(lr_val, total_steps, alpha=0.05)
        optim = optax.chain(optax.clip_by_global_norm(2.0), optax.adam(lr_sched))

        def train_one(seed_key):
            ik, lk = jax.random.split(seed_key)
            p0 = jax.tree.map(lambda z: z.astype(jnp.float32), model.init_params(ik, init_scale=0.25))
            ost0 = optim.init(p0)

            def ep_fn(carry, ek):
                p, ost = carry
                perm = jax.random.permutation(ek, n_tr)[:n_use].reshape(n_batches, bsz)

                def b_fn(bc, b_idx):
                    pp, oo = bc
                    xb, yb = x_tr[b_idx], y_tr[b_idx]
                    _, g = jax.value_and_grad(lambda pin: jnp.mean((model.readout(pin, xb, mode="z_mean") - yb) ** 2))(pp)
                    upd, oo = optim.update(g, oo, pp)
                    return (optax.apply_updates(pp, upd), oo), None

                (p, ost), _ = jax.lax.scan(b_fn, (p, ost), perm)
                return (p, ost), None

            (fp, _), _ = jax.lax.scan(ep_fn, (p0, ost0), jax.random.split(lk, epochs))
            return jnp.mean((model.readout(fp, x_ev, mode="z_mean") - y_ev) ** 2)

        keys = jax.random.split(jax.random.PRNGKey(seed_base), n_seeds)
        return jax.vmap(train_one)(keys)

    return np.asarray(jax.device_get(jax.jit(jax.vmap(run_for_lr))(lrs_j)), dtype=np.float64)


def run_part1_interior_lr_sweep() -> dict:
    print("\n=== PART 1: Interior-Optimum Validation-Tuned LR Sweep (ALL9, 10 seeds, 500ep) ===", flush=True)
    lrs = [0.005, 0.015, 0.03, 0.06, 0.10, 0.15, 0.25, 0.40, 0.60, 0.90]
    tasks = [
        make_fourier_1d(alpha=0.0),
        make_fourier_1d(alpha=1.0),
        make_mackey_glass(),
        make_burgers_pde(),
    ]
    out = {"lrs": lrs, "tasks": {}, "mlp_symmetric": {}}

    for task in tasks:
        tname = task["name"]
        x_tr_all, y_tr_all = task["x_train"], task["y_train"]
        x_te, y_te = task["x_test"], task["y_test"]
        n_all = len(y_tr_all)
        n_val = max(16, int(0.2 * n_all))
        if tname == "mackey_glass":
            x_tr, y_tr = x_tr_all[:-n_val], y_tr_all[:-n_val]
            x_va, y_va = x_tr_all[-n_val:], y_tr_all[-n_val:]
        else:
            val_mask = (np.arange(n_all) % 5 == 0)
            x_tr, y_tr = x_tr_all[~val_mask], y_tr_all[~val_mask]
            x_va, y_va = x_tr_all[val_mask], y_tr_all[val_mask]

        out["tasks"][tname] = {"schedules": {}, "contrasts_vs_1x8": {}}
        print(f"  Task {tname}:", flush=True)
        for sname in ALL9:
            t0 = time.time()
            model = StandardDRUPQC(n_qubits=6, schedule=SCHEDULES_8_8[sname], entangler="brickwall_cz")
            va_mat = train_reg_lrs_vmap_f32(model, x_tr, y_tr, x_va, y_va, lrs, epochs=250, n_seeds=5, seed_base=7100)
            v_means = np.mean(va_mat, axis=1)
            val_curve = {str(lr): float(vm) for lr, vm in zip(lrs, v_means)}
            best_idx = int(np.argmin(v_means))
            best_lr = lrs[best_idx]
            # Full 10-seed 500-epoch evaluation at validation-selected interior LR
            te500 = train_reg_lrs_vmap_f32(model, x_tr_all, y_tr_all, x_te, y_te, [best_lr], epochs=500, n_seeds=10, seed_base=7200)[0]
            out["tasks"][tname]["schedules"][sname] = {
                "val_curve_250ep": val_curve,
                "val_selected_lr": best_lr,
                "at_grid_ceiling": bool(best_lr == lrs[-1]),
                "test_500ep_10seeds": summarize(te500),
            }
            s500 = out["tasks"][tname]["schedules"][sname]["test_500ep_10seeds"]
            print(
                f"    {sname:9s} ({time.time()-t0:.1f}s): best_lr={best_lr:<5} "
                f"test500={s500['mean']:.3e}+/-{s500['std']:.2e} [med {s500['median']:.3e}]",
                flush=True,
            )

        b1_arr = out["tasks"][tname]["schedules"]["B1_1x8"]["test_500ep_10seeds"]["per_seed"]
        for sname in ALL9:
            if sname == "B1_1x8":
                continue
            s_arr = out["tasks"][tname]["schedules"][sname]["test_500ep_10seeds"]["per_seed"]
            out["tasks"][tname]["contrasts_vs_1x8"][sname] = paired_ratio_stats(s_arr, b1_arr)

    # Symmetric-grid Classical MLP (including missing Fourier alpha=1 plain + Fourier-feature!)
    print("  Classical MLP symmetric LR sweep (<=0.60, 500ep, 10 seeds):", flush=True)
    mlp_lrs = [0.005, 0.015, 0.03, 0.06, 0.10, 0.15, 0.25, 0.40, 0.60]

    def fourier_feats(x, k_max=6):
        ks = np.arange(1, k_max + 1, dtype=np.float32)[None, :]
        ang = x * ks
        return np.concatenate([np.sin(ang), np.cos(ang)], axis=-1).astype(np.float32)

    def run_mlp_spec(label, task, widths, use_ff):
        Xtr = fourier_feats(task["x_train"], 6) if use_ff else task["x_train"]
        Xte = fourier_feats(task["x_test"], 6) if use_ff else task["x_test"]
        Ytr, Yte = task["y_train"], task["y_test"]
        rng = np.random.default_rng(123)
        perm = rng.permutation(len(Xtr))
        n_val = max(16, int(0.15 * len(Xtr)))
        va_idx, sub_idx = perm[:n_val], perm[n_val:]

        def eval_mlp_lr(x_in, y_in, x_out, y_out, lr_val, n_s):
            x_in_j = jnp.asarray(x_in, dtype=jnp.float32)
            y_in_j = jnp.asarray(y_in, dtype=jnp.float32)
            x_out_j = jnp.asarray(x_out, dtype=jnp.float32)
            y_out_j = jnp.asarray(y_out, dtype=jnp.float32)
            opt = optax.adam(lr_val)

            def one_seed(seed_int):
                ks = jax.random.split(jax.random.PRNGKey(seed_int), len(widths) - 1)
                ps = []
                for k, din, dout in zip(ks, widths[:-1], widths[1:]):
                    w = jax.random.normal(k, (din, dout), dtype=jnp.float32) * jnp.sqrt(2.0 / (din + dout))
                    b = jnp.zeros((dout,), dtype=jnp.float32)
                    ps.append((w, b))
                st = opt.init(ps)

                def fwd(p_list, xx):
                    h = xx
                    for w, b in p_list[:-1]:
                        h = jnp.tanh(h @ w + b)
                    wl, bl = p_list[-1]
                    return jnp.squeeze(h @ wl + bl, axis=-1)

                def step(carry, _):
                    p_cur, s_cur = carry
                    _, g = jax.value_and_grad(lambda pp: jnp.mean((fwd(pp, x_in_j) - y_in_j) ** 2))(p_cur)
                    u, s_new = opt.update(g, s_cur, p_cur)
                    return (optax.apply_updates(p_cur, u), s_new), None

                (pf, _), _ = jax.lax.scan(step, (ps, st), None, length=500)
                return jnp.mean((fwd(pf, x_out_j) - y_out_j) ** 2)

            return np.asarray(jax.device_get(jax.jit(jax.vmap(one_seed))(jnp.arange(n_s))), dtype=np.float64)

        val_scores = {str(lr): float(np.mean(eval_mlp_lr(Xtr[sub_idx], Ytr[sub_idx], Xtr[va_idx], Ytr[va_idx], lr, 3))) for lr in mlp_lrs}
        best_lr = float(min(val_scores.items(), key=lambda kv: kv[1])[0])
        te_arr = eval_mlp_lr(Xtr, Ytr, Xte, Yte, best_lr, 10)
        n_p = sum(din * dout + dout for din, dout in zip(widths[:-1], widths[1:]))
        res = summarize(te_arr)
        res["n_params"] = n_p
        res["val_selected_lr"] = best_lr
        res["val_scores"] = val_scores
        print(f"    MLP {label:20s} ({n_p}P): best_lr={best_lr:<5} test={res['mean']:.3e}+/-{res['std']:.2e}", flush=True)
        return res

    for label, task, widths, ff in [
        ("fourier_1d_a0", make_fourier_1d(alpha=0.0), [1, 18, 10, 1], False),
        ("fourier_1d_a0_ff", make_fourier_1d(alpha=0.0), [12, 14, 4, 1], True),
        ("fourier_1d_a1", make_fourier_1d(alpha=1.0), [1, 18, 10, 1], False),
        ("fourier_1d_a1_ff", make_fourier_1d(alpha=1.0), [12, 14, 4, 1], True),
        ("mackey_glass", make_mackey_glass(), [6, 15, 8, 1], False),
        ("burgers_pde", make_burgers_pde(), [2, 17, 10, 1], False),
        ("cluster_ising_svn", make_cluster_ising(), [6, 15, 8, 1], False),
    ]:
        out["mlp_symmetric"][label] = run_mlp_spec(label, task, widths, ff)

    return out


# ==============================================================================
# PART 2: Exact float64 Shared-Band Spectral Energy at BOTH n=4 and n=6 (32 seeds)
# ==============================================================================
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


def run_part2_n6_spectral() -> dict:
    print("\n=== PART 2: Exact float64 Shared-Band Spectral Audit (n=4 [13,30] & n=6 [13,42], 32 seeds) ===", flush=True)
    x_grid = jnp.linspace(0.0, 2.0 * jnp.pi, 256, endpoint=False, dtype=jnp.float64)[:, None]
    all_scheds = {k: SCHEDULES_8_8[k] for k in ALL9}
    all_scheds.update(DECOUPLED_4)

    res = {"n4_band_13_30": {}, "n6_band_13_42": {}, "n6_band_13_30": {}}
    for n, hi_max, key_name in [(4, 30, "n4_band_13_30"), (6, 42, "n6_band_13_42"), (6, 30, "n6_band_13_30")]:
        for sname, sched in all_scheds.items():
            model = StandardDRUPQC(n_qubits=n, schedule=sched, entangler="brickwall_cz")
            vals = []
            for seed in range(32):
                p = model.init_params(jax.random.PRNGKey(200 + seed), init_scale=0.25)
                y = np.asarray(readout_zmean_f64(model, p, x_grid))
                pwr = np.abs(np.fft.rfft(y)) ** 2
                tot = np.sum(pwr[1 : hi_max + 1]) + 1e-30
                vals.append(100.0 * float(np.sum(pwr[13 : hi_max + 1]) / tot))
            res[key_name][sname] = summarize(vals)
        print(f"  {key_name}: 1x8={res[key_name]['B1_1x8']['mean']:.2f}% (med {res[key_name]['B1_1x8']['median']:.2f}%), "
              f"4-4={res[key_name]['B3_4x2']['mean']:.2f}%, 5-2-1={res[key_name]['R2_5_2_1']['mean']:.2f}%, "
              f"u431_b134={res[key_name]['u431_b134']['mean']:.2f}%", flush=True)
    return res


# ==============================================================================
# PART 3: Decoupled QFIM + 2-5-1 Stage-Wise Jacobian Conditioning Diagnosis
# ==============================================================================
def run_part3_decoupled_and_251_qfim() -> dict:
    print("\n=== PART 3: Decoupled u!=b QFIM & 2-5-1 Stage-Wise Jacobian Diagnosis (float64, n=6) ===", flush=True)
    n = 6
    target_scheds = {
        **DECOUPLED_4,
        "M1_2_5_1": SCHEDULES_8_8["M1_2_5_1"],
        "R1_4_3_1": SCHEDULES_8_8["R1_4_3_1"],
        "R2_5_2_1": SCHEDULES_8_8["R2_5_2_1"],
        "P1_1_3_4": SCHEDULES_8_8["P1_1_3_4"],
        "P2_1_2_5": SCHEDULES_8_8["P2_1_2_5"],
        "B3_4x2": SCHEDULES_8_8["B3_4x2"],
        "B1_1x8": SCHEDULES_8_8["B1_1x8"],
    }
    out = {"single_input_qfim": {}, "multi_input_enc_qfim": {}, "stage_block_qfim_trace_and_min_eig": {}}

    for sname, sched in target_scheds.items():
        model = StandardDRUPQC(n_qubits=n, schedule=sched, entangler="brickwall_cz")

        def psi_enc(enc_flat, var_a, x1):
            p = {"enc_angles": enc_flat.reshape(8, n, 2), "var_angles": var_a}
            return statevector_f64(model, p, x1)

        def qfim_one(enc_flat, var_a, x1):
            psi = psi_enc(enc_flat, var_a, x1)
            jr = jax.jacrev(lambda e: jnp.real(psi_enc(e, var_a, x1)))(enc_flat)
            ji = jax.jacrev(lambda e: jnp.imag(psi_enc(e, var_a, x1)))(enc_flat)
            J = jr + 1j * ji
            v = jnp.conj(J.T) @ psi
            F = 4.0 * jnp.real(jnp.conj(J.T) @ J - jnp.outer(v, jnp.conj(v)))
            return 0.5 * (F + F.T)

        qfim_jit = jax.jit(qfim_one)

        # 1. Single-input rank & min nonzero eigenvalue (4 seeds x 4 inputs = 16 evals, eps=1.0)
        ranks, min_nzs = [], []
        stage_diag = []
        for s in range(4):
            p = model.init_params(jax.random.PRNGKey(500 + s), init_scale=1.0)
            ef = p["enc_angles"].astype(jnp.float64).reshape(-1)
            va = p["var_angles"].astype(jnp.float64)
            xs = jax.random.uniform(jax.random.PRNGKey(600 + s), (4, 6), minval=-np.pi, maxval=np.pi, dtype=jnp.float64)
            for xi in range(4):
                F = np.asarray(qfim_jit(ef, va, xs[xi]))
                ev = np.linalg.eigvalsh(F)[::-1]
                nz = ev[ev > 1e-10]
                ranks.append(int(len(nz)))
                min_nzs.append(float(nz[-1]))
                if sname in ("M1_2_5_1", "R1_4_3_1", "R2_5_2_1", "P2_1_2_5"):
                    # Stage-by-stage diagonal blocks of F_enc
                    ptr = 0
                    st_info = []
                    for u_m, _ in sched:
                        dim_m = u_m * n * 2
                        Fm = F[ptr : ptr + dim_m, ptr : ptr + dim_m]
                        evm = np.linalg.eigvalsh(Fm)[::-1]
                        nzm = evm[evm > 1e-10]
                        st_info.append({
                            "u_m": u_m,
                            "block_rank": int(len(nzm)),
                            "block_trace": float(np.sum(nzm)),
                            "block_min_nz": float(nzm[-1]) if len(nzm) else 0.0,
                        })
                        ptr += dim_m
                    stage_diag.append(st_info)

        out["single_input_qfim"][sname] = {
            "unique_ranks": sorted(list(set(ranks))),
            "min_nonzero_eig_mean": float(np.mean(min_nzs)),
            "min_nonzero_eig_median": float(np.median(min_nzs)),
        }
        if stage_diag:
            n_st = len(sched)
            out["stage_block_qfim_trace_and_min_eig"][sname] = [
                {
                    "stage": m + 1,
                    "u_m": sched[m][0],
                    "b_m": sched[m][1],
                    "block_rank_unique": sorted(list(set(d[m]["block_rank"] for d in stage_diag))),
                    "block_trace_mean": float(np.mean([d[m]["block_trace"] for d in stage_diag])),
                    "block_min_nz_median": float(np.median([d[m]["block_min_nz"] for d in stage_diag])),
                }
                for m in range(n_st)
            ]

        # 2. Multi-input ENC QFIM (12 seeds x 16 inputs, eps=0.25 and eps=1.0)
        out["multi_input_enc_qfim"][sname] = {}
        for eps in [0.25, 1.0]:
            reffs, k90s = [], []
            for s in range(12):
                p = model.init_params(jax.random.PRNGKey(900 + s), init_scale=eps)
                ef = p["enc_angles"].astype(jnp.float64).reshape(-1)
                va = p["var_angles"].astype(jnp.float64)
                xs = jax.random.uniform(jax.random.PRNGKey(1000 + s), (16, 6), minval=-np.pi, maxval=np.pi, dtype=jnp.float64)
                F_avg = np.mean([np.asarray(qfim_jit(ef, va, xs[i])) for i in range(16)], axis=0)
                ev = np.maximum(np.linalg.eigvalsh(0.5 * (F_avg + F_avg.T))[::-1], 0.0)
                tr = float(np.sum(ev))
                pnz = ev[ev > 1e-12] / tr
                reffs.append(float(np.exp(-np.sum(pnz * np.log(pnz)))))
                idx90 = min(int(np.searchsorted(np.cumsum(ev) / tr, 0.90)), len(ev) - 1)
                k90s.append(float(ev[0] / max(ev[idx90], 1e-12)))
            out["multi_input_enc_qfim"][sname][f"eps_{eps:.2f}"] = {
                "reff_mean": float(np.mean(reffs)),
                "reff_std": float(np.std(reffs)),
                "k90_mean": float(np.mean(k90s)),
                "k90_std": float(np.std(k90s)),
            }
        print(
            f"  {sname:10s}: rank={out['single_input_qfim'][sname]['unique_ranks']} "
            f"min_nz_med={out['single_input_qfim'][sname]['min_nonzero_eig_median']:.2e} "
            f"k90(0.25)={out['multi_input_enc_qfim'][sname]['eps_0.25']['k90_mean']:.2f} "
            f"k90(1.0)={out['multi_input_enc_qfim'][sname]['eps_1.00']['k90_mean']:.2f}",
            flush=True,
        )
    return out


# ==============================================================================
# PART 4: 16-Seed Per-Seed Paired Slope Test (Joint Scaling) + B2_2x4 Fast Table 3
# ==============================================================================
def run_part4_per_seed_scaling_and_2x4() -> dict:
    print("\n=== PART 4: 16-Seed Per-Seed Paired Scaling Slopes + B2_2x4 Controls ===", flush=True)
    taper_map = {
        4: [(2, 2), (1, 1), (1, 1)],
        6: [(3, 3), (2, 2), (1, 1)],
        8: [(5, 5), (2, 2), (1, 1)],
        10: [(6, 6), (3, 3), (1, 1)],
        12: [(6, 6), (3, 3), (2, 2), (1, 1)],
    }
    taper_m3_12 = [(7, 7), (4, 4), (1, 1)]
    asc_m3_12 = [(1, 1), (4, 4), (7, 7)]

    n_list = [4, 6, 8, 10, 12]
    n_seeds = 16
    per_seed_enc_var = {k: np.zeros((n_seeds, len(n_list))) for k in ["B0_seq", "B1_unif", "B3_half", "P_asc", "R_taper"]}
    per_seed_all_var_m3 = {k: np.zeros((n_seeds, len(n_list))) for k in ["B0_seq", "B1_unif", "B3_half", "P_asc_m3", "R_taper_m3"]}

    for ni, n in enumerate(n_list):
        taper = taper_map[n]
        fams = {
            "B0_seq": [(n, n)],
            "B1_unif": [(1, 1)] * n,
            "B3_half": [(n // 2, n // 2), (n - n // 2, n - n // 2)],
            "P_asc": list(reversed(taper)),
            "R_taper": taper,
        }
        xs = jax.random.uniform(jax.random.PRNGKey(3000 + n), (16, n), minval=-np.pi, maxval=np.pi, dtype=jnp.float32)

        for fname, sched in fams.items():
            model = StandardDRUPQC(n_qubits=n, schedule=sched, entangler="brickwall_cz")

            def batch_grad_fn(seed_k):
                p = jax.tree.map(lambda z: z.astype(jnp.float32), model.init_params(seed_k, init_scale=0.25))
                g_bm = jax.grad(lambda pp: jnp.mean(model.readout(pp, xs, mode="z_mean")))(p)
                enc_v = jnp.mean(g_bm["enc_angles"] ** 2)
                # per-sample gradient variance averaged over 16 inputs
                g_ps = jax.lax.map(lambda x1: jax.grad(lambda pp: model.readout(pp, x1[None, :], mode="z_mean")[0])(p), xs)
                all_sq = jnp.concatenate([g_ps["enc_angles"].reshape(16, -1) ** 2, g_ps["var_angles"].reshape(16, -1) ** 2], axis=-1)
                return enc_v, jnp.mean(all_sq)

            ev_arr, av_arr = jax.device_get(jax.jit(jax.vmap(batch_grad_fn))(jax.random.split(jax.random.PRNGKey(4000 + n), n_seeds)))
            per_seed_enc_var[fname][:, ni] = np.asarray(ev_arr, dtype=np.float64)
            if fname in ("B0_seq", "B1_unif", "B3_half"):
                per_seed_all_var_m3[fname][:, ni] = np.asarray(av_arr, dtype=np.float64)
            elif fname == "P_asc" and n < 12:
                per_seed_all_var_m3["P_asc_m3"][:, ni] = np.asarray(av_arr, dtype=np.float64)
            elif fname == "R_taper" and n < 12:
                per_seed_all_var_m3["R_taper_m3"][:, ni] = np.asarray(av_arr, dtype=np.float64)

        if n == 12:
            for fname, sched in [("P_asc_m3", asc_m3_12), ("R_taper_m3", taper_m3_12)]:
                model = StandardDRUPQC(n_qubits=n, schedule=sched, entangler="brickwall_cz")

                def ps_fn(seed_k):
                    p = jax.tree.map(lambda z: z.astype(jnp.float32), model.init_params(seed_k, init_scale=0.25))
                    g_ps = jax.lax.map(lambda x1: jax.grad(lambda pp: model.readout(pp, x1[None, :], mode="z_mean")[0])(p), xs)
                    all_sq = jnp.concatenate([g_ps["enc_angles"].reshape(16, -1) ** 2, g_ps["var_angles"].reshape(16, -1) ** 2], axis=-1)
                    return jnp.mean(all_sq)

                av_arr = jax.device_get(jax.jit(jax.vmap(ps_fn))(jax.random.split(jax.random.PRNGKey(4000 + n), n_seeds)))
                per_seed_all_var_m3[fname][:, ni] = np.asarray(av_arr, dtype=np.float64)

    ns_np = np.asarray(n_list, dtype=np.float64)
    x_centered = ns_np - np.mean(ns_np)
    denom = float(np.sum(x_centered ** 2))

    def fit_per_seed_betas(var_dict):
        betas = {}
        for k, mat in var_dict.items():
            # Var(g) ~ 2^{-beta * n} => -log2(Var(g)) = c + beta * n
            y = -np.log2(np.maximum(mat, 1e-30))
            b_s = (y @ x_centered) / denom
            betas[k] = b_s
        res_b = {"per_family": {k: summarize(v) for k, v in betas.items()}, "paired_delta_vs_unif": {}}
        b_unif = betas["B1_unif"]
        for k, b_s in betas.items():
            if k == "B1_unif":
                continue
            diff = b_unif - b_s  # positive => uniform decays steeper
            _, p_w = wilcoxon(diff, alternative="two-sided")
            rng = np.random.default_rng(42)
            boot = np.mean(diff[rng.integers(0, len(diff), size=(10000, len(diff)))], axis=1)
            res_b["paired_delta_vs_unif"][k] = {
                "delta_mean": float(np.mean(diff)),
                "delta_std": float(np.std(diff)),
                "ci95": [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))],
                "p_wilcoxon_16seeds": float(p_w),
                "wins_16": int(np.sum(diff > 0)),
            }
            print(
                f"  Delta_beta ({k:10s} vs B1_unif): {np.mean(diff):.3f} +/- {np.std(diff):.3f} "
                f"95%CI=[{np.quantile(boot,0.025):.3f}, {np.quantile(boot,0.975):.3f}] "
                f"p={p_w:.2e} ({int(np.sum(diff>0))}/16)",
                flush=True,
            )
        return res_b

    print("  -- Batch-mean encoding gradient slopes (16 seeds) --", flush=True)
    bm_stats = fit_per_seed_betas(per_seed_enc_var)
    print("  -- Fixed M<=3 per-sample all-param slopes (16 seeds) --", flush=True)
    ps_stats = fit_per_seed_betas(per_seed_all_var_m3)

    # Fast B2_2x4 evaluations on DQC Riccati, Ring-CNOT MG, Init=1.0 Burgers
    sys.path.insert(0, str(ROOT / "scripts"))
    from importlib import import_module
    part23 = import_module("08c_part23_117")
    mg, bg = part23.make_mackey_glass(), part23.make_burgers_pde()
    model_2x4_bw = StandardDRUPQC(n_qubits=6, schedule=SCHEDULES_8_8["B2_2x4"], entangler="brickwall_cz")
    model_2x4_rc = StandardDRUPQC(n_qubits=6, schedule=SCHEDULES_8_8["B2_2x4"], entangler="ring_cnot")

    # DQC Riccati 2x4
    def u_ex(x):
        return 0.45 * jnp.sin(2.0 * jnp.pi * x) + 0.25 * jnp.cos(6.0 * jnp.pi * x) - 0.15 * jnp.sin(10.0 * jnp.pi * x)
    def du_ex(x):
        return (0.45 * 2.0 * jnp.pi * jnp.cos(2.0 * jnp.pi * x)
                - 0.25 * 6.0 * jnp.pi * jnp.sin(6.0 * jnp.pi * x)
                - 0.15 * 10.0 * jnp.pi * jnp.cos(10.0 * jnp.pi * x))
    x_col = jnp.linspace(0.0, 1.0, 64, endpoint=False, dtype=jnp.float32)
    f_col = du_ex(x_col) + 2.0 * (u_ex(x_col) ** 2)
    u0_bc = float(u_ex(0.0))
    x_te = jnp.linspace(0.0, 1.0, 256, endpoint=False, dtype=jnp.float32)
    y_te = u_ex(x_te)

    def u_sc(p, xs_s):
        return model_2x4_bw.readout(p, jnp.array([[2.0 * jnp.pi * xs_s]], dtype=jnp.float32), mode="z_mean")[0]
    du_fn = jax.grad(u_sc, argnums=1)
    def dqc_loss(p):
        uc = jax.vmap(lambda xx: u_sc(p, xx))(x_col)
        duc = jax.vmap(lambda xx: du_fn(p, xx))(x_col)
        return jnp.mean(((duc + 2.0 * (uc ** 2) - f_col) / (2.0 * jnp.pi)) ** 2) + 5.0 * ((u_sc(p, jnp.float32(0.0)) - u0_bc) ** 2)
    def dqc_one(k):
        p = jax.tree.map(lambda z: z.astype(jnp.float32), model_2x4_bw.init_params(k, init_scale=0.25))
        ost = part23.adam_init(p)
        def st(c, _):
            pp, oo = c
            _, g = jax.value_and_grad(dqc_loss)(pp)
            return part23.adam_step(pp, oo, g, 0.02, 400), None
        (fp, _), _ = jax.lax.scan(st, (p, ost), None, length=400)
        return jnp.mean((model_2x4_bw.readout(fp, 2.0 * jnp.pi * x_te[:, None], mode="z_mean") - y_te) ** 2)
    dqc_2x4 = summarize(jax.device_get(jax.jit(jax.vmap(dqc_one))(jax.random.split(jax.random.PRNGKey(7000), 10))))

    def run_p23_reg(mod, task, iscale):
        xtr, ytr = jnp.asarray(task["x_train"], dtype=jnp.float32), jnp.asarray(task["y_train"], dtype=jnp.float32)
        xte, yte = jnp.asarray(task["x_test"], dtype=jnp.float32), jnp.asarray(task["y_test"], dtype=jnp.float32)
        ntr, bsz = len(ytr), 64
        nb = max(1, ntr // bsz)
        nuse = nb * bsz
        tot = 200 * nb
        def tr1(k):
            ik, lk = jax.random.split(k)
            p = jax.tree.map(lambda z: z.astype(jnp.float32), mod.init_params(ik, init_scale=iscale))
            ost = part23.adam_init(p)
            def ep(c, ek):
                pp, oo = c
                perm = jax.random.permutation(ek, ntr)[:nuse].reshape(nb, bsz)
                def bf(bc, idx):
                    p2, o2 = bc
                    _, g = jax.value_and_grad(lambda pin: jnp.mean((mod.readout(pin, xtr[idx], mode="z_mean") - ytr[idx]) ** 2))(p2)
                    return part23.adam_step(p2, o2, g, 0.03, tot), None
                (pp, oo), _ = jax.lax.scan(bf, (pp, oo), perm)
                return (pp, oo), None
            (fp, _), _ = jax.lax.scan(ep, (p, ost), jax.random.split(lk, 200))
            return jnp.mean((mod.readout(fp, xte, mode="z_mean") - yte) ** 2)
        return summarize(jax.device_get(jax.jit(jax.vmap(tr1))(jax.random.split(jax.random.PRNGKey(6000), 10))))

    rc_2x4 = run_p23_reg(model_2x4_rc, mg, 0.25)
    h1_2x4 = run_p23_reg(model_2x4_bw, bg, 1.0)
    print(f"  B2_2x4 fast controls: DQC={dqc_2x4['mean']:.5f} [med {dqc_2x4['median']:.5f}], RC_MG={rc_2x4['mean']:.5f}, Init1_BG={h1_2x4['mean']:.5f}", flush=True)

    return {
        "batch_mean_enc_per_seed_betas": bm_stats,
        "per_sample_m3_all_per_seed_betas": ps_stats,
        "b2_2x4_controls": {
            "dqc_riccati": dqc_2x4,
            "ring_cnot_mg": rc_2x4,
            "init10_burgers": h1_2x4,
        },
    }


def main():
    t0 = time.time()
    out_path = ROOT / "data" / "12_structural_revision_experiments.json"
    out = json.loads(out_path.read_text()) if out_path.exists() else {}
    if "part2_spectral_n4_n6" not in out:
        out["part2_spectral_n4_n6"] = run_part2_n6_spectral()
        atomic_write_json(out_path, out)
    if "part3_decoupled_and_251_qfim" not in out:
        out["part3_decoupled_and_251_qfim"] = run_part3_decoupled_and_251_qfim()
        atomic_write_json(out_path, out)
    jax.config.update("jax_enable_x64", False)
    if "part4_per_seed_scaling_and_2x4" not in out:
        out["part4_per_seed_scaling_and_2x4"] = run_part4_per_seed_scaling_and_2x4()
        atomic_write_json(out_path, out)
    if "part1_interior_lr_sweep" not in out:
        out["part1_interior_lr_sweep"] = run_part1_interior_lr_sweep()
    out["elapsed_sec"] = round(time.time() - t0, 1)
    atomic_write_json(out_path, out)
    print(f"\n[DONE] Saved {out_path} in {out['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
