#!/usr/bin/env python3
"""Targeted Final Revision Controls (09_final_controls.py) on cuda-dev (RTX 6000 Ada):
  - Part 9A: float64 single-input QFIM at true tol=1e-10 (and tol=1e-6 comparison) for ALL9.
  - Part 9B: Uncapped LR sweep ({0.005..0.15} reg, {0.005..0.12} DQC w/ exact Table 3 loss) for ALL8 (incl. P1_1_3_4),
             coupled R1_4_3_1 / P1_1_3_4 in decoupled block (seed_base=9000), and matched-param classical MLP baselines.
  - Part 9C: n=10 seeds true discrete 64-outcome bitstring PSR (S=25, 100) + n=10 seeds exact 64x64 DM composite noise
             for ALL8 (incl. P1_1_3_4), with paired Wilcoxon p-values and affine (alpha, beta) stats.
"""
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
    make_fourier_1d, make_mackey_glass, make_burgers_pde,
    make_cluster_ising, make_breast_cancer_8d, make_hypersphere_8d,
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
# PART 9B: Uncapped LR Sweep (ALL8) + Unified DQC Loss + Coupled {4,3,1} + Classical MLP
# ==============================================================================
def train_reg_vmap(model, x_tr, y_tr, x_ev, y_ev, epochs=200, batch_size=64, lr=0.03, n_seeds=5, seed_base=7000):
    x_tr, y_tr = jnp.asarray(x_tr), jnp.asarray(y_tr)
    x_ev, y_ev = jnp.asarray(x_ev), jnp.asarray(y_ev)
    n_tr = len(y_tr)
    bsz = min(batch_size, n_tr)
    n_batches = max(1, n_tr // bsz)
    n_use = n_batches * bsz
    total_steps = max(2, epochs * n_batches)
    lr_sched = optax.cosine_decay_schedule(lr, total_steps, alpha=0.05)
    optim = optax.chain(optax.clip_by_global_norm(2.0), optax.adam(lr_sched))

    def train_one(seed_key):
        ik, lk = jax.random.split(seed_key)
        p0 = model.init_params(ik, init_scale=0.25)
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
        ev_mse = jnp.mean((model.readout(fp, x_ev, mode="z_mean") - y_ev) ** 2)
        return ev_mse, fp

    keys = jax.random.split(jax.random.PRNGKey(seed_base), n_seeds)
    ev_mses, fps = jax.device_get(jax.jit(jax.vmap(train_one))(keys))
    return ev_mses, fps


def eval_reg_params(model, fps, x_te, y_te):
    x_te, y_te = jnp.asarray(x_te), jnp.asarray(y_te)
    return np.asarray(jax.device_get(jax.jit(jax.vmap(lambda p: jnp.mean((model.readout(p, x_te, mode="z_mean") - y_te) ** 2)))(fps)))


def run_classical_mlp_baselines():
    print("\n=== PART 9B-4: Matched-Parameter Classical Tanh MLP Baselines (10 seeds) ===", flush=True)
    # 6->16->8->1: (6*16+16) + (16*8+8) + (8*1+1) = 112 + 136 + 9 = 257 params (vs 240 PQC)
    # 8->16->10->1: (8*16+16) + (16*10+10) + (10*1+1) = 144 + 170 + 11 = 325 params (vs 320 PQC)
    tasks = [
        make_fourier_1d(alpha=0.0),
        make_mackey_glass(),
        make_burgers_pde(),
        make_cluster_ising(),
        make_breast_cancer_8d(),
        make_hypersphere_8d(),
    ]
    out = {}
    for task in tasks:
        tname = task["name"]
        is_bin = (task["task_type"] == "binary")
        d_in = task["x_train"].shape[1]
        h1, h2 = (16, 8) if d_in <= 6 else (16, 10)
        n_params = (d_in * h1 + h1) + (h1 * h2 + h2) + (h2 * 1 + 1)

        x_tr, y_tr = jnp.asarray(task["x_train"]), jnp.asarray(task["y_train"])
        x_te, y_te = jnp.asarray(task["x_test"]), jnp.asarray(task["y_test"])
        n_tr = len(y_tr)
        bsz = min(64, n_tr)
        n_batches = max(1, n_tr // bsz)
        n_use = n_batches * bsz
        total_steps = 200 * n_batches
        lr_sched = optax.cosine_decay_schedule(0.03, total_steps, alpha=0.05)
        optim = optax.chain(optax.clip_by_global_norm(2.0), optax.adam(lr_sched))

        def mlp_fwd(p, x):
            z = jnp.tanh(x @ p["W1"] + p["b1"])
            z = jnp.tanh(z @ p["W2"] + p["b2"])
            return (z @ p["W3"] + p["b3"]).squeeze(-1)

        def train_one(k):
            k1, k2, k3, lk = jax.random.split(k, 4)
            p0 = {
                "W1": jax.random.normal(k1, (d_in, h1)) * jnp.sqrt(2.0 / (d_in + h1)),
                "b1": jnp.zeros((h1,)),
                "W2": jax.random.normal(k2, (h1, h2)) * jnp.sqrt(2.0 / (h1 + h2)),
                "b2": jnp.zeros((h2,)),
                "W3": jax.random.normal(k3, (h2, 1)) * jnp.sqrt(2.0 / (h2 + 1)),
                "b3": jnp.zeros((1,)),
            }
            ost0 = optim.init(p0)
            def ep_fn(carry, ek):
                pp, oo = carry
                perm = jax.random.permutation(ek, n_tr)[:n_use].reshape(n_batches, bsz)
                def b_fn(bc, idx):
                    p2, o2 = bc
                    xb, yb = x_tr[idx], y_tr[idx]
                    def lfn(pin):
                        out_v = mlp_fwd(pin, xb)
                        if is_bin:
                            return jnp.mean(optax.sigmoid_binary_cross_entropy(out_v, 0.5 * (yb + 1.0)))
                        return jnp.mean((out_v - yb) ** 2)
                    _, g = jax.value_and_grad(lfn)(p2)
                    upd, o2 = optim.update(g, o2, p2)
                    return (optax.apply_updates(p2, upd), o2), None
                (pp, oo), _ = jax.lax.scan(b_fn, (pp, oo), perm)
                return (pp, oo), None
            (fp, _), _ = jax.lax.scan(ep_fn, (p0, ost0), jax.random.split(lk, 200))
            pred = mlp_fwd(fp, x_te)
            if is_bin:
                return jnp.mean(((pred > 0.0).astype(jnp.float32) * 2.0 - 1.0 == y_te).astype(jnp.float32)) * 100.0
            return jnp.mean((pred - y_te) ** 2)

        vals = jax.device_get(jax.jit(jax.vmap(train_one))(jax.random.split(jax.random.PRNGKey(4200), 10)))
        r = summarize_arr(vals)
        r["n_params"] = n_params
        out[tname] = r
        print(f"  MLP ({n_params}P) {tname:18s}: {r['mean']:.5f} +/- {r['std']:.5f}", flush=True)
    return out


def run_part_9b():
    jax.config.update("jax_default_matmul_precision", "highest")
    print("\n=== PART 9B: Uncapped LR Sweep (ALL8) + Exact DQC Loss + Coupled {4,3,1} + MLP ===", flush=True)
    out = {"reg_lr_sweep": {}, "dqc_lr_sweep_exact_loss": {}, "coupled_431_134_seed9000": {}, "classical_mlp": {}}

    # 1. Regression uncapped LR sweep
    lrs = [0.005, 0.015, 0.03, 0.06, 0.10, 0.15]
    for task in [make_fourier_1d(alpha=0.0), make_burgers_pde(), make_mackey_glass()]:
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

        out["reg_lr_sweep"][tname] = {}
        print(f"  Uncapped LR {tname}:", flush=True)
        for sname in ALL8:
            model = StandardDRUPQC(n_qubits=6, schedule=SCHEDULES_8_8[sname], entangler="brickwall_cz")
            lr_res = {}
            best_lr, best_val, best_te_arr = None, 1e9, None
            for lr in lrs:
                va_mses, fps = train_reg_vmap(model, x_tr, y_tr, x_va, y_va, epochs=200, lr=lr, n_seeds=5, seed_base=7100)
                te_mses = eval_reg_params(model, fps, x_te, y_te)
                lr_res[f"lr_{lr}"] = {"val": summarize_arr(va_mses), "test": summarize_arr(te_mses)}
                if float(np.mean(va_mses)) < best_val:
                    best_val = float(np.mean(va_mses))
                    best_lr = lr
                    best_te_arr = te_mses
            te500_best, _ = train_reg_vmap(model, x_tr_all, y_tr_all, x_te, y_te, epochs=500, lr=best_lr, n_seeds=5, seed_base=7200)
            out["reg_lr_sweep"][tname][sname] = {
                "lr_sweep": lr_res,
                "val_selected_lr": best_lr,
                "val_selected_test_200ep": summarize_arr(best_te_arr),
                "ext500_best_lr_test": summarize_arr(te500_best),
            }
            print(f"    {sname:9s}: best_lr={best_lr:<5} 200ep={np.mean(best_te_arr):.5f} 500ep={np.mean(te500_best):.5f}", flush=True)

    # 2. DQC Riccati uncapped LR sweep with EXACT Table 3 loss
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

    print("  Uncapped DQC Riccati (EXACT Table 3 loss):", flush=True)
    for sname in ALL8:
        model = StandardDRUPQC(n_qubits=6, schedule=SCHEDULES_8_8[sname], entangler="brickwall_cz")
        def run_dqc(lr_val, steps):
            lr_sched = optax.cosine_decay_schedule(lr_val, steps, alpha=0.05)
            optim = optax.chain(optax.clip_by_global_norm(2.0), optax.adam(lr_sched))
            def u_scalar(p, x_s):
                return model.readout(p, jnp.array([[2.0 * jnp.pi * x_s]]), mode="z_mean")[0]
            du_dx_fn = jax.grad(u_scalar, argnums=1)
            def loss_fn(p):
                u_c = jax.vmap(lambda xx: u_scalar(p, xx))(x_col)
                du_c = jax.vmap(lambda xx: du_dx_fn(p, xx))(x_col)
                res = (du_c + 2.0 * (u_c ** 2) - f_col) / (2.0 * jnp.pi)
                bc = u_scalar(p, 0.0) - u0_bc
                return jnp.mean(res ** 2) + 5.0 * (bc ** 2)
            def train_one(k):
                p0 = model.init_params(k, init_scale=0.25)
                ost0 = optim.init(p0)
                def step(c, _):
                    pp, oo = c
                    l, g = jax.value_and_grad(loss_fn)(pp)
                    u, oo = optim.update(g, oo, pp)
                    return (optax.apply_updates(pp, u), oo), l
                (fp, _), ls = jax.lax.scan(step, (p0, ost0), None, length=steps)
                pred = model.readout(fp, 2.0 * jnp.pi * x_te[:, None], mode="z_mean")
                return jnp.mean((pred - y_te) ** 2), ls[-1]
            return jax.device_get(jax.jit(jax.vmap(train_one))(jax.random.split(jax.random.PRNGKey(7300), 5)))

        lr_dqc = {}
        best_lr, best_res, best_arr = None, 1e9, None
        for lr in [0.005, 0.01, 0.02, 0.04, 0.08, 0.12]:
            mses, rls = run_dqc(lr, 400)
            lr_dqc[f"lr_{lr}"] = {"test_mse": summarize_arr(mses), "phys_res": summarize_arr(rls)}
            if float(np.mean(rls)) < best_res:
                best_res = float(np.mean(rls))
                best_lr = lr
                best_arr = mses
        mses_1000, _ = run_dqc(best_lr, 1000)
        out["dqc_lr_sweep_exact_loss"][sname] = {
            "lr_sweep": lr_dqc,
            "res_selected_lr": best_lr,
            "res_selected_test_400steps": summarize_arr(best_arr),
            "ext1000_best_lr_test": summarize_arr(mses_1000),
        }
        print(f"    DQC {sname:9s}: best_lr={best_lr:<5} 400st={np.mean(best_arr):.5f} 1000st={np.mean(mses_1000):.6f}", flush=True)

    # 3. Coupled R1_4_3_1 and P1_1_3_4 on seed_base=9000 (10 seeds)
    for task in [make_mackey_glass(), make_burgers_pde()]:
        tname = task["name"]
        out["coupled_431_134_seed9000"][tname] = {}
        for sname in ["R1_4_3_1", "P1_1_3_4"]:
            model = StandardDRUPQC(n_qubits=6, schedule=SCHEDULES_8_8[sname], entangler="brickwall_cz")
            mses, _ = train_reg_vmap(model, task["x_train"], task["y_train"], task["x_test"], task["y_test"],
                                     epochs=200, lr=0.03, n_seeds=10, seed_base=9000)
            out["coupled_431_134_seed9000"][tname][sname] = summarize_arr(mses)
            print(f"  Coupled9000 {tname:12s} {sname:9s}: {np.mean(mses):.5f} +/- {np.std(mses):.5f}", flush=True)

    # 4. Classical MLP baselines
    out["classical_mlp"] = run_classical_mlp_baselines()
    return out


# ==============================================================================
# PART 9C: n=10 Seeds True Discrete Bitstring PSR & Exact 64x64 DM Composite Noise (ALL8)
# ==============================================================================
def run_part_9c_psr():
    print("\n=== PART 9C-1: n=10 Seeds True Discrete 64-Outcome PSR (ALL8, S=25, 100) ===", flush=True)
    n_qubits = 6
    dim = 1 << n_qubits
    idx = jnp.arange(dim, dtype=jnp.int32)
    z_mean_per_bitstring = jnp.mean(
        jnp.stack([jnp.where(((idx >> (n_qubits - 1 - q)) & 1) == 0, 1.0, -1.0) for q in range(n_qubits)], axis=0),
        axis=0,
    ).astype(jnp.float32)

    def sample_zmean_from_probs(key, probs, shots: int):
        logp = jnp.log(jnp.maximum(probs, 1e-12))
        bits = jax.random.categorical(key, logp[None, :, :], axis=-1, shape=(shots, probs.shape[0]))
        return jnp.mean(z_mean_per_bitstring[bits], axis=0)

    out = {"results": {}, "paired_wilcoxon_S25": {}}
    for task in [make_mackey_glass(), make_burgers_pde()]:
        tname = task["name"]
        out["results"][tname] = {}
        x_tr, y_tr = jnp.asarray(task["x_train"]), jnp.asarray(task["y_train"])
        x_te, y_te = jnp.asarray(task["x_test"]), jnp.asarray(task["y_test"])
        n_tr = len(y_tr)
        bsz = 64
        n_batches = max(1, n_tr // bsz)
        n_use = n_batches * bsz
        epochs = 200
        total_steps = epochs * n_batches

        for sname in ALL8:
            t_s = time.time()
            model = StandardDRUPQC(n_qubits=n_qubits, schedule=SCHEDULES_8_8[sname], entangler="brickwall_cz")
            lr_sched = optax.cosine_decay_schedule(0.03, total_steps, alpha=0.05)
            optim = optax.chain(optax.clip_by_global_norm(2.0), optax.adam(lr_sched))
            n_enc, n_tot = 96, 240
            eye_shift = jnp.eye(n_tot, dtype=jnp.float32) * (0.5 * jnp.pi)

            def probs_fn(flat, xb):
                p = {"enc_angles": flat[:n_enc].reshape(8, n_qubits, 2),
                     "var_angles": flat[n_enc:].reshape(8, n_qubits, 3)}
                return jnp.abs(model.statevector_batch(p, xb)) ** 2

            out["results"][tname][sname] = {}
            for shots in [25, 100]:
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
                            kf, kp, _ = jax.random.split(bk, 3)
                            pr0 = probs_fn(f_cur, xb)
                            y_hat_s = sample_zmean_from_probs(kf, pr0, shots)
                            resid = y_hat_s - yb
                            idx_chunks = jnp.arange(n_tot).reshape(12, 20)
                            k_chunks = jax.random.split(kp, 12)
                            def chunk_psr(_, ch_item):
                                c_idx, ck = ch_item
                                ck_p, ck_m = jax.random.split(ck)
                                kps = jax.random.split(ck_p, 20)
                                kms = jax.random.split(ck_m, 20)
                                shifts = eye_shift[c_idx]
                                def one_param(sh, k1, k2):
                                    yp = sample_zmean_from_probs(k1, probs_fn(f_cur + sh, xb), shots)
                                    ym = sample_zmean_from_probs(k2, probs_fn(f_cur - sh, xb), shots)
                                    return jnp.mean(2.0 * resid * 0.5 * (yp - ym))
                                return None, jax.vmap(one_param)(shifts, kps, kms)
                            _, g_chunks = jax.lax.scan(chunk_psr, None, (idx_chunks, k_chunks))
                            upd, o_cur = optim.update(g_chunks.reshape(n_tot), o_cur, f_cur)
                            return (optax.apply_updates(f_cur, upd), o_cur), None
                        (fl, ost), _ = jax.lax.scan(batch_fn, (fl, ost), (perm, bks))
                        return (fl, ost), None
                    (fl_fin, _), _ = jax.lax.scan(ep_fn, (flat0, ost0), jax.random.split(lk, epochs))
                    pr_te = probs_fn(fl_fin, x_te)
                    return jnp.mean((pr_te @ z_mean_per_bitstring - y_te) ** 2)

                mses = jax.device_get(jax.jit(jax.vmap(train_one))(jax.random.split(jax.random.PRNGKey(8000), 10)))
                out["results"][tname][sname][f"S{shots}"] = summarize_arr(mses)
            print(f"  PSR10 {tname:12s} {sname:9s} ({time.time()-t_s:.1f}s): S25={out['results'][tname][sname]['S25']['mean']:.5f}+/-{out['results'][tname][sname]['S25']['std']:.5f} S100={out['results'][tname][sname]['S100']['mean']:.5f}", flush=True)

        # Paired Wilcoxon at S=25
        out["paired_wilcoxon_S25"][tname] = {}
        for hero in ["B3_4x2", "R1_4_3_1", "R2_5_2_1"]:
            for base in ["B1_1x8", "P2_1_2_5", "P1_1_3_4"]:
                out["paired_wilcoxon_S25"][tname][f"{hero}_vs_{base}"] = paired_wilcoxon(
                    out["results"][tname][hero]["S25"]["per_seed"],
                    out["results"][tname][base]["S25"]["per_seed"],
                )
    return out


def run_part_9c_dm():
    print("\n=== PART 9C-2: n=10 Seeds Exact 64x64 DM Composite Noise (ALL8, 120 ep) ===", flush=True)
    # Import fast DM forward from 08c_fast_dm_117
    sys.path.insert(0, str(ROOT / "scripts"))
    from importlib import import_module
    fast = import_module("08c_fast_dm_117")
    dm_forward_fast = fast.dm_forward_fast

    out = {"results": {}, "paired_wilcoxon_affine": {}}
    for task in [make_mackey_glass(), make_cluster_ising()]:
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
            for base in ["B1_1x8", "P2_1_2_5", "P1_1_3_4", "B0_8_8"]:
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

    out["part_9b_tuning_and_mlp"] = run_part_9b()
    atomic_write_json(out_path, out)

    out["part_9c_psr_10seeds"] = run_part_9c_psr()
    atomic_write_json(out_path, out)

    out["part_9c_dm_composite_10seeds"] = run_part_9c_dm()
    out["elapsed_sec"] = round(time.time() - t0, 1)
    atomic_write_json(out_path, out)
    print(f"\nALL 09_final_controls COMPLETED in {out['elapsed_sec']}s!", flush=True)


if __name__ == "__main__":
    main()
