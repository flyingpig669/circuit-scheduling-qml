#!/usr/bin/env python3
"""Revision Suite 08b: Hyperparameter Tuning + Extended Epochs, Repeated K-Fold CV,
Decoupled (u != b) & Parameter-Free/Trainable-Scale Fourier Encodings, and Fixed-M3 Scaling."""
import json
import sys
import time
from pathlib import Path
import numpy as np
import jax
import jax.numpy as jnp
import optax
from sklearn.datasets import load_breast_cancer
from sklearn.decomposition import PCA
from sklearn.model_selection import RepeatedStratifiedKFold, RepeatedKFold
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dru_pqc.schedules import SCHEDULES_8_8
from dru_pqc.circuit import StandardDRUPQC, _rx, _ry, _rz, _apply_1q_all
from dru_pqc.tasks import make_fourier_1d, make_mackey_glass, make_burgers_pde, make_cluster_ising

jax.config.update("jax_default_matmul_precision", "highest")

CORE7 = ["B0_8_8", "B3_4x2", "B1_1x8", "P2_1_2_5", "M1_2_5_1", "R1_4_3_1", "R2_5_2_1"]
ALL8  = ["B0_8_8", "B3_4x2", "B1_1x8", "P1_1_3_4", "P2_1_2_5", "M1_2_5_1", "R1_4_3_1", "R2_5_2_1"]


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


def train_reg_vmap(model, x_tr, y_tr, x_ev, y_ev, epochs=200, batch_size=64, lr=0.03, n_seeds=5, seed_base=7000, init_scale=0.25):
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
        init_k, loop_k = jax.random.split(seed_key)
        params = model.init_params(init_k, init_scale=init_scale)
        opt_state = optim.init(params)

        def epoch_fn(carry, ep_key):
            p, ost = carry
            perm = jax.random.permutation(ep_key, n_tr)[:n_use].reshape(n_batches, bsz)
            def batch_fn(bc, b_idx):
                pp, oo = bc
                xb, yb = x_tr[b_idx], y_tr[b_idx]
                def lfn(p_in):
                    pred = model.readout(p_in, xb, mode="z_mean")
                    return jnp.mean((pred - yb) ** 2)
                loss, grad = jax.value_and_grad(lfn)(pp)
                upd, oo = optim.update(grad, oo, pp)
                pp = optax.apply_updates(pp, upd)
                return (pp, oo), loss
            (p, ost), losses = jax.lax.scan(batch_fn, (p, ost), perm)
            return (p, ost), jnp.mean(losses)

        ep_keys = jax.random.split(loop_k, epochs)
        (fp, _), _ = jax.lax.scan(epoch_fn, (params, opt_state), ep_keys)
        pred_ev = model.readout(fp, x_ev, mode="z_mean")
        ev_mse = jnp.mean((pred_ev - y_ev) ** 2)
        pred_tr = model.readout(fp, x_tr, mode="z_mean")
        tr_mse = jnp.mean((pred_tr - y_tr) ** 2)
        return ev_mse, tr_mse, fp

    keys = jax.random.split(jax.random.PRNGKey(seed_base), n_seeds)
    ev_mses, tr_mses, fps = jax.device_get(jax.jit(jax.vmap(train_one))(keys))
    return ev_mses, tr_mses, fps


def eval_reg_params(model, fps, x_te, y_te):
    x_te, y_te = jnp.asarray(x_te), jnp.asarray(y_te)
    def one_ev(p):
        pred = model.readout(p, x_te, mode="z_mean")
        return jnp.mean((pred - y_te) ** 2)
    return np.asarray(jax.device_get(jax.jit(jax.vmap(one_ev))(fps)))


def run_hyperparam_sensitivity():
    print("\n=== PART B: Per-Schedule Val-Selected LR Sweep + 500-Epoch Convergence ===", flush=True)
    tasks = [make_fourier_1d(alpha=0.0), make_burgers_pde(), make_mackey_glass()]
    lrs = [0.005, 0.015, 0.03, 0.06]
    out = {}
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
            idx = np.arange(n_all)
            val_mask = (idx % 5 == 0)
            x_tr, y_tr = x_tr_all[~val_mask], y_tr_all[~val_mask]
            x_va, y_va = x_tr_all[val_mask], y_tr_all[val_mask]

        out[tname] = {}
        print(f"  Task {tname} (train={len(y_tr)}, val={len(y_va)}, test={len(y_te)}):", flush=True)
        for sname in CORE7:
            model = StandardDRUPQC(n_qubits=6, schedule=SCHEDULES_8_8[sname], entangler="brickwall_cz")
            lr_res = {}
            best_lr, best_val, best_te_arr = None, 1e9, None
            for lr in lrs:
                va_mses, _, fps = train_reg_vmap(model, x_tr, y_tr, x_va, y_va, epochs=200, lr=lr, n_seeds=5, seed_base=7100)
                te_mses = eval_reg_params(model, fps, x_te, y_te)
                lr_res[f"lr_{lr}"] = {"val": summarize_arr(va_mses), "test": summarize_arr(te_mses)}
                if float(np.mean(va_mses)) < best_val:
                    best_val = float(np.mean(va_mses))
                    best_lr = lr
                    best_te_arr = te_mses
            te500_best, _, _ = train_reg_vmap(model, x_tr_all, y_tr_all, x_te, y_te, epochs=500, lr=best_lr, n_seeds=5, seed_base=7200)
            te500_03, _, _ = train_reg_vmap(model, x_tr_all, y_tr_all, x_te, y_te, epochs=500, lr=0.03, n_seeds=5, seed_base=7200)
            out[tname][sname] = {
                "lr_sweep": lr_res,
                "val_selected_lr": best_lr,
                "val_selected_test_200ep": summarize_arr(best_te_arr),
                "ext500_best_lr_test": summarize_arr(te500_best),
                "ext500_lr003_test": summarize_arr(te500_03),
            }
            print(f"    {sname:9s}: best_lr={best_lr:<5} val_sel_te={np.mean(best_te_arr):.5f} | 500ep(best)={np.mean(te500_best):.5f} 500ep(0.03)={np.mean(te500_03):.5f}", flush=True)

    print("  Task dqc_riccati (lr in {0.005, 0.01, 0.02, 0.04} @ 400ep + 1000ep):", flush=True)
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

    out["dqc_riccati"] = {}
    for sname in CORE7:
        model = StandardDRUPQC(n_qubits=6, schedule=SCHEDULES_8_8[sname], entangler="brickwall_cz")
        def run_dqc(lr_val, ep_cnt):
            lr_sched = optax.cosine_decay_schedule(lr_val, ep_cnt, alpha=0.05)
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
                    return (optax.apply_updates(pp, u), oo), l
                (fp, _), ls = jax.lax.scan(step, (p, ost), None, length=ep_cnt)
                pred = model.readout(fp, 2.0 * jnp.pi * x_te[:, None], mode="z_mean")
                return jnp.mean((pred - y_te) ** 2), ls[-1]
            keys = jax.random.split(jax.random.PRNGKey(7300), 5)
            return jax.device_get(jax.jit(jax.vmap(train_one))(keys))

        lr_dqc = {}
        best_lr, best_res, best_mse_arr = None, 1e9, None
        for lr in [0.005, 0.01, 0.02, 0.04]:
            mses, rls = run_dqc(lr, 400)
            lr_dqc[f"lr_{lr}"] = {"test_mse": summarize_arr(mses), "phys_res": summarize_arr(rls)}
            if float(np.mean(rls)) < best_res:
                best_res = float(np.mean(rls))
                best_lr = lr
                best_mse_arr = mses
        mses_1000, _ = run_dqc(best_lr, 1000)
        out["dqc_riccati"][sname] = {
            "lr_sweep": lr_dqc,
            "res_selected_lr": best_lr,
            "res_selected_test_400ep": summarize_arr(best_mse_arr),
            "ext1000_best_lr_test": summarize_arr(mses_1000),
        }
        print(f"    {sname:9s}: best_lr={best_lr:<5} 400ep={np.mean(best_mse_arr):.5f} | 1000ep={np.mean(mses_1000):.5f}", flush=True)
    return out


def run_repeated_kfold_cv():
    print("\n=== PART C: Repeated 2x5-Fold CV on Breast Cancer & Cluster-Ising ===", flush=True)
    out = {"breast_cancer_2x5cv": {}, "cluster_ising_2x5cv": {}}

    bc = load_breast_cancer()
    X_bc, y_bc = bc.data, bc.target
    rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=42)
    bc_folds = []
    for tr_idx, te_idx in rskf.split(X_bc, y_bc):
        sc = StandardScaler().fit(X_bc[tr_idx])
        pca = PCA(n_components=8, random_state=42).fit(sc.transform(X_bc[tr_idx]))
        xtr = np.pi * np.tanh(pca.transform(sc.transform(X_bc[tr_idx])) / 3.0)
        xte = np.pi * np.tanh(pca.transform(sc.transform(X_bc[te_idx])) / 3.0)
        ytr = np.where(y_bc[tr_idx] == 1, 1.0, -1.0).astype(np.float32)
        yte = np.where(y_bc[te_idx] == 1, 1.0, -1.0).astype(np.float32)
        bc_folds.append((xtr.astype(np.float32), ytr, xte.astype(np.float32), yte))

    # Stack/pad folds or compile once per schedule with data passed as arguments (10x faster!)
    for sname in ALL8:
        model = StandardDRUPQC(n_qubits=8, schedule=SCHEDULES_8_8[sname], entangler="brickwall_cz")
        bsz = 64
        n_tr_min = min(len(f[1]) for f in bc_folds)
        n_batches = max(1, n_tr_min // bsz)
        n_use = n_batches * bsz
        lr_sched = optax.cosine_decay_schedule(0.03, 200 * n_batches, alpha=0.05)
        optim = optax.chain(optax.clip_by_global_norm(2.0), optax.adam(lr_sched))

        @jax.jit
        def train_bc_fold(k, xtr_j, ytr_j, xte_j, yte_j):
            ik, lk = jax.random.split(k)
            p = model.init_params(ik, init_scale=0.25)
            ost = optim.init(p)
            def ep_fn(c, ek):
                pp, oo = c
                perm = jax.random.permutation(ek, xtr_j.shape[0])[:n_use].reshape(n_batches, bsz)
                def b_fn(bc_c, idx):
                    p2, o2 = bc_c
                    xb, yb = xtr_j[idx], ytr_j[idx]
                    def lf(pin):
                        logits = 4.0 * model.readout(pin, xb, mode="z_mean")
                        targ = 0.5 * (yb + 1.0)
                        return jnp.mean(optax.sigmoid_binary_cross_entropy(logits, targ))
                    l, g = jax.value_and_grad(lf)(p2)
                    u, o2 = optim.update(g, o2, p2)
                    return (optax.apply_updates(p2, u), o2), l
                (pp, oo), _ = jax.lax.scan(b_fn, (pp, oo), perm)
                return (pp, oo), None
            (fp, _), _ = jax.lax.scan(ep_fn, (p, ost), jax.random.split(lk, 200))
            preds = jnp.where(model.readout(fp, xte_j, mode="z_mean") >= 0.0, 1.0, -1.0)
            return jnp.mean(preds == yte_j) * 100.0

        fold_accs = []
        for f_i, (xtr, ytr, xte, yte) in enumerate(bc_folds):
            # Pad to fixed shapes (456, 114) via slicing/mask? Easier: trim train to n_tr_min=455 and eval directly
            acc = float(jax.device_get(train_bc_fold(
                jax.random.PRNGKey(8000 + f_i),
                jnp.asarray(xtr[:n_tr_min]), jnp.asarray(ytr[:n_tr_min]),
                jnp.asarray(xte), jnp.asarray(yte),
            )))
            fold_accs.append(acc)
        r = summarize_arr(fold_accs)
        out["breast_cancer_2x5cv"][sname] = r
        print(f"  BC 2x5CV {sname:9s}: {r['mean']:.2f} +/- {r['std']:.2f}% (med {r['median']:.2f}%)", flush=True)

    ci = make_cluster_ising()
    X_ci = np.concatenate([ci["x_train"], ci["x_test"]], axis=0)
    y_ci = np.concatenate([ci["y_train"], ci["y_test"]], axis=0)
    rkf = RepeatedKFold(n_splits=5, n_repeats=2, random_state=42)
    ci_folds = [(X_ci[tr], y_ci[tr], X_ci[te], y_ci[te]) for tr, te in rkf.split(X_ci)]
    # All 10 folds have EXACT same sizes (384 train, 96 test) -> vmap all 10 folds in ONE call!
    Xtr_all = jnp.asarray(np.stack([f[0] for f in ci_folds], axis=0))
    Ytr_all = jnp.asarray(np.stack([f[1] for f in ci_folds], axis=0))
    Xte_all = jnp.asarray(np.stack([f[2] for f in ci_folds], axis=0))
    Yte_all = jnp.asarray(np.stack([f[3] for f in ci_folds], axis=0))
    for sname in ALL8:
        model = StandardDRUPQC(n_qubits=6, schedule=SCHEDULES_8_8[sname], entangler="brickwall_cz")
        bsz = 64
        n_batches = 384 // bsz  # 6
        lr_sched = optax.cosine_decay_schedule(0.03, 200 * n_batches, alpha=0.05)
        optim = optax.chain(optax.clip_by_global_norm(2.0), optax.adam(lr_sched))

        def train_ci_fold(k, xtr_j, ytr_j, xte_j, yte_j):
            ik, lk = jax.random.split(k)
            p = model.init_params(ik, init_scale=0.25)
            ost = optim.init(p)
            def ep_fn(c, ek):
                pp, oo = c
                perm = jax.random.permutation(ek, 384).reshape(n_batches, bsz)
                def b_fn(bc_c, idx):
                    p2, o2 = bc_c
                    xb, yb = xtr_j[idx], ytr_j[idx]
                    _, g = jax.value_and_grad(lambda pin: jnp.mean((model.readout(pin, xb, mode="z_mean") - yb) ** 2))(p2)
                    u, o2 = optim.update(g, o2, p2)
                    return (optax.apply_updates(p2, u), o2), None
                (pp, oo), _ = jax.lax.scan(b_fn, (pp, oo), perm)
                return (pp, oo), None
            (fp, _), _ = jax.lax.scan(ep_fn, (p, ost), jax.random.split(lk, 200))
            return jnp.mean((model.readout(fp, xte_j, mode="z_mean") - yte_j) ** 2)

        keys = jax.random.split(jax.random.PRNGKey(8500), 10)
        fold_mses = jax.device_get(jax.jit(jax.vmap(train_ci_fold))(keys, Xtr_all, Ytr_all, Xte_all, Yte_all))
        r = summarize_arr(fold_mses)
        out["cluster_ising_2x5cv"][sname] = r
        print(f"  CI 2x5CV {sname:9s}: {r['mean']:.5f} +/- {r['std']:.5f} (med {r['median']:.5f})", flush=True)
    return out


class FlexibleEncDRUPQC(StandardDRUPQC):
    def __init__(self, n_qubits, schedule, entangler="brickwall_cz", enc_mode="param_free_rx"):
        super().__init__(n_qubits=n_qubits, schedule=schedule, entangler=entangler)
        self.enc_mode = enc_mode

    def init_params(self, key, init_scale=0.25):
        p = super().init_params(key, init_scale=init_scale)
        if self.enc_mode == "param_free_rx":
            return {"var_angles": p["var_angles"]}
        elif self.enc_mode == "trainable_scale_rx":
            return {"enc_scales": jnp.ones((self.R, self.n_qubits), dtype=jnp.float32),
                    "var_angles": p["var_angles"]}
        return p

    def statevector_batch(self, params, x):
        x_q = self._tile_input(x)
        bsz = x_q.shape[0]
        n = self.n_qubits
        state = jnp.zeros((bsz, 1 << n), dtype=jnp.complex64).at[:, 0].set(1.0 + 0.0j)
        var_a = params["var_angles"]
        u_ptr, b_ptr = 0, 0
        for u_cnt, b_cnt in self.schedule:
            for _ in range(u_cnt):
                if self.enc_mode == "param_free_rx":
                    g = _rx(x_q)
                else:
                    g = _rx(params["enc_scales"][u_ptr][None, :] * x_q)
                state = _apply_1q_all(state, g)
                u_ptr += 1
            for _ in range(b_cnt):
                if self.entangler in ("brickwall_cz", "ring_cz"):
                    state = state * self.cz_phases[b_ptr][None, :]
                else:
                    state = state[:, self.cnot_perms[b_ptr]]
                gx = _rx(var_a[b_ptr, :, 0])
                gy = _ry(var_a[b_ptr, :, 1])
                gz = _rz(var_a[b_ptr, :, 2])
                g = jnp.matmul(gz, jnp.matmul(gy, gx))[None, :, :, :]
                g = jnp.broadcast_to(g, (bsz, n, 2, 2))
                state = _apply_1q_all(state, g)
                b_ptr += 1
        return state


def run_decoupled_and_encoding_ablations():
    print("\n=== PART D1: Decoupled (u != b) & Asymmetric 2-Stage Ablation (10 seeds) ===", flush=True)
    decoupled_scheds = {
        "B3_4x2":         [(4, 4), (4, 4)],
        "A1_6_2":         [(6, 6), (2, 2)],
        "A2_2_6":         [(2, 2), (6, 6)],
        "R2_5_2_1":       [(5, 5), (2, 2), (1, 1)],
        "P2_1_2_5":       [(1, 1), (2, 2), (5, 5)],
        "D1_u125_b521":   [(1, 5), (2, 2), (5, 1)],
        "D2_u521_b125":   [(5, 1), (2, 2), (1, 5)],
        "D3_u134_b431":   [(1, 4), (3, 3), (4, 1)],
        "D4_u431_b134":   [(4, 1), (3, 3), (1, 4)],
    }
    out = {"decoupled_u_b": {}, "encoding_variants": {}}
    tasks = [make_mackey_glass(), make_burgers_pde()]
    for task in tasks:
        tname = task["name"]
        out["decoupled_u_b"][tname] = {}
        for sname, sched in decoupled_scheds.items():
            model = StandardDRUPQC(n_qubits=6, schedule=sched, entangler="brickwall_cz")
            te, tr, _ = train_reg_vmap(model, task["x_train"], task["y_train"], task["x_test"], task["y_test"],
                                       epochs=200, lr=0.03, n_seeds=10, seed_base=9000)
            r = summarize_arr(te)
            out["decoupled_u_b"][tname][sname] = {"test": r, "train": summarize_arr(tr)}
            print(f"  Decoupled {tname:12s} {sname:13s}: {r['mean']:.5f} +/- {r['std']:.5f} (med {r['median']:.5f})", flush=True)

    print("\n=== PART D2: Parameter-Free R_X(x) & Trainable-Scale R_X(w x) Encoding Ablation (10 seeds) ===", flush=True)
    for enc_mode in ["param_free_rx", "trainable_scale_rx"]:
        out["encoding_variants"][enc_mode] = {}
        for task in tasks:
            tname = task["name"]
            out["encoding_variants"][enc_mode][tname] = {}
            for sname in CORE7:
                model = FlexibleEncDRUPQC(n_qubits=6, schedule=SCHEDULES_8_8[sname], entangler="brickwall_cz", enc_mode=enc_mode)
                te, tr, _ = train_reg_vmap(model, task["x_train"], task["y_train"], task["x_test"], task["y_test"],
                                           epochs=200, lr=0.03, n_seeds=10, seed_base=9200)
                r = summarize_arr(te)
                out["encoding_variants"][enc_mode][tname][sname] = {"test": r, "train": summarize_arr(tr)}
                print(f"  {enc_mode:18s} {tname:12s} {sname:9s}: {r['mean']:.5f} +/- {r['std']:.5f}", flush=True)
    return out


def run_scaling_fixedM3_check():
    print("\n=== PART E: Joint Scaling Fixed-M3 (7-4-1) & Full-Parameter beta_all (n=4..12, 16 seeds) ===", flush=True)
    taper_m3 = {
        4:  [(2, 2), (1, 1), (1, 1)],
        6:  [(3, 3), (2, 2), (1, 1)],
        8:  [(5, 5), (2, 2), (1, 1)],
        10: [(6, 6), (3, 3), (1, 1)],
        12: [(7, 7), (4, 4), (1, 1)],
    }
    sched_families = ["B0_seq", "B1_unif", "B3_half", "P_asc_m3", "R_taper_m3"]
    per_n = {k: {} for k in sched_families}
    rng = np.random.default_rng(123)
    for n in [4, 6, 8, 10, 12]:
        xs = jnp.asarray(rng.uniform(-np.pi, np.pi, size=(16, n)).astype(np.float32))
        smap = {
            "B0_seq": [(n, n)],
            "B1_unif": [(1, 1)] * n,
            "B3_half": [(n // 2, n // 2), (n - n // 2, n - n // 2)],
            "P_asc_m3": list(reversed(taper_m3[n])),
            "R_taper_m3": taper_m3[n],
        }
        keys = jax.random.split(jax.random.PRNGKey(9500 + n), 16)
        for fam, sched in smap.items():
            model = StandardDRUPQC(n_qubits=n, schedule=sched, entangler="brickwall_cz")
            def one_seed(k):
                p = model.init_params(k, init_scale=0.25)
                def one_x(x_one):
                    def fn(pp):
                        return model.readout(pp, x_one[None, :], mode="z_mean")[0]
                    g = jax.grad(fn)(p)
                    ge = g["enc_angles"].reshape(-1)
                    gv = g["var_angles"].reshape(-1)
                    ga = jnp.concatenate([ge, gv])
                    return jnp.mean(ge ** 2), jnp.mean(gv ** 2), jnp.mean(ga ** 2)
                ve, vv, va = jax.vmap(one_x)(xs)
                return jnp.mean(ve), jnp.mean(vv), jnp.mean(va)
            ve, vv, va = jax.device_get(jax.jit(jax.vmap(one_seed))(keys))
            per_n[fam][str(n)] = {
                "var_enc": float(np.mean(ve)), "rms_enc": float(np.sqrt(np.mean(ve))),
                "var_var": float(np.mean(vv)), "rms_var": float(np.sqrt(np.mean(vv))),
                "var_all": float(np.mean(va)), "rms_all": float(np.sqrt(np.mean(va))),
            }

    summary = {}
    ns = np.array([4, 6, 8, 10, 12], dtype=np.float64)
    for fam in sched_families:
        summary[fam] = {}
        for metric in ["var_enc", "var_var", "var_all"]:
            y = np.array([np.log2(per_n[fam][str(int(nn))][metric] + 1e-30) for nn in ns])
            slope, intercept = np.polyfit(ns, y, 1)
            yhat = slope * ns + intercept
            ss_res = np.sum((y - yhat) ** 2)
            ss_tot = np.sum((y - np.mean(y)) ** 2) + 1e-30
            r2 = 1.0 - ss_res / ss_tot
            se = np.sqrt(ss_res / max(len(ns) - 2, 1) / np.sum((ns - np.mean(ns)) ** 2))
            summary[fam][metric] = {
                "beta": round(float(-slope), 4),
                "se": round(float(se), 4),
                "r2": round(float(r2), 4),
            }
        print(f"  {fam:10s}: beta_enc={summary[fam]['var_enc']['beta']:.3f}+/-{summary[fam]['var_enc']['se']:.3f} (R2={summary[fam]['var_enc']['r2']:.3f}) | beta_all={summary[fam]['var_all']['beta']:.3f}+/-{summary[fam]['var_all']['se']:.3f}", flush=True)
    return {"per_n": per_n, "summary": summary, "taper_m3_schedules": {str(k): v for k, v in taper_m3.items()}}


if __name__ == "__main__":
    t0 = time.time()
    out_path = ROOT / "runs/08b_ablations_and_tuning.json"
    res = json.loads(out_path.read_text()) if out_path.exists() else {}
    if "hyperparam_sensitivity" not in res:
        res["hyperparam_sensitivity"] = run_hyperparam_sensitivity()
        atomic_write_json(out_path, res)
    else:
        print("=== PART B ALREADY SAVED, resuming at PART C ===", flush=True)
    if "repeated_kfold_cv" not in res:
        res["repeated_kfold_cv"] = run_repeated_kfold_cv()
        atomic_write_json(out_path, res)
    if "decoupled_and_encoding" not in res:
        res["decoupled_and_encoding"] = run_decoupled_and_encoding_ablations()
        atomic_write_json(out_path, res)
    if "scaling_fixedM3" not in res:
        res["scaling_fixedM3"] = run_scaling_fixedM3_check()
    res["elapsed_sec"] = round(time.time() - t0, 1)
    atomic_write_json(out_path, res)
    print(f"\nDONE 08b in {res['elapsed_sec']}s", flush=True)
