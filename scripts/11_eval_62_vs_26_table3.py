#!/usr/bin/env python3
"""Evaluate 6-2 [(6,6),(2,2)] vs 2-6 [(2,2),(6,6)] across all 6 Table III benchmarks."""
from __future__ import annotations

import json
import os
import sys
import time
from importlib import import_module
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax
import jax.numpy as jnp
import numpy as np
import optax

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from dru_pqc.circuit import StandardDRUPQC  # noqa: E402

PART23 = import_module("08c_part23_117")
FAST_DM = import_module("08c_fast_dm_117")

SCHEDULES_2 = {
    "S_6_2": [(6, 6), (2, 2)],
    "S_2_6": [(2, 2), (6, 6)],
}


def atomic_write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2))
    tmp.replace(path)


def summarize(arr) -> dict:
    a = np.asarray(arr, dtype=np.float64)
    return {
        "mean": round(float(np.mean(a)), 6),
        "std": round(float(np.std(a)), 6),
        "median": round(float(np.median(a)), 6),
        "per_seed": [round(float(x), 6) for x in a],
    }


def run_dqc_riccati() -> dict:
    print("=== 1. DQC Riccati ODE (lr=0.02, 400 steps, 10 seeds) ===", flush=True)
    def u_exact(x):
        return 0.45 * jnp.sin(2.0 * jnp.pi * x) + 0.25 * jnp.cos(6.0 * jnp.pi * x) - 0.15 * jnp.sin(10.0 * jnp.pi * x)

    def du_exact(x):
        return (
            0.45 * 2.0 * jnp.pi * jnp.cos(2.0 * jnp.pi * x)
            - 0.25 * 6.0 * jnp.pi * jnp.sin(6.0 * jnp.pi * x)
            - 0.15 * 10.0 * jnp.pi * jnp.cos(10.0 * jnp.pi * x)
        )

    x_col = jnp.linspace(0.0, 1.0, 64, endpoint=False)
    f_col = du_exact(x_col) + 2.0 * (u_exact(x_col) ** 2)
    u0_bc = float(u_exact(0.0))
    x_te = jnp.linspace(0.0, 1.0, 256, endpoint=False)
    y_te = u_exact(x_te)

    res = {}
    for sname, sched in SCHEDULES_2.items():
        model = StandardDRUPQC(n_qubits=6, schedule=sched, entangler="brickwall_cz")

        def u_scalar(p, x_s):
            return model.readout(p, jnp.array([[2.0 * jnp.pi * x_s]]), mode="z_mean")[0]

        du_dx_fn = jax.grad(u_scalar, argnums=1)

        def loss_fn(p):
            u_c = jax.vmap(lambda xx: u_scalar(p, xx))(x_col)
            du_c = jax.vmap(lambda xx: du_dx_fn(p, xx))(x_col)
            r = (du_c + 2.0 * (u_c ** 2) - f_col) / (2.0 * jnp.pi)
            bc = u_scalar(p, jnp.float32(0.0)) - u0_bc
            return jnp.mean(r ** 2) + 5.0 * (bc ** 2)

        def train_one(k):
            p = model.init_params(k, init_scale=0.25)
            ost = PART23.adam_init(p)

            def step(c, _):
                pp, oo = c
                _, g = jax.value_and_grad(loss_fn)(pp)
                return PART23.adam_step(pp, oo, g, 0.02, 400), None

            (fp, _), _ = jax.lax.scan(step, (p, ost), None, length=400)
            pred = model.readout(fp, 2.0 * jnp.pi * x_te[:, None], mode="z_mean")
            return jnp.mean((pred - y_te) ** 2)

        mses = jax.device_get(jax.jit(jax.vmap(train_one))(jax.random.split(jax.random.PRNGKey(7000), 10)))
        res[sname] = summarize(mses)
        print(f"  DQC {sname}: {res[sname]['mean']:.5f}+/-{res[sname]['std']:.5f} [med {res[sname]['median']:.5f}]", flush=True)
    return res


def run_ring_and_init10(mg: dict, bg: dict) -> dict:
    print("\n=== 2. Ring-CNOT (MG) & Full-Scale Init eps=1.0 (Burgers) ===", flush=True)
    configs = [
        ("ring_cnot_mg", mg, "ring_cnot", 0.25),
        ("init10_burgers", bg, "brickwall_cz", 1.0),
    ]
    res = {}
    for cfg_name, task, ent, iscale in configs:
        res[cfg_name] = {}
        x_tr_j, y_tr_j = jnp.asarray(task["x_train"]), jnp.asarray(task["y_train"])
        x_te_j, y_te_j = jnp.asarray(task["x_test"]), jnp.asarray(task["y_test"])
        n_tr, bsz = len(y_tr_j), 64
        n_batches = max(1, n_tr // bsz)
        n_use = n_batches * bsz
        tot_steps = 200 * n_batches
        for sname, sched in SCHEDULES_2.items():
            model = StandardDRUPQC(n_qubits=6, schedule=sched, entangler=ent)

            def train_one(k):
                ik, lk = jax.random.split(k)
                p = model.init_params(ik, init_scale=iscale)
                ost = PART23.adam_init(p)

                def ep_fn(c, ek):
                    pp, oo = c
                    perm = jax.random.permutation(ek, n_tr)[:n_use].reshape(n_batches, bsz)

                    def b_fn(bc, idx):
                        p2, o2 = bc
                        xb, yb = x_tr_j[idx], y_tr_j[idx]
                        _, g = jax.value_and_grad(lambda pin: jnp.mean((model.readout(pin, xb, mode="z_mean") - yb) ** 2))(p2)
                        return PART23.adam_step(p2, o2, g, 0.03, tot_steps), None

                    (pp, oo), _ = jax.lax.scan(b_fn, (pp, oo), perm)
                    return (pp, oo), None

                (fp, _), _ = jax.lax.scan(ep_fn, (p, ost), jax.random.split(lk, 200))
                return jnp.mean((model.readout(fp, x_te_j, mode="z_mean") - y_te_j) ** 2)

            mses = jax.device_get(jax.jit(jax.vmap(train_one))(jax.random.split(jax.random.PRNGKey(6000), 10)))
            res[cfg_name][sname] = summarize(mses)
            print(f"  {cfg_name} {sname}: {res[cfg_name][sname]['mean']:.5f}+/-{res[cfg_name][sname]['std']:.5f}", flush=True)
    return res


def run_psr_s25(mg: dict, bg: dict) -> dict:
    print("\n=== 3. Discrete 64-Outcome PSR (S=25, 200 ep, 10 seeds) ===", flush=True)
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

    res = {}
    shots = 25
    for task in [mg, bg]:
        tname = task["name"]
        res[tname] = {}
        x_tr, y_tr = jnp.asarray(task["x_train"]), jnp.asarray(task["y_train"])
        x_te, y_te = jnp.asarray(task["x_test"]), jnp.asarray(task["y_test"])
        n_tr, bsz = len(y_tr), 64
        n_batches = max(1, n_tr // bsz)
        n_use = n_batches * bsz
        epochs = 200
        total_steps = epochs * n_batches

        for sname, sched in SCHEDULES_2.items():
            t0 = time.time()
            model = StandardDRUPQC(n_qubits=n_qubits, schedule=sched, entangler="brickwall_cz")
            lr_sched = optax.cosine_decay_schedule(0.03, total_steps, alpha=0.05)
            optim = optax.chain(optax.clip_by_global_norm(2.0), optax.adam(lr_sched))
            n_enc, n_tot = 96, 240
            eye_shift = jnp.eye(n_tot, dtype=jnp.float32) * (0.5 * jnp.pi)

            def probs_fn(flat, xb):
                p = {
                    "enc_angles": flat[:n_enc].reshape(8, n_qubits, 2),
                    "var_angles": flat[n_enc:].reshape(8, n_qubits, 3),
                }
                return jnp.abs(model.statevector_batch(p, xb)) ** 2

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
            res[tname][sname] = summarize(mses)
            print(f"  PSR {tname:12s} {sname} ({time.time()-t0:.1f}s): {res[tname][sname]['mean']:.5f}+/-{res[tname][sname]['std']:.5f}", flush=True)
    return res


def run_composite_dm_mg(mg: dict) -> dict:
    print("\n=== 4. Exact 64x64 Composite DM Noise (MG, 120 ep, 10 seeds) ===", flush=True)
    dm_forward_fast = FAST_DM.dm_forward_fast
    x_tr_j, y_tr_j = jnp.asarray(mg["x_train"]), jnp.asarray(mg["y_train"])
    x_te_j, y_te_j = jnp.asarray(mg["x_test"]), jnp.asarray(mg["y_test"])
    y_tr_np, y_te_np = np.asarray(mg["y_train"]), np.asarray(mg["y_test"])
    n_tr, bsz = len(y_tr_j), 64
    n_batches = max(1, n_tr // bsz)
    n_use = n_batches * bsz
    epochs = 120
    tot_steps = epochs * n_batches
    lr_sched = optax.cosine_decay_schedule(0.03, tot_steps, alpha=0.05)
    optim = optax.chain(optax.clip_by_global_norm(2.0), optax.adam(lr_sched))

    res = {}
    for sname, sched in SCHEDULES_2.items():
        t0 = time.time()
        model = StandardDRUPQC(n_qubits=6, schedule=sched, entangler="brickwall_cz")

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
        aff_mses = []
        for i in range(10):
            A = np.column_stack([tr_preds[i], np.ones_like(tr_preds[i])])
            coef, _, _, _ = np.linalg.lstsq(A, y_tr_np, rcond=None)
            aff_mses.append(float(np.mean((coef[0] * te_preds[i] + coef[1] - y_te_np) ** 2)))

        res[sname] = {"raw": summarize(raw_mses), "affine_rescaled": summarize(aff_mses)}
        print(
            f"  DM {sname} ({time.time()-t0:.1f}s): raw={res[sname]['raw']['mean']:.5f} "
            f"aff={res[sname]['affine_rescaled']['mean']:.5f}+/-{res[sname]['affine_rescaled']['std']:.5f}",
            flush=True,
        )
    return res


def main():
    t0 = time.time()
    mg = PART23.make_mackey_glass()
    bg = PART23.make_burgers_pde()
    out = {
        "dqc_riccati": run_dqc_riccati(),
        "ablation": run_ring_and_init10(mg, bg),
        "psr_s25": run_psr_s25(mg, bg),
        "composite_dm_mg": run_composite_dm_mg(mg),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out_path = ROOT / "data" / "11_eval_62_vs_26_table3.json"
    atomic_write_json(out_path, out)
    print(f"\n[DONE] Saved {out_path} in {out['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
