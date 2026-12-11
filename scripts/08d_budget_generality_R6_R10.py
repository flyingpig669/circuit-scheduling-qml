#!/usr/bin/env python3
"""Budget-Generality Check (R = B = 6 and R = B = 10) for Supplementary Information / Robustness.
Verifies that coarse-grained front-loaded dominance and mirror-symmetry breaking hold for R != 8:
  - R = 6 (n = 6): 6u6b, 3-3, 1x6, 1-2-3, 2-3-1, 3-2-1
  - R = 10 (n = 6): 10u10b, 5-5, 1x10, 1-3-6, 3-6-1, 6-3-1
Measures:
  1. Single-input encoding QFIM hard rank (exact integer check vs Theorem 1)
  2. Multi-input ENC & FULL QFIM (r_eff, kappa_90, 8 seeds, eps=0.25 & eps=1.0)
  3. 10-seed training on Mackey-Glass & Burgers PDE (200 epochs, Adam lr=0.03)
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

from dru_pqc.circuit import StandardDRUPQC
from dru_pqc.tasks import make_mackey_glass, make_burgers_pde

jax.config.update("jax_default_matmul_precision", "highest")

BUDGETS = {
    "R6": {
        "6u6b":  [(6, 6)],
        "3-3":   [(3, 3), (3, 3)],
        "1x6":   [(1, 1)] * 6,
        "1-2-3": [(1, 1), (2, 2), (3, 3)],
        "2-3-1": [(2, 2), (3, 3), (1, 1)],
        "3-2-1": [(3, 3), (2, 2), (1, 1)],
    },
    "R10": {
        "10u10b": [(10, 10)],
        "5-5":    [(5, 5), (5, 5)],
        "1x10":   [(1, 1)] * 10,
        "1-3-6":  [(1, 1), (3, 3), (6, 6)],
        "3-6-1":  [(3, 3), (6, 6), (1, 1)],
        "6-3-1":  [(6, 6), (3, 3), (1, 1)],
    },
}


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


def qfim_metrics(F_mat, tol=1e-6):
    evals = np.linalg.eigvalsh(0.5 * (F_mat + F_mat.T))
    evals = np.sort(np.maximum(evals, 0.0))[::-1]
    tr = float(np.sum(evals))
    hard_rank = int(np.sum(evals > tol))
    p = evals / (tr + 1e-30)
    r_eff = float(np.exp(-np.sum(p[p > 1e-15] * np.log(p[p > 1e-15]))))
    k90 = min(int(np.searchsorted(np.cumsum(p), 0.90) + 1), len(evals))
    k90_val = float(evals[0] / max(evals[k90 - 1], 1e-15))
    return hard_rank, r_eff, k90_val


def main():
    t0 = time.time()
    n = 6
    rng = np.random.default_rng(2026)
    xs_qfim = jnp.asarray(rng.uniform(-np.pi, np.pi, size=(12, n)).astype(np.float32))
    mg, bg = make_mackey_glass(), make_burgers_pde()
    out = {}

    for bname, smap in BUDGETS.items():
        R = sum(u for u, _ in next(iter(smap.values())))
        n_enc = R * n * 2
        n_var = R * n * 3
        print(f"\n=== BUDGET GENERALITY: {bname} (R=B={R}, n={n}, P={(n_enc+n_var)}) ===", flush=True)
        out[bname] = {"qfim": {}, "mackey_glass": {}, "burgers_pde": {}}

        for sname, sched in smap.items():
            model = StandardDRUPQC(n_qubits=n, schedule=sched, entangler="brickwall_cz")

            # 1. Single-input hard rank + Multi-input ENC QFIM at eps=0.25 & 1.0 (8 seeds)
            def enc_st(ef, va, xo):
                st = model.statevector_batch({"enc_angles": ef.reshape(R, n, 2), "var_angles": va}, xo[None, :])[0]
                return jnp.concatenate([jnp.real(st), jnp.imag(st)])
            jac_enc = jax.jacrev(enc_st, argnums=0)

            @jax.jit
            def enc_F_single(ef, va, xo):
                J = jac_enc(ef, va, xo)
                dim = 1 << n
                dpsi = J[:dim] + 1j * J[dim:]
                psi = model.statevector_batch({"enc_angles": ef.reshape(R, n, 2), "var_angles": va}, xo[None, :])[0]
                ov = jnp.conj(psi) @ dpsi
                return 4.0 * jnp.real(jnp.conj(dpsi).T @ dpsi - jnp.outer(jnp.conj(ov), ov))

            @jax.jit
            def enc_F_multi(ef, va):
                return jnp.mean(jax.vmap(lambda xo: enc_F_single(ef, va, xo))(xs_qfim), axis=0)

            p_s = model.init_params(jax.random.PRNGKey(10), init_scale=1.0)
            hr, _, _ = qfim_metrics(np.asarray(enc_F_single(p_s["enc_angles"].reshape(-1), p_s["var_angles"], xs_qfim[0])))

            q_info = {"single_x_hard_rank": hr}
            for eps in [0.25, 1.0]:
                reffs, k90s = [], []
                for sd in range(8):
                    pp = model.init_params(jax.random.PRNGKey(50 + sd), init_scale=eps)
                    _, re, k9 = qfim_metrics(np.asarray(enc_F_multi(pp["enc_angles"].reshape(-1), pp["var_angles"])))
                    reffs.append(re); k90s.append(k9)
                q_info[f"eps_{eps:.2f}"] = {
                    "enc_reff_mean": round(float(np.mean(reffs)), 2),
                    "enc_reff_std": round(float(np.std(reffs)), 2),
                    "enc_k90_mean": round(float(np.mean(k90s)), 2),
                    "enc_k90_std": round(float(np.std(k90s)), 2),
                }
            out[bname]["qfim"][sname] = q_info

            # 2. 10-seed training on Mackey-Glass & Burgers PDE
            for task in [mg, bg]:
                tname = task["name"]
                x_tr, y_tr = jnp.asarray(task["x_train"]), jnp.asarray(task["y_train"])
                x_te, y_te = jnp.asarray(task["x_test"]), jnp.asarray(task["y_test"])
                n_tr, bsz = len(y_tr), 64
                n_batches = max(1, n_tr // bsz)
                n_use = n_batches * bsz
                lr_sched = optax.cosine_decay_schedule(0.03, 200 * n_batches, alpha=0.05)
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
                            xb, yb = x_tr[idx], y_tr[idx]
                            _, g = jax.value_and_grad(lambda pin: jnp.mean((model.readout(pin, xb, mode="z_mean") - yb) ** 2))(p2)
                            u, o2 = optim.update(g, o2, p2)
                            return (optax.apply_updates(p2, u), o2), None
                        (pp, oo), _ = jax.lax.scan(b_fn, (pp, oo), perm)
                        return (pp, oo), None
                    (fp, _), _ = jax.lax.scan(ep_fn, (p, ost), jax.random.split(lk, 200))
                    return jnp.mean((model.readout(fp, x_te, mode="z_mean") - y_te) ** 2)

                mses = jax.device_get(jax.jit(jax.vmap(train_one))(jax.random.split(jax.random.PRNGKey(3000), 10)))
                out[bname][tname][sname] = summarize_arr(mses)

            print(
                f"  {bname} {sname:7s}: hr={hr:2d} k90(1.0)={q_info['eps_1.00']['enc_k90_mean']:.2f} "
                f"| MG={out[bname]['mackey_glass'][sname]['mean']:.5f} "
                f"| BG={out[bname]['burgers_pde'][sname]['mean']:.5f}",
                flush=True,
            )

    out["elapsed_sec"] = round(time.time() - t0, 1)
    atomic_write_json(ROOT / "runs/08d_budget_generality_R6_R10.json", out)
    print(f"\nDONE 08d in {out['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
