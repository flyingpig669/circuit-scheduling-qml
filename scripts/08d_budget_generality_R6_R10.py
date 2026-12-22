#!/usr/bin/env python3
"""Six-qubit budget controls at R=B=6 and R=B=10."""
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


def main():
    t0 = time.time()
    n = 6
    mg, bg = make_mackey_glass(), make_burgers_pde()
    out = {}

    for bname, smap in BUDGETS.items():
        R = sum(u for u, _ in next(iter(smap.values())))
        n_enc = R * n * 2
        n_var = R * n * 3
        print(f"\n=== BUDGET GENERALITY: {bname} (R=B={R}, n={n}, P={(n_enc+n_var)}) ===", flush=True)
        out[bname] = {"mackey_glass": {}, "burgers_pde": {}}

        for sname, sched in smap.items():
            model = StandardDRUPQC(n_qubits=n, schedule=sched, entangler="brickwall_cz")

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
                f"  {bname} {sname:7s} "
                f"| MG={out[bname]['mackey_glass'][sname]['mean']:.5f} "
                f"| BG={out[bname]['burgers_pde'][sname]['mean']:.5f}",
                flush=True,
            )

    out["elapsed_sec"] = round(time.time() - t0, 1)
    atomic_write_json(ROOT / "runs/08d_budget_generality_R6_R10.json", out)
    print(f"\nDONE 08d in {out['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
