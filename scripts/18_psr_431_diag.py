import json, os, sys, time
from pathlib import Path
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax
import jax.numpy as jnp
import numpy as np
import optax
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from dru_pqc.schedules import SCHEDULES_8_8
from dru_pqc.circuit import StandardDRUPQC
from dru_pqc.tasks import make_mackey_glass

def main():
    t0 = time.time()
    d13 = json.load(open(ROOT / "data" / "13_predictive_mechanism_tests.json"))
    s100_1x8 = d13["e3_tuned_psr"]["by_shots"]["S100"]["schedules"]["B1_1x8"]
    s100_431 = d13["e3_tuned_psr"]["by_shots"]["S100"]["schedules"]["R1_4_3_1"]

    task = make_mackey_glass()
    x_tr = jnp.array(task["x_train"], dtype=jnp.float32)
    y_tr = jnp.array(task["y_train"], dtype=jnp.float32)
    x_te = jnp.array(task["x_test"], dtype=jnp.float32)
    y_te = jnp.array(task["y_test"], dtype=jnp.float32)

    n = 6
    S = 100
    epochs = 200
    bsz = 64
    n_tr = len(y_tr)
    n_batches = n_tr // bsz
    n_enc = 8 * n * 2
    n_var = 8 * n * 3
    n_tot = n_enc + n_var
    bits = ((np.arange(1 << n)[:, None] >> np.arange(n - 1, -1, -1)) & 1).astype(np.float32)
    z_mean_per_bitstring = jnp.array(np.mean(1.0 - 2.0 * bits, axis=1), dtype=jnp.float32)

    def sample_zmean_from_probs(key, probs, shots: int):
        cdf = jnp.cumsum(probs, axis=-1)
        u = jax.random.uniform(key, shape=probs.shape[:-1] + (shots,), dtype=jnp.float32)
        idx = jnp.sum(u[..., None] > cdf[..., None, :], axis=-1)
        idx = jnp.clip(idx, 0, (1 << n) - 1)
        return jnp.mean(z_mean_per_bitstring[idx], axis=-1)

    model = StandardDRUPQC(n_qubits=n, schedule=SCHEDULES_8_8["R1_4_3_1"], entangler="brickwall_cz")
    eye_shift = jnp.eye(n_tot, dtype=jnp.float32) * (0.5 * jnp.pi)

    def flat_to_params(flat):
        return {"enc_angles": flat[:n_enc].reshape(8, n, 2), "var_angles": flat[n_enc:].reshape(8, n, 3)}

    def probs_fn(flat, xb):
        return jnp.abs(model.statevector_batch(flat_to_params(flat), xb)) ** 2

    def psr_grad_one_batch(f_cur, xb, yb, bk):
        kf, kp = jax.random.split(bk)
        pr0 = probs_fn(f_cur, xb)
        y_hat_s = sample_zmean_from_probs(kf, pr0, S)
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
                yp = sample_zmean_from_probs(k1, probs_fn(f_cur + sh, xb), S)
                ym = sample_zmean_from_probs(k2, probs_fn(f_cur - sh, xb), S)
                return jnp.mean(2.0 * resid * 0.5 * (yp - ym))
            return None, jax.vmap(one_param)(shifts, kps, kms)
        _, g_chunks = jax.lax.scan(chunk_psr, None, (idx_chunks, k_chunks))
        return g_chunks.reshape(n_tot)

    opt = optax.chain(optax.clip_by_global_norm(2.0), optax.adam(optax.cosine_decay_schedule(0.10, epochs * n_batches, alpha=0.05)))

    def train_one(seed_key):
        ik, lk = jax.random.split(seed_key)
        p0 = model.init_params(ik, init_scale=0.25)
        flat0 = jnp.concatenate([p0["enc_angles"].reshape(-1), p0["var_angles"].reshape(-1)])
        ost0 = opt.init(flat0)
        def ep_fn(carry, ek):
            fl, ost = carry
            pk, nk = jax.random.split(ek)
            perm = jax.random.permutation(pk, n_tr)[: n_batches * bsz].reshape(n_batches, bsz)
            def batch_fn(bc, item):
                fl_c, ost_c = bc
                b_idx, bk = item
                g = psr_grad_one_batch(fl_c, x_tr[b_idx], y_tr[b_idx], bk)
                upd, ost_n = opt.update(g, ost_c, fl_c)
                return (optax.apply_updates(fl_c, upd), ost_n), None
            (fl, ost), _ = jax.lax.scan(batch_fn, (fl, ost), (perm, jax.random.split(nk, n_batches)))
            ev_mse = jnp.mean((probs_fn(fl, x_te) @ z_mean_per_bitstring - y_te) ** 2)
            return (fl, ost), ev_mse
        (f_fin, _), curve = jax.lax.scan(ep_fn, (flat0, ost0), jax.random.split(lk, epochs))
        fin_mse = jnp.mean((probs_fn(f_fin, x_te) @ z_mean_per_bitstring - y_te) ** 2)
        return fin_mse, curve

    print("Running 4-3-1 @ S=100, lr=0.10 (10 seeds, 200 epochs)...", flush=True)
    keys = jax.random.split(jax.random.PRNGKey(4200), 10)
    fin_mses, curves = jax.device_get(jax.jit(jax.vmap(train_one))(keys))
    fin_mses = np.asarray(fin_mses, dtype=np.float64)
    curves = np.asarray(curves, dtype=np.float64)
    base = np.asarray(s100_1x8["test_200ep_10seeds"]["per_seed"], dtype=np.float64)
    p_raw = float(wilcoxon(fin_mses, base, alternative="two-sided", method="exact").pvalue)
    shots_per_ep = n_batches * (2 * n_tot + 1) * S * bsz
    hits_2e3 = [int(np.where(curves[i] <= 2e-3)[0][0] + 1) for i in range(10)]
    hits_1e3 = [int(np.where(curves[i] <= 1e-3)[0][0] + 1) for i in range(10)]
    out = {
        "schedule": "R1_4_3_1",
        "shots": S,
        "lr": 0.10,
        "val_curve_S100": s100_431["val_curve"],
        "mean": float(fin_mses.mean()),
        "std": float(fin_mses.std(ddof=1)),
        "median": float(np.median(fin_mses)),
        "per_seed": [float(x) for x in fin_mses],
        "ratio_vs_1x8_mean": float(base.mean() / fin_mses.mean()),
        "p_raw_vs_1x8": p_raw,
        "shots_to_2e3_1e8": float(np.median(hits_2e3) * shots_per_ep / 1e8),
        "shots_to_1e3_1e8": float(np.median(hits_1e3) * shots_per_ep / 1e8),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out_path = ROOT / "data" / "18_psr_431_diag.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2), flush=True)

if __name__ == "__main__":
    main()
