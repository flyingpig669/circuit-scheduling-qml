#!/usr/bin/env python3
"""GPU-Native Multi-Domain Non-Image Benchmark Suite (vmap over all seeds + lax.scan over all epochs).

Zero Python inner-loop overhead, zero per-seed XLA recompilation!
Runs ALL S=10 seeds simultaneously on GPU for ALL 200 epochs in a single fused XLA kernel,
recording EVERY epoch's:
  - train_loss, test_loss, train_metric, test_metric (R^2 or Acc%)
  - grad_norm, enc_grad_rms, var_grad_rms
  - 8-layer depth profiles: enc_layer_rms (u0..u7) & var_layer_rms (b0..b7)
  - update_coherence (trajectory smoothness)
  - exact FFT frequency-band errors (for fourier_1d_a0 / fourier_1d_a1)
"""
import argparse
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

from dru_pqc.schedules import SCHEDULES_8_8, format_schedule
from dru_pqc.circuit import StandardDRUPQC
from dru_pqc.tasks import (
    make_fourier_1d,
    make_mackey_glass,
    make_burgers_pde,
    make_cluster_ising,
    make_hypersphere_8d,
    make_breast_cancer_8d,
)

jax.config.update("jax_default_matmul_precision", "highest")

DEFAULT_SCHEDULES = ["B0_8_8", "B3_4x2", "B2_2x4", "B1_1x8", "P1_1_3_4", "P2_1_2_5", "R1_4_3_1", "R2_5_2_1"]

TASK_BUILDERS = {
    "fourier_1d_a0":     (lambda: make_fourier_1d(alpha=0.0, max_freq=12), 6),
    "fourier_1d_a1":     (lambda: make_fourier_1d(alpha=1.0, max_freq=12), 6),
    "mackey_glass":      (lambda: make_mackey_glass(), 6),
    "burgers_pde":       (lambda: make_burgers_pde(), 6),
    "cluster_ising_svn": (lambda: make_cluster_ising(L=6), 6),
    "hypersphere_8d":    (lambda: make_hypersphere_8d(d_in=8), 8),
    "breast_cancer_8d":  (lambda: make_breast_cancer_8d(), 8),
}


def atomic_write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    tmp.replace(path)


def fft_band_errors_batch(y_preds: np.ndarray, y_true: np.ndarray) -> dict:
    # y_preds: (S, N), y_true: (N,)
    cp = np.fft.rfft(y_preds, axis=-1) / y_preds.shape[-1]
    ct = np.fft.rfft(y_true) / len(y_true)
    diff2 = np.abs(cp - ct[None, :]) ** 2
    true2 = np.abs(ct) ** 2
    def rel(lo, hi):
        vals = diff2[:, lo:hi].sum(axis=-1) / max(true2[lo:hi].sum(), 1e-12)
        return round(float(np.mean(vals)), 4)
    return {
        "err_lo_1_4": rel(1, 5),
        "err_mid_5_8": rel(5, 9),
        "err_hi_9_12": rel(9, 13),
    }


def run_schedule_all_seeds(
    task: dict,
    n_qubits: int,
    sched_name: str,
    entangler: str,
    readout_mode: str,
    init_scale: float,
    epochs: int,
    batch_size: int,
    lr: float,
    n_seeds: int,
) -> dict:
    sched = SCHEDULES_8_8[sched_name]
    model = StandardDRUPQC(n_qubits=n_qubits, schedule=sched, entangler=entangler)

    x_tr = jnp.asarray(task["x_train"])
    y_tr = jnp.asarray(task["y_train"])
    x_te = jnp.asarray(task["x_test"])
    y_te = jnp.asarray(task["y_test"])
    n_tr = len(y_tr)
    is_binary = (task["task_type"] == "binary")

    # Use fixed integer number of batches per epoch (drop tiny remainder <= batch_size-1 for clean lax.scan)
    n_batches = max(1, n_tr // batch_size)
    n_use = n_batches * batch_size
    total_steps = max(2, epochs * n_batches)

    lr_sched = optax.cosine_decay_schedule(lr, total_steps, alpha=0.05)
    optim = optax.chain(optax.clip_by_global_norm(2.0), optax.adam(lr_sched))

    def predict(p, x):
        return model.readout(p, x, mode=readout_mode)

    def loss_from_pred(pred, y):
        if is_binary:
            logits = 4.0 * pred
            targets = 0.5 * (y + 1.0)
            return jnp.mean(optax.sigmoid_binary_cross_entropy(logits, targets))
        else:
            return jnp.mean((pred - y) ** 2)

    def eval_fn(p, x, y):
        pred = predict(p, x)
        loss = loss_from_pred(pred, y)
        if is_binary:
            metric = jnp.mean((jnp.sign(pred) == y).astype(jnp.float32)) * 100.0
        else:
            ss_res = jnp.sum((pred - y) ** 2)
            ss_tot = jnp.sum((y - jnp.mean(y)) ** 2) + 1e-12
            metric = 1.0 - ss_res / ss_tot
        return loss, metric

    def train_one_seed(seed_key):
        init_k, loop_k = jax.random.split(seed_key)
        params = model.init_params(init_k, init_scale=init_scale)
        opt_state = optim.init(params)

        def epoch_fn(carry, ep_key):
            params, opt_state = carry
            prev_p = params
            perm = jax.random.permutation(ep_key, n_tr)[:n_use].reshape(n_batches, batch_size)

            def batch_fn(b_carry, b_idx):
                p, ost = b_carry
                xb, yb = x_tr[b_idx], y_tr[b_idx]
                loss, grad = jax.value_and_grad(lambda pp: loss_from_pred(predict(pp, xb), yb))(p)
                gnorm = optax.global_norm(grad)
                ge_rms = jnp.sqrt(jnp.mean(grad["enc_angles"] ** 2))
                gv_rms = jnp.sqrt(jnp.mean(grad["var_angles"] ** 2))
                ge_layer = jnp.sqrt(jnp.mean(grad["enc_angles"] ** 2, axis=(1, 2)))
                gv_layer = jnp.sqrt(jnp.mean(grad["var_angles"] ** 2, axis=(1, 2)))
                upd, ost = optim.update(grad, ost, p)
                ue_rms = jnp.sqrt(jnp.mean(upd["enc_angles"] ** 2))
                uv_rms = jnp.sqrt(jnp.mean(upd["var_angles"] ** 2))
                p = optax.apply_updates(p, upd)
                return (p, ost), (gnorm, ge_rms, gv_rms, ge_layer, gv_layer, ue_rms, uv_rms)

            (params, opt_state), b_stats = jax.lax.scan(batch_fn, (params, opt_state), perm)
            gn_m = jnp.mean(b_stats[0])
            ge_m = jnp.mean(b_stats[1])
            gv_m = jnp.mean(b_stats[2])
            gel_m = jnp.mean(b_stats[3], axis=0)
            gvl_m = jnp.mean(b_stats[4], axis=0)
            ue_sum = jnp.sum(b_stats[5])
            uv_sum = jnp.sum(b_stats[6])

            de = jnp.sqrt(jnp.mean((params["enc_angles"] - prev_p["enc_angles"]) ** 2))
            dv = jnp.sqrt(jnp.mean((params["var_angles"] - prev_p["var_angles"]) ** 2))
            coh_e = de / jnp.maximum(ue_sum, 1e-12)
            coh_v = dv / jnp.maximum(uv_sum, 1e-12)

            tr_l, tr_m = eval_fn(params, x_tr, y_tr)
            te_l, te_m = eval_fn(params, x_te, y_te)
            out = (tr_l, tr_m, te_l, te_m, gn_m, ge_m, gv_m, coh_e, coh_v, gel_m, gvl_m)
            return (params, opt_state), out

        ep_keys = jax.random.split(loop_k, epochs)
        (final_p, _), hist = jax.lax.scan(epoch_fn, (params, opt_state), ep_keys)
        return final_p, hist

    keys = jax.random.split(jax.random.PRNGKey(2026), n_seeds)
    t0 = time.monotonic()
    final_ps, hists = jax.jit(jax.vmap(train_one_seed))(keys)
    # Single device_get after ALL seeds x ALL epochs finish!
    hists_np = jax.device_get(hists)
    tr_l, tr_m, te_l, te_m, gn, ge, gv, coh_e, coh_v, gel, gvl = [np.asarray(a, dtype=np.float64) for a in hists_np]

    fft_final = None
    if "x_full_grid" in task:
        xg = jnp.asarray(task["x_full_grid"])
        preds = np.asarray(jax.device_get(jax.jit(jax.vmap(lambda p: predict(p, xg)))(final_ps)))
        fft_final = fft_band_errors_batch(preds, task["y_full_grid"])

    elapsed = time.monotonic() - t0
    # Curves averaged across all S seeds (length = epochs)
    def rlist(arr, nd=5):
        return [round(float(x), nd) for x in arr.tolist()]

    ep20_i = min(19, epochs - 1)
    res = {
        "schedule": format_schedule(sched),
        "n_seeds": n_seeds,
        "elapsed_sec": round(elapsed, 2),
        "ep20_test_loss_mean": round(float(np.mean(te_l[:, ep20_i])), 5),
        "ep20_test_loss_std": round(float(np.std(te_l[:, ep20_i])), 5),
        "ep20_test_metric_mean": round(float(np.mean(te_m[:, ep20_i])), 3),
        "final_train_loss_mean": round(float(np.mean(tr_l[:, -1])), 5),
        "final_test_loss_mean": round(float(np.mean(te_l[:, -1])), 5),
        "final_test_loss_std": round(float(np.std(te_l[:, -1])), 5),
        "final_test_metric_mean": round(float(np.mean(te_m[:, -1])), 3),
        "final_test_metric_std": round(float(np.std(te_m[:, -1])), 3),
        "ep1_grad_norm_mean": round(float(np.mean(gn[:, 0])), 5),
        "ep1_enc_grad_rms_mean": round(float(np.mean(ge[:, 0])), 5),
        "ep1_var_grad_rms_mean": round(float(np.mean(gv[:, 0])), 5),
        "mean_enc_coherence": round(float(np.mean(coh_e[:, :40])), 4),
        "mean_var_coherence": round(float(np.mean(coh_v[:, :40])), 4),
        "ep1_enc_layer_rms": rlist(np.mean(gel[:, 0, :], axis=0), 5),
        "ep20_enc_layer_rms": rlist(np.mean(gel[:, ep20_i, :], axis=0), 5),
        "final_enc_layer_rms": rlist(np.mean(gel[:, -1, :], axis=0), 5),
        "ep1_var_layer_rms": rlist(np.mean(gvl[:, 0, :], axis=0), 5),
        "final_var_layer_rms": rlist(np.mean(gvl[:, -1, :], axis=0), 5),
        "fft_final": fft_final,
        # Full 200-epoch trajectories (seed-averaged)
        "curves": {
            "train_loss": rlist(np.mean(tr_l, axis=0), 5),
            "test_loss": rlist(np.mean(te_l, axis=0), 5),
            "test_metric": rlist(np.mean(te_m, axis=0), 4),
            "grad_norm": rlist(np.mean(gn, axis=0), 5),
            "enc_grad_rms": rlist(np.mean(ge, axis=0), 5),
            "var_grad_rms": rlist(np.mean(gv, axis=0), 5),
            "enc_coherence": rlist(np.mean(coh_e, axis=0), 4),
        },
        "per_seed_final_test_loss": rlist(te_l[:, -1], 5),
        "per_seed_final_test_metric": rlist(te_m[:, -1], 3),
    }
    return res


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", nargs="+", default=list(TASK_BUILDERS.keys()))
    parser.add_argument("--schedules", nargs="+", default=DEFAULT_SCHEDULES)
    parser.add_argument("--entangler", default="brickwall_cz", choices=["brickwall_cz", "ring_cz", "ring_cnot"])
    parser.add_argument("--readout", default="z_mean", choices=["z0", "z_mean", "z_global"])
    parser.add_argument("--init-scale", type=float, default=0.25)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.03)
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--tag", default="v2")
    args = parser.parse_args()

    t_all = time.monotonic()
    print("JAX devices:", jax.devices(), flush=True)
    out_dir = ROOT / "runs" / f"benchmarks_{args.tag}_{args.entangler}_{args.readout}_is{args.init_scale}"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_all = {}

    for tname in args.tasks:
        builder, nq = TASK_BUILDERS[tname]
        task = builder()
        print(
            f"\n==================== TASK: {tname} (n={nq}, d={task['d_in']}, type={task['task_type']}, "
            f"tr={len(task['y_train'])}, te={len(task['y_test'])}, S={args.seeds} seeds) ====================",
            flush=True,
        )
        task_res = {}
        for sname in args.schedules:
            r = run_schedule_all_seeds(
                task, nq, sname, args.entangler, args.readout,
                args.init_scale, args.epochs, args.batch, args.lr, args.seeds
            )
            task_res[sname] = r
            unit = "%" if task["task_type"] == "binary" else " R2"
            fft_s = f" | FFT(lo/mid/hi)={r['fft_final']['err_lo_1_4']:.3f}/{r['fft_final']['err_mid_5_8']:.3f}/{r['fft_final']['err_hi_9_12']:.3f}" if r["fft_final"] else ""
            print(
                f"  {sname:10s} ({r['schedule']:18s}) | ep20: te_l={r['ep20_test_loss_mean']:.4f} m={r['ep20_test_metric_mean']:6.3f}{unit} | "
                f"final: tr_l={r['final_train_loss_mean']:.4f} te_l={r['final_test_loss_mean']:.4f}±{r['final_test_loss_std']:.4f} "
                f"m={r['final_test_metric_mean']:6.3f}±{r['final_test_metric_std']:.3f}{unit} | "
                f"g1(e/v)={r['ep1_enc_grad_rms_mean']:.4f}/{r['ep1_var_grad_rms_mean']:.4f} coh={r['mean_enc_coherence']:.3f}{fft_s} [{r['elapsed_sec']:.1f}s]",
                flush=True,
            )
        atomic_write_json(out_dir / f"{tname}.json", task_res)
        summary_all[tname] = {
            k: {kk: vv for kk, vv in v.items() if kk != "curves"} for k, v in task_res.items()
        }
        atomic_write_json(out_dir / "summary_all.json", summary_all)

    print(f"\nALL {len(args.tasks)} TASKS x {len(args.schedules)} SCHEDULES x {args.seeds} SEEDS DONE in {time.monotonic()-t_all:.1f}s -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
