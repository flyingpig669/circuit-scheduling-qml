"""v4 Revision Controls: Multiplicity-Controlled NISQ Stats + Equal-Parameter Tuned MLPs.

Runs locally on CPU in < 2 minutes and saves data/10_v4_stats_and_mlp.json.
"""
import json
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dru_pqc.tasks import (
    make_fourier_1d,
    make_mackey_glass,
    make_burgers_pde,
    make_cluster_ising,
    make_hypersphere_8d,
    make_breast_cancer_8d,
)


def holm_adjust(pvals):
    """pvals: list of (key, p_raw). Returns dict key -> (p_raw, p_holm)."""
    n = len(pvals)
    order = sorted(range(n), key=lambda i: pvals[i][1])
    adj = [0.0] * n
    running = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, float(pvals[idx][1]) * (n - rank))
        running = max(running, val)
        adj[idx] = running
    return {pvals[i][0]: (float(pvals[i][1]), float(adj[i])) for i in range(n)}


def bootstrap_ci_mean_diff(a, b, n_boot=10000, seed=42):
    rng = np.random.default_rng(seed)
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    n = len(diff)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = diff[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return float(diff.mean()), float(lo), float(hi)


def compute_part_10a():
    d09 = json.loads((ROOT / "data/09_final_controls.json").read_text())
    d08b = json.loads((ROOT / "data/08b_ablations_and_tuning.json").read_text())
    ps = json.loads((ROOT / "data/paired_stats_summary.json").read_text())

    out = {"psr_s25_holm": {}, "dm_composite_holm": {}, "kfold_pairwise": {}, "paired_stats_44_vs_521": {}}

    # 1. PSR S=25 (m=9 per task)
    psr_res = d09["part_9c_psr_10seeds"]["results"]
    for task, block in d09["part_9c_psr_10seeds"]["paired_wilcoxon_S25"].items():
        items = [(k, v["p_raw"]) for k, v in block.items()]
        adj = holm_adjust(items)
        t_out = {}
        for k, (p_raw, p_holm) in adj.items():
            a_name, b_name = k.split("_vs_")
            xa = np.asarray(psr_res[task][a_name]["S25"]["per_seed"], dtype=np.float64)
            xb = np.asarray(psr_res[task][b_name]["S25"]["per_seed"], dtype=np.float64)
            md, ci_lo, ci_hi = bootstrap_ci_mean_diff(xa, xb)
            t_out[k] = {
                "p_raw": p_raw,
                "p_holm": p_holm,
                "wins": int(block[k]["wins"]),
                "n": int(block[k]["n"]),
                "mean_ratio_b_over_a": float(xb.mean() / xa.mean()),
                "mean_diff_a_minus_b": md,
                "ci95_diff": [ci_lo, ci_hi],
            }
        out["psr_s25_holm"][task] = t_out

    # 2. Composite DM (m=12)
    dm_res = d09["part_9c_dm_composite_10seeds"]["results"]["mackey_glass"]
    dm_block = d09["part_9c_dm_composite_10seeds"]["paired_wilcoxon_affine"]["mackey_glass"]
    adj = holm_adjust([(k, v["p_raw"]) for k, v in dm_block.items()])
    dm_out = {}
    for k, (p_raw, p_holm) in adj.items():
        a_name, b_name = k.split("_vs_")
        xa = np.asarray(dm_res[a_name]["affine_rescaled"]["per_seed"], dtype=np.float64)
        xb = np.asarray(dm_res[b_name]["affine_rescaled"]["per_seed"], dtype=np.float64)
        md, ci_lo, ci_hi = bootstrap_ci_mean_diff(xa, xb)
        dm_out[k] = {
            "p_raw": p_raw,
            "p_holm": p_holm,
            "wins": int(dm_block[k]["wins"]),
            "n": int(dm_block[k]["n"]),
            "mean_ratio_b_over_a": float(xb.mean() / xa.mean()),
            "mean_diff_a_minus_b": md,
            "ci95_diff": [ci_lo, ci_hi],
        }
    out["dm_composite_holm"]["mackey_glass"] = dm_out

    # 3. 08b repeated k-fold CV pairwise tests
    pairs = [
        ("R2_5_2_1", "B3_4x2"),
        ("R1_4_3_1", "B3_4x2"),
        ("R2_5_2_1", "R1_4_3_1"),
        ("R2_5_2_1", "B1_1x8"),
        ("R1_4_3_1", "B1_1x8"),
        ("B3_4x2", "B1_1x8"),
        ("P1_1_3_4", "B1_1x8"),
    ]
    for task, tdata in d08b["repeated_kfold_cv"].items():
        raw_items = []
        details = {}
        for a, b in pairs:
            xa = np.asarray(tdata[a]["per_seed"], dtype=np.float64)
            xb = np.asarray(tdata[b]["per_seed"], dtype=np.float64)
            _, p_raw = wilcoxon(xa - xb, alternative="two-sided") if np.any(xa != xb) else (0.0, 1.0)
            key = f"{a}_vs_{b}"
            raw_items.append((key, float(p_raw)))
            md, ci_lo, ci_hi = bootstrap_ci_mean_diff(xa, xb)
            details[key] = {"p_raw": float(p_raw), "mean_diff": md, "ci95_diff": [ci_lo, ci_hi]}
        adj = holm_adjust(raw_items)
        for key, (_, p_holm) in adj.items():
            details[key]["p_holm"] = p_holm
        out["kfold_pairwise"][task] = details

    # 4. Archived paired_stats_summary R2_5_2_1_vs_B3_4x2
    if "R2_5_2_1_vs_B3_4x2" in ps.get("paired_tests_by_contrast_holm7", {}):
        out["paired_stats_44_vs_521"] = ps["paired_tests_by_contrast_holm7"]["R2_5_2_1_vs_B3_4x2"]

    return out


def init_mlp_params(widths, key):
    params = []
    keys = jax.random.split(key, len(widths) - 1)
    for k, (din, dout) in zip(keys, zip(widths[:-1], widths[1:])):
        scale = np.sqrt(2.0 / (din + dout))
        W = jax.random.normal(k, (din, dout), dtype=jnp.float32) * scale
        b = jnp.zeros((dout,), dtype=jnp.float32)
        params.append((W, b))
    return params


def count_params(params):
    return int(sum(w.size + b.size for w, b in params))


def mlp_forward(params, x):
    h = x
    for W, b in params[:-1]:
        h = jnp.tanh(h @ W + b)
    W_last, b_last = params[-1]
    return jnp.squeeze(h @ W_last + b_last, axis=-1)


def train_one_mlp(x_tr, y_tr, x_te, y_te, widths, task_type, lr, epochs, seed):
    key = jax.random.PRNGKey(seed)
    params = init_mlp_params(widths, key)
    opt = optax.adam(lr)
    opt_state = opt.init(params)

    x_tr_j = jnp.asarray(x_tr, dtype=jnp.float32)
    y_tr_j = jnp.asarray(y_tr, dtype=jnp.float32)
    x_te_j = jnp.asarray(x_te, dtype=jnp.float32)
    y_te_j = jnp.asarray(y_te, dtype=jnp.float32)

    def loss_fn(p, xb, yb):
        pred = mlp_forward(p, xb)
        if task_type == "regression":
            return jnp.mean((pred - yb) ** 2)
        else:
            # binary targets in {-1, +1} -> map to {0, 1} BCE
            target01 = 0.5 * (yb + 1.0)
            return jnp.mean(optax.sigmoid_binary_cross_entropy(pred, target01))

    @jax.jit
    def step(p, st):
        l, grads = jax.value_and_grad(loss_fn)(p, x_tr_j, y_tr_j)
        updates, st_new = opt.update(grads, st, p)
        p_new = optax.apply_updates(p, updates)
        return p_new, st_new, l

    for _ in range(epochs):
        params, opt_state, _ = step(params, opt_state)

    pred_te = mlp_forward(params, x_te_j)
    if task_type == "regression":
        metric = float(jnp.mean((pred_te - y_te_j) ** 2))
    else:
        acc = jnp.mean(((pred_te >= 0.0).astype(jnp.float32) * 2.0 - 1.0) == y_te_j)
        metric = float(acc * 100.0)
    return metric, count_params(params)


def fourier_features(x, k_max=6):
    ks = np.arange(1, k_max + 1, dtype=np.float32)[None, :]
    angles = x * ks
    return np.concatenate([np.sin(angles), np.cos(angles)], axis=-1).astype(np.float32)


def compute_part_10b():
    lr_grid = [0.005, 0.015, 0.03, 0.06, 0.1]
    epochs = 500
    seeds = list(range(10))

    specs = [
        ("fourier_1d_a0", make_fourier_1d(alpha=0.0), [1, 18, 10, 1], False),
        ("fourier_1d_a0_rff", make_fourier_1d(alpha=0.0), [12, 14, 4, 1], True),
        ("mackey_glass", make_mackey_glass(), [6, 15, 8, 1], False),
        ("burgers_pde", make_burgers_pde(), [2, 17, 10, 1], False),
        ("cluster_ising_svn", make_cluster_ising(), [6, 15, 8, 1], False),
        ("breast_cancer_8d", make_breast_cancer_8d(), [8, 16, 10, 1], False),
        ("hypersphere_8d", make_hypersphere_8d(), [8, 16, 10, 1], False),
    ]

    results = {}
    for label, task, widths, use_ff in specs:
        x_tr = fourier_features(task["x_train"], 6) if use_ff else task["x_train"]
        x_te = fourier_features(task["x_test"], 6) if use_ff else task["x_test"]
        y_tr, y_te = task["y_train"], task["y_test"]
        ttype = task["task_type"]

        # 85/15 train/val split for LR selection (deterministic split)
        rng = np.random.default_rng(123)
        n_tr = len(x_tr)
        perm = rng.permutation(n_tr)
        n_val = max(16, int(0.15 * n_tr))
        val_idx, sub_idx = perm[:n_val], perm[n_val:]

        lr_scores = {}
        for lr in lr_grid:
            vals = []
            for s in seeds[:3]:
                m, _ = train_one_mlp(x_tr[sub_idx], y_tr[sub_idx], x_tr[val_idx], y_tr[val_idx], widths, ttype, lr, epochs, s)
                vals.append(m)
            lr_scores[str(lr)] = float(np.mean(vals))

        if ttype == "regression":
            best_lr = float(min(lr_scores.items(), key=lambda kv: kv[1])[0])
        else:
            best_lr = float(max(lr_scores.items(), key=lambda kv: kv[1])[0])

        per_seed = []
        n_params = 0
        for s in seeds:
            m, n_params = train_one_mlp(x_tr, y_tr, x_te, y_te, widths, ttype, best_lr, epochs, s)
            per_seed.append(m)

        results[label] = {
            "task_type": ttype,
            "widths": widths,
            "fourier_features": use_ff,
            "n_params": n_params,
            "epochs": epochs,
            "lr_grid": lr_grid,
            "val_scores": lr_scores,
            "val_selected_lr": best_lr,
            "mean": float(np.mean(per_seed)),
            "std": float(np.std(per_seed, ddof=1)),
            "per_seed": [float(v) for v in per_seed],
        }
        print(f"  {label:20s} params={n_params:3d} best_lr={best_lr:<5} mean={results[label]['mean']:.5f} +/- {results[label]['std']:.5f}")

    return results


def main():
    t0 = time.time()
    print("Running Part 10A (Holm multiplicity & pairwise stats)...")
    p10a = compute_part_10a()
    print("Running Part 10B (Equal-parameter tuned MLPs + Fourier-feature control)...")
    p10b = compute_part_10b()

    payload = {
        "part_10a_stats": p10a,
        "part_10b_equal_param_tuned_mlp": p10b,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    out_path = ROOT / "data/10_v4_stats_and_mlp.json"
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"Saved {out_path} in {payload['elapsed_sec']}s")


if __name__ == "__main__":
    main()
