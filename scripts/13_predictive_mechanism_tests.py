#!/usr/bin/env python3
"""Experiment Suite 13: Out-of-Sample Predictive Mechanism Tests & Boundary Audits.

Parts (selectable via --parts):
  e1diag  : Float64 spectral (n=6 E_hi[13,42]), single-x QFIM rank & lambda_min+,
            multi-x ENC QFIM (kappa_90, r_eff) across all 65 unique R=B=8 schedules
            (all M<=4 compositions + 1x8), Theorem 1 verification, and pre-registration
            of P1/P2/P3 predictors in data/13_preregistration.json.
  e1train : LR-tuned 10-seed 500-epoch training on all 56 unseen schedules x {MG, BG},
            plus out-of-sample evaluation of frozen P1/P2/P3 predictors.
  e2      : Continuous epsilon sweep {0.02, 0.05, 0.10, 0.25, 0.50, 0.75, 1.0} across
            7 schedules (diagnostics + LR-tuned MG/BG).
  e3      : LR-tuned discrete bitstring PSR (S in {10, 25, 100}) on Mackey-Glass with
            initial gradient SNR and shots-to-target metrics.
  e4      : n=8 (R=B=8, P=320) LR-tuned MG/BG + n=8 E_hi[13,52] and Theorem 1 rank check.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from itertools import combinations
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax
import jax.numpy as jnp
import numpy as np
import optax
from scipy.stats import spearmanr, wilcoxon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dru_pqc.schedules import SCHEDULES_8_8  # noqa: E402
from dru_pqc.circuit import StandardDRUPQC, _rx, _ry, _rz, _apply_1q_all  # noqa: E402
from dru_pqc.tasks import make_mackey_glass, make_burgers_pde  # noqa: E402

OUT_PATH = ROOT / "data" / "13_predictive_mechanism_tests.json"
PREREG_PATH = ROOT / "data" / "13_preregistration.json"
S12_PATH = ROOT / "data" / "12_structural_revision_experiments.json"

ORIG9_MAP = {
    (8,): "B0_8_8",
    (4, 4): "B3_4x2",
    (2, 2, 2, 2): "B2_2x4",
    (1, 1, 1, 1, 1, 1, 1, 1): "B1_1x8",
    (1, 3, 4): "P1_1_3_4",
    (1, 2, 5): "P2_1_2_5",
    (2, 5, 1): "M1_2_5_1",
    (4, 3, 1): "R1_4_3_1",
    (5, 2, 1): "R2_5_2_1",
}


def atomic_write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(path)


def load_existing() -> dict:
    if OUT_PATH.exists():
        return json.loads(OUT_PATH.read_text())
    return {}


def enumerate_all65() -> list[tuple[str, tuple[int, ...], list[tuple[int, int]]]]:
    """All M<=4 compositions of R=B=8 (64, which includes 2-2-2-2) plus 1x8 => 65 unique."""
    seen = set()
    items = []
    for M in range(1, 5):
        for cuts in combinations(range(1, 8), M - 1):
            parts = tuple(b - a for a, b in zip((0,) + cuts, cuts + (8,)))
            if parts not in seen:
                seen.add(parts)
                name = ORIG9_MAP.get(parts, "C_" + "_".join(str(p) for p in parts))
                items.append((name, parts, [(p, p) for p in parts]))
    u1 = (1,) * 8
    items.append(("B1_1x8", u1, [(1, 1)] * 8))
    return items


def theorem1_cap(sched: list[tuple[int, int]], n: int) -> int:
    """Exact Theorem 1 analytical single-input encoding QFIM rank bound for brickwall_cz."""
    M = len(sched)
    if M == 1:
        cap = 2 * n
    else:
        b1 = sched[0][1]
        if b1 >= 2:
            cap = 2 * n
            start_idx = 1  # 0-based stage index 1 is stage m=2
        else:
            cap = 3 * n
            start_idx = 2  # stages 1 & 2 combined
        for idx in range(start_idx, M):
            u_m = sched[idx][0]
            cap += min(2 * n * u_m, 3 * n)
            # Internal b_{m-1}=1 for (m-1)>=2 (i.e. idx-1 >= 1 => idx >= 2) followed by u_m >= 2
            if idx >= 2 and sched[idx - 1][1] == 1 and u_m >= 2:
                cap -= n
    return min((1 << (n + 1)) - 2, cap)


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


def holm_adjust(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, pvals[idx] * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return [float(x) for x in adj]


# ==============================================================================
# Float64 exact statevector & readout helpers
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
            phase = model.cz_phases[b_ptr].astype(jnp.complex128)
            state = state * phase[None, :]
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
    z_eigs = jnp.stack(
        [jnp.where(((idx >> (n - 1 - q)) & 1) == 0, 1.0, -1.0) for q in range(n)], axis=0
    ).astype(jnp.float64)
    z_vals = jnp.einsum("bd,nd->bn", probs, z_eigs)
    return jnp.mean(z_vals, axis=-1)


def compute_diagnostics_for_schedule(
    sched: list[tuple[int, int]],
    n: int,
    hi_max: int,
    eps_spec: float = 0.25,
    n_spec_seeds: int = 32,
    n_single_seeds: int = 4,
    n_single_inputs: int = 4,
    n_multi_seeds: int = 12,
    n_multi_inputs: int = 16,
    do_multi: bool = True,
    do_eps025_single: bool = True,
) -> dict:
    model = StandardDRUPQC(n_qubits=n, schedule=sched, entangler="brickwall_cz")
    x_grid = jnp.linspace(0.0, 2.0 * jnp.pi, 256, endpoint=False, dtype=jnp.float64)[:, None]

    # 1. Shared-band high-frequency prior energy E_hi[13, hi_max]
    readout_jit = jax.jit(lambda enc, var: readout_zmean_f64(model, {"enc_angles": enc, "var_angles": var}, x_grid))
    e_vals = []
    for seed in range(n_spec_seeds):
        p = model.init_params(jax.random.PRNGKey(200 + seed), init_scale=eps_spec)
        y = np.asarray(readout_jit(p["enc_angles"].astype(jnp.float64), p["var_angles"].astype(jnp.float64)))
        pwr = np.abs(np.fft.rfft(y)) ** 2
        tot = np.sum(pwr[1 : hi_max + 1]) + 1e-30
        e_vals.append(100.0 * float(np.sum(pwr[13 : hi_max + 1]) / tot))

    # 2. Single-input encoding QFIM (rank + lambda_min+)
    R_tot = sum(u for u, _ in sched)

    def psi_enc(enc_flat, var_a, x1):
        p = {"enc_angles": enc_flat.reshape(R_tot, n, 2), "var_angles": var_a}
        return statevector_f64(model, p, x1)

    def qfim_one(enc_flat, var_a, x1):
        psi = psi_enc(enc_flat, var_a, x1)
        jr = jax.jacrev(lambda e: jnp.real(psi_enc(e, var_a, x1)))(enc_flat)
        ji = jax.jacrev(lambda e: jnp.imag(psi_enc(e, var_a, x1)))(enc_flat)
        J = jr + 1j * ji
        v = jnp.conj(J.T) @ psi
        F = 4.0 * jnp.real(jnp.conj(J.T) @ J - jnp.outer(v, jnp.conj(v)))
        return 0.5 * (F + F.T)

    qfim_batch = jax.jit(jax.vmap(qfim_one, in_axes=(None, None, 0)))

    def eval_single(eps_val: float):
        ranks, min_nzs = [], []
        for s in range(n_single_seeds):
            p = model.init_params(jax.random.PRNGKey(500 + s), init_scale=eps_val)
            ef = p["enc_angles"].astype(jnp.float64).reshape(-1)
            va = p["var_angles"].astype(jnp.float64)
            xs = jax.random.uniform(
                jax.random.PRNGKey(600 + s), (n_single_inputs, n), minval=-np.pi, maxval=np.pi, dtype=jnp.float64
            )
            Fs = np.asarray(qfim_batch(ef, va, xs))
            for xi in range(n_single_inputs):
                ev = np.linalg.eigvalsh(Fs[xi])[::-1]
                nz = ev[ev > 1e-10]
                ranks.append(int(len(nz)))
                min_nzs.append(float(nz[-1]) if len(nz) else 0.0)
        return {
            "unique_ranks": sorted(list(set(ranks))),
            "min_nz_median": float(np.median(min_nzs)),
            "min_nz_mean": float(np.mean(min_nzs)),
        }

    s_100 = eval_single(1.0)
    res = {
        "M": len(sched),
        "thm1_cap": theorem1_cap(sched, n),
        "e_hi": summarize(e_vals),
        "single_eps1.0": s_100,
    }
    if do_eps025_single:
        res["single_eps0.25"] = eval_single(0.25)

    # 3. Multi-input ENC QFIM
    if do_multi:
        res["multi_enc"] = {}
        for eps_val in [0.25, 1.0]:
            reffs, k90s = [], []
            for s in range(n_multi_seeds):
                p = model.init_params(jax.random.PRNGKey(900 + s), init_scale=eps_val)
                ef = p["enc_angles"].astype(jnp.float64).reshape(-1)
                va = p["var_angles"].astype(jnp.float64)
                xs = jax.random.uniform(
                    jax.random.PRNGKey(1000 + s), (n_multi_inputs, n), minval=-np.pi, maxval=np.pi, dtype=jnp.float64
                )
                Fs = np.asarray(qfim_batch(ef, va, xs))
                F_avg = np.mean(Fs, axis=0)
                ev = np.maximum(np.linalg.eigvalsh(0.5 * (F_avg + F_avg.T))[::-1], 0.0)
                tr = float(np.sum(ev))
                pnz = ev[ev > 1e-12] / tr
                reffs.append(float(np.exp(-np.sum(pnz * np.log(pnz)))))
                idx90 = min(int(np.searchsorted(np.cumsum(ev) / tr, 0.90)), len(ev) - 1)
                k90s.append(float(ev[0] / max(ev[idx90], 1e-12)))
            res["multi_enc"][f"eps_{eps_val:.2f}"] = {
                "reff_mean": float(np.mean(reffs)),
                "reff_std": float(np.std(reffs)),
                "k90_mean": float(np.mean(k90s)),
                "k90_std": float(np.std(k90s)),
            }
    return res


# ==============================================================================
# Float32 vectorized LR-sweep training helper (reused from script 12)
# ==============================================================================
def train_reg_lrs_vmap_f32(
    model: StandardDRUPQC,
    x_tr,
    y_tr,
    x_ev,
    y_ev,
    lrs_list: list[float],
    epochs: int = 250,
    batch_size: int = 64,
    n_seeds: int = 5,
    seed_base: int = 7100,
    init_scale: float = 0.25,
) -> np.ndarray:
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
            p0 = jax.tree.map(lambda z: z.astype(jnp.float32), model.init_params(ik, init_scale=init_scale))
            ost0 = optim.init(p0)

            def ep_fn(carry, ek):
                p, ost = carry
                perm = jax.random.permutation(ek, n_tr)[:n_use].reshape(n_batches, bsz)

                def b_fn(bc, b_idx):
                    pp, oo = bc
                    xb, yb = x_tr[b_idx], y_tr[b_idx]
                    _, g = jax.value_and_grad(
                        lambda pin: jnp.mean((model.readout(pin, xb, mode="z_mean") - yb) ** 2)
                    )(pp)
                    upd, oo = optim.update(g, oo, pp)
                    return (optax.apply_updates(pp, upd), oo), None

                (p, ost), _ = jax.lax.scan(b_fn, (p, ost), perm)
                return (p, ost), None

            (fp, _), _ = jax.lax.scan(ep_fn, (p0, ost0), jax.random.split(lk, epochs))
            return jnp.mean((model.readout(fp, x_ev, mode="z_mean") - y_ev) ** 2)

        keys = jax.random.split(jax.random.PRNGKey(seed_base), n_seeds)
        return jax.vmap(train_one)(keys)

    return np.asarray(jax.device_get(jax.jit(jax.vmap(run_for_lr))(lrs_j)), dtype=np.float64)


def make_val_split(task: dict):
    x_tr, y_tr = task["x_train"], task["y_train"]
    n_tr = len(y_tr)
    if task["name"] == "mackey_glass":
        n_v = int(0.8 * n_tr)
        return x_tr[:n_v], y_tr[:n_v], x_tr[n_v:], y_tr[n_v:]
    val_mask = np.zeros(n_tr, dtype=bool)
    val_mask[4::5] = True
    return x_tr[~val_mask], y_tr[~val_mask], x_tr[val_mask], y_tr[val_mask]


# ==============================================================================
# PART E1-DIAG: 65-schedule float64 diagnostics + pre-registration of P1/P2/P3
# ==============================================================================
def run_e1_diag(results: dict) -> None:
    jax.config.update("jax_enable_x64", True)
    print("\n=== E1-DIAG: Float64 Diagnostics across all 65 unique R=B=8 schedules (n=6) ===", flush=True)
    t0 = time.time()
    all65 = enumerate_all65()
    diag_out = results.get("e1_diag", {"schedules": {}})
    sched_dict = diag_out["schedules"]

    mismatches = []
    for idx, (sname, parts, sched) in enumerate(all65):
        if sname in sched_dict:
            info = sched_dict[sname]
        else:
            ts = time.time()
            info = compute_diagnostics_for_schedule(sched, n=6, hi_max=42)
            info["parts"] = list(parts)
            info["is_orig9"] = parts in ORIG9_MAP
            sched_dict[sname] = info
            print(
                f"  [{idx+1:2d}/65] {sname:15s} M={info['M']} thm1={info['thm1_cap']:2d} "
                f"num={info['single_eps1.0']['unique_ranks']} Ehi={info['e_hi']['mean']:5.2f}% "
                f"lmin+={info['single_eps1.0']['min_nz_median']:.2e} "
                f"k90={info['multi_enc']['eps_1.00']['k90_mean']:.2f} ({time.time()-ts:.1f}s)",
                flush=True,
            )
            if (idx + 1) % 10 == 0:
                diag_out["schedules"] = sched_dict
                results["e1_diag"] = diag_out
                atomic_write_json(OUT_PATH, results)
        if info["single_eps1.0"]["unique_ranks"] != [info["thm1_cap"]]:
            mismatches.append((sname, info["thm1_cap"], info["single_eps1.0"]["unique_ranks"]))

    diag_out["schedules"] = sched_dict
    diag_out["n_total"] = len(all65)
    diag_out["thm1_mismatches"] = mismatches
    diag_out["elapsed_sec"] = round(time.time() - t0, 1)
    results["e1_diag"] = diag_out
    atomic_write_json(OUT_PATH, results)
    print(f"E1-DIAG done in {time.time()-t0:.1f}s | Theorem 1 mismatches: {len(mismatches)}", flush=True)
    if mismatches:
        print("  WARNING Theorem 1 mismatches:", mismatches[:10], flush=True)

    # Build frozen pre-registration file from e1_diag + script 12's 9 original schedules ONLY
    s12 = json.loads(S12_PATH.read_text())["part1_interior_lr_sweep"]["tasks"]
    names_all = [x[0] for x in all65]
    orig9_names = [ORIG9_MAP[p] for p in ORIG9_MAP]
    test56_names = [n for n in names_all if n not in set(orig9_names)]

    log_ehi_all = {n: float(np.log10(max(sched_dict[n]["e_hi"]["mean"], 1e-12))) for n in names_all}
    log_lmin_all = {n: float(np.log10(max(sched_dict[n]["single_eps1.0"]["min_nz_median"], 1e-15))) for n in names_all}
    log_k90_all = {n: float(np.log10(max(sched_dict[n]["multi_enc"]["eps_1.00"]["k90_mean"], 1e-12))) for n in names_all}

    ehi_mu, ehi_sd = float(np.mean(list(log_ehi_all.values()))), float(np.std(list(log_ehi_all.values())))
    lmin_mu, lmin_sd = float(np.mean(list(log_lmin_all.values()))), float(np.std(list(log_lmin_all.values())))

    # P1: -log10(lambda_min+) (lower score => predicted lower MSE)
    # P2: -(z(log10 E_hi) + z(log10 lambda_min+)) (lower score => predicted lower MSE)
    p1_scores = {n: -log_lmin_all[n] for n in names_all}
    p2_scores = {
        n: -((log_ehi_all[n] - ehi_mu) / ehi_sd + (log_lmin_all[n] - lmin_mu) / lmin_sd)
        for n in names_all
    }

    # P3: OLS fitted STRICTLY on the 9 original schedules from script 12
    X9 = np.array(
        [[1.0, log_ehi_all[n], log_lmin_all[n], log_k90_all[n]] for n in orig9_names], dtype=np.float64
    )
    p3_models = {}
    for tkey in ["mackey_glass", "burgers_pde"]:
        y9 = np.array(
            [np.log10(s12[tkey]["schedules"][n]["test_500ep_10seeds"]["mean"]) for n in orig9_names],
            dtype=np.float64,
        )
        beta, _, _, _ = np.linalg.lstsq(X9, y9, rcond=None)
        preds = {
            n: float(beta[0] + beta[1] * log_ehi_all[n] + beta[2] * log_lmin_all[n] + beta[3] * log_k90_all[n])
            for n in names_all
        }
        p3_models[tkey] = {
            "features": ["intercept", "log10_Ehi_n6", "log10_lmin_eps1", "log10_k90_eps1"],
            "beta": [float(b) for b in beta],
            "predicted_log10_mse": preds,
        }

    prereg = {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "description": "Pre-registered out-of-sample predictors frozen BEFORE E1 training on the 56 unseen R=B=8 schedules.",
        "train_schedules_9": orig9_names,
        "test_schedules_56": test56_names,
        "decision_rule": {
            "upgrade_to_predictive": "Spearman rho >= 0.50 with 95% bootstrap CI > 0 on BOTH Mackey-Glass and Burgers PDE for P1 or P2",
            "task_dependent": "Satisfied on exactly one of the two tasks",
            "downgrade_to_descriptive": "Satisfied on neither task",
        },
        "normalization_all65_unsupervised": {
            "log10_Ehi_mean": ehi_mu,
            "log10_Ehi_std": ehi_sd,
            "log10_lmin_mean": lmin_mu,
            "log10_lmin_std": lmin_sd,
        },
        "P1_neg_log10_lmin_score": p1_scores,
        "P2_neg_zsum_ehi_lmin_score": p2_scores,
        "P3_ols9_models": p3_models,
    }
    atomic_write_json(PREREG_PATH, prereg)
    print(f"Pre-registration written to {PREREG_PATH}", flush=True)


# ==============================================================================
# PART E1-TRAIN: 56 unseen schedules x {MG, BG} LR-tuned + OOS evaluation
# ==============================================================================
def run_e1_train(results: dict) -> None:
    jax.config.update("jax_enable_x64", False)
    print("\n=== E1-TRAIN: LR-tuned 10-seed 500-epoch training on 56 unseen schedules ===", flush=True)
    t0 = time.time()
    prereg = json.loads(PREREG_PATH.read_text())
    s12 = json.loads(S12_PATH.read_text())["part1_interior_lr_sweep"]["tasks"]
    all65_map = {name: sched for name, _, sched in enumerate_all65()}
    test56 = prereg["test_schedules_56"]

    lrs = [0.008, 0.015, 0.03, 0.06, 0.15, 0.25, 0.40, 0.60, 0.90, 1.30, 1.80]
    e1_out = results.get("e1_train", {"lrs": lrs, "tasks": {}})
    e1_out["lrs_burgers_widened"] = lrs

    for task in [make_mackey_glass(), make_burgers_pde()]:
        tkey = task["name"]
        x_tr, y_tr = task["x_train"], task["y_train"]
        x_te, y_te = task["x_test"], task["y_test"]
        x_sub, y_sub, x_val, y_val = make_val_split(task)
        t_out = e1_out["tasks"].get(tkey, {"schedules": {}})
        s_out = t_out["schedules"]

        for idx, sname in enumerate(test56):
            if sname in s_out:
                continue
            ts = time.time()
            model = StandardDRUPQC(n_qubits=6, schedule=all65_map[sname], entangler="brickwall_cz")
            val_mses = train_reg_lrs_vmap_f32(model, x_sub, y_sub, x_val, y_val, lrs, epochs=250, n_seeds=5, seed_base=7100)
            val_means = [float(np.mean(val_mses[i])) for i in range(len(lrs))]
            best_i = int(np.argmin(val_means))
            best_lr = lrs[best_i]
            test_mses = train_reg_lrs_vmap_f32(model, x_tr, y_tr, x_te, y_te, [best_lr], epochs=500, n_seeds=10, seed_base=8100)[0]
            s_out[sname] = {
                "val_selected_lr": best_lr,
                "at_boundary": best_i in (0, len(lrs) - 1),
                "test_500ep_10seeds": summarize(test_mses),
            }
            print(
                f"  [{tkey:12s} {idx+1:2d}/56] {sname:15s} lr={best_lr:4.2f} "
                f"MSE={s_out[sname]['test_500ep_10seeds']['mean']:.6f} ({time.time()-ts:.1f}s)",
                flush=True,
            )
            if (idx + 1) % 8 == 0:
                t_out["schedules"] = s_out
                e1_out["tasks"][tkey] = t_out
                results["e1_train"] = e1_out
                atomic_write_json(OUT_PATH, results)

        # Evaluate frozen P1, P2, P3 on the 56 unseen schedules
        y_true = np.array([np.log10(s_out[n]["test_500ep_10seeds"]["mean"]) for n in test56], dtype=np.float64)
        rng = np.random.default_rng(12345)
        boot_idx = rng.integers(0, len(test56), size=(10000, len(test56)))
        eval_res = {}
        for pname, score_map in [
            ("P1_neg_log10_lmin", prereg["P1_neg_log10_lmin_score"]),
            ("P2_neg_zsum_ehi_lmin", prereg["P2_neg_zsum_ehi_lmin_score"]),
            ("P3_ols9", prereg["P3_ols9_models"][tkey]["predicted_log10_mse"]),
        ]:
            yp = np.array([score_map[n] for n in test56], dtype=np.float64)
            rho, pval = spearmanr(yp, y_true)
            brhos = [spearmanr(yp[bi], y_true[bi]).statistic for bi in boot_idx]
            top10_true = set(np.argsort(y_true)[:10].tolist())
            top10_pred = set(np.argsort(yp)[:10].tolist())
            eval_res[pname] = {
                "spearman_rho": float(rho),
                "p_value": float(pval),
                "ci95": [float(np.quantile(brhos, 0.025)), float(np.quantile(brhos, 0.975))],
                "top10_overlap": int(len(top10_true & top10_pred)),
            }

        # Combined ranking across all 65 schedules (56 new + 9 orig from script 12)
        all_mses = [(n, s_out[n]["test_500ep_10seeds"]["mean"]) for n in test56]
        for n in prereg["train_schedules_9"]:
            all_mses.append((n, s12[tkey]["schedules"][n]["test_500ep_10seeds"]["mean"]))
        all_mses.sort(key=lambda kv: kv[1])

        t_out["schedules"] = s_out
        t_out["oos_evaluation_56"] = eval_res
        t_out["top10_overall_65"] = [{"schedule": n, "mean_mse": float(m)} for n, m in all_mses[:10]]
        t_out["bottom5_overall_65"] = [{"schedule": n, "mean_mse": float(m)} for n, m in all_mses[-5:]]
        e1_out["tasks"][tkey] = t_out
        results["e1_train"] = e1_out
        atomic_write_json(OUT_PATH, results)
        print(f"  OOS Evaluation ({tkey}): {json.dumps(eval_res, indent=2)}", flush=True)
        print(f"  Top-5 overall ({tkey}): {t_out['top10_overall_65'][:5]}", flush=True)

    e1_out["elapsed_sec"] = round(time.time() - t0, 1)
    results["e1_train"] = e1_out
    atomic_write_json(OUT_PATH, results)


# ==============================================================================
# PART E2: Continuous epsilon sweep {0.02, 0.05, 0.10, 0.25, 0.50, 0.75, 1.0}
# ==============================================================================
def run_e2(results: dict) -> None:
    print("\n=== E2: Continuous Epsilon Sweep ===", flush=True)
    t0 = time.time()
    eps_list = [0.02, 0.05, 0.10, 0.25, 0.50, 0.75, 1.0]
    sched_names = ["B1_1x8", "B2_2x4", "B3_4x2", "R1_4_3_1", "R2_5_2_1", "P2_1_2_5", "B0_8_8"]
    lrs = [0.008, 0.015, 0.03, 0.06, 0.15, 0.25, 0.40, 0.60, 0.90, 1.30, 1.80]
    e2_out = results.get("e2_epsilon_sweep", {"eps_list": eps_list, "diagnostics": {}, "training": {}})

    # Phase A: Float64 diagnostics (E_hi[13,42], lambda_min+, grad variance) across eps
    jax.config.update("jax_enable_x64", True)
    x_grid = jnp.linspace(0.0, 2.0 * jnp.pi, 256, endpoint=False, dtype=jnp.float64)[:, None]
    x_grad = jax.random.uniform(jax.random.PRNGKey(303), (32, 6), minval=-np.pi, maxval=np.pi, dtype=jnp.float64)

    for eps in eps_list:
        ekey = f"eps_{eps:.2f}"
        if ekey in e2_out["diagnostics"]:
            continue
        e2_out["diagnostics"][ekey] = {}
        for sname in sched_names:
            model = StandardDRUPQC(n_qubits=6, schedule=SCHEDULES_8_8[sname], entangler="brickwall_cz")
            readout_jit = jax.jit(lambda enc, var: readout_zmean_f64(model, {"enc_angles": enc, "var_angles": var}, x_grid))
            grad_jit = jax.jit(
                jax.grad(
                    lambda enc, var: jnp.mean(readout_zmean_f64(model, {"enc_angles": enc, "var_angles": var}, x_grad))
                )
            )
            e_vals, g_vars = [], []
            for s in range(16):
                p = model.init_params(jax.random.PRNGKey(200 + s), init_scale=eps)
                enc = p["enc_angles"].astype(jnp.float64)
                var = p["var_angles"].astype(jnp.float64)
                y = np.asarray(readout_jit(enc, var))
                pwr = np.abs(np.fft.rfft(y)) ** 2
                tot = np.sum(pwr[1:43]) + 1e-30
                e_vals.append(100.0 * float(np.sum(pwr[13:43]) / tot))
                g = np.asarray(grad_jit(enc, var))
                g_vars.append(float(np.mean(g ** 2)))

            # Single-input lambda_min+ at this eps
            def psi_enc(enc_flat, var_a, x1):
                return statevector_f64(model, {"enc_angles": enc_flat.reshape(8, 6, 2), "var_angles": var_a}, x1)

            def qfim_one(enc_flat, var_a, x1):
                psi = psi_enc(enc_flat, var_a, x1)
                jr = jax.jacrev(lambda e: jnp.real(psi_enc(e, var_a, x1)))(enc_flat)
                ji = jax.jacrev(lambda e: jnp.imag(psi_enc(e, var_a, x1)))(enc_flat)
                J = jr + 1j * ji
                v = jnp.conj(J.T) @ psi
                F = 4.0 * jnp.real(jnp.conj(J.T) @ J - jnp.outer(v, jnp.conj(v)))
                return 0.5 * (F + F.T)

            qfim_batch = jax.jit(jax.vmap(qfim_one, in_axes=(None, None, 0)))
            min_nzs = []
            for s in range(4):
                p = model.init_params(jax.random.PRNGKey(500 + s), init_scale=eps)
                ef = p["enc_angles"].astype(jnp.float64).reshape(-1)
                va = p["var_angles"].astype(jnp.float64)
                xs = jax.random.uniform(jax.random.PRNGKey(600 + s), (4, 6), minval=-np.pi, maxval=np.pi, dtype=jnp.float64)
                Fs = np.asarray(qfim_batch(ef, va, xs))
                for xi in range(4):
                    ev = np.linalg.eigvalsh(Fs[xi])[::-1]
                    nz = ev[ev > 1e-10]
                    min_nzs.append(float(nz[-1]) if len(nz) else 0.0)

            e2_out["diagnostics"][ekey][sname] = {
                "e_hi_mean": float(np.mean(e_vals)),
                "e_hi_median": float(np.median(e_vals)),
                "grad_var_mean": float(np.mean(g_vars)),
                "lmin_median": float(np.median(min_nzs)),
            }
        print(
            f"  E2 diag {ekey}: 1x8 Ehi={e2_out['diagnostics'][ekey]['B1_1x8']['e_hi_mean']:.2f}% "
            f"5-2-1 Ehi={e2_out['diagnostics'][ekey]['R2_5_2_1']['e_hi_mean']:.2f}%",
            flush=True,
        )
        results["e2_epsilon_sweep"] = e2_out
        atomic_write_json(OUT_PATH, results)

    # Phase B: Float32 LR-tuned training on MG & BG across eps
    jax.config.update("jax_enable_x64", False)
    for task in [make_mackey_glass(), make_burgers_pde()]:
        tkey = task["name"]
        x_tr, y_tr = task["x_train"], task["y_train"]
        x_te, y_te = task["x_test"], task["y_test"]
        x_sub, y_sub, x_val, y_val = make_val_split(task)
        e2_out["training"].setdefault(tkey, {})

        for eps in eps_list:
            ekey = f"eps_{eps:.2f}"
            if ekey in e2_out["training"][tkey]:
                continue
            e2_out["training"][tkey][ekey] = {}
            for sname in sched_names:
                model = StandardDRUPQC(n_qubits=6, schedule=SCHEDULES_8_8[sname], entangler="brickwall_cz")
                val_mses = train_reg_lrs_vmap_f32(
                    model, x_sub, y_sub, x_val, y_val, lrs, epochs=250, n_seeds=5, seed_base=7200, init_scale=eps
                )
                best_i = int(np.argmin([float(np.mean(val_mses[i])) for i in range(len(lrs))]))
                best_lr = lrs[best_i]
                test_mses = train_reg_lrs_vmap_f32(
                    model, x_tr, y_tr, x_te, y_te, [best_lr], epochs=500, n_seeds=10, seed_base=8200, init_scale=eps
                )[0]
                e2_out["training"][tkey][ekey][sname] = {
                    "val_selected_lr": best_lr,
                    "at_boundary": best_i in (0, len(lrs) - 1),
                    "test_500ep_10seeds": summarize(test_mses),
                }
            r521 = paired_ratio_stats(
                e2_out["training"][tkey][ekey]["R2_5_2_1"]["test_500ep_10seeds"]["per_seed"],
                e2_out["training"][tkey][ekey]["B1_1x8"]["test_500ep_10seeds"]["per_seed"],
            )
            print(
                f"  E2 train {tkey:12s} {ekey}: 1x8={e2_out['training'][tkey][ekey]['B1_1x8']['test_500ep_10seeds']['mean']:.5f} "
                f"5-2-1={e2_out['training'][tkey][ekey]['R2_5_2_1']['test_500ep_10seeds']['mean']:.5f} "
                f"geo={r521['geom_mean_ratio']:.2f}x (p={r521['p_raw']:.4f})",
                flush=True,
            )
            results["e2_epsilon_sweep"] = e2_out
            atomic_write_json(OUT_PATH, results)

    e2_out["elapsed_sec"] = round(time.time() - t0, 1)
    results["e2_epsilon_sweep"] = e2_out
    atomic_write_json(OUT_PATH, results)


# ==============================================================================
# PART E3: LR-Tuned Discrete Bitstring PSR + Gradient SNR + Shots-to-Target
# ==============================================================================
def run_e3(results: dict) -> None:
    jax.config.update("jax_enable_x64", False)
    print("\n=== E3: LR-Tuned Discrete Bitstring PSR (S in {10, 25, 100}) + SNR + Shots-to-Target ===", flush=True)
    t0 = time.time()
    n_qubits = 6
    dim = 1 << n_qubits
    idx_bits = jnp.arange(dim, dtype=jnp.int32)
    z_mean_per_bitstring = jnp.mean(
        jnp.stack([jnp.where(((idx_bits >> (n_qubits - 1 - q)) & 1) == 0, 1.0, -1.0) for q in range(n_qubits)], axis=0),
        axis=0,
    ).astype(jnp.float32)

    def sample_zmean_from_probs(key, probs, shots: int):
        logp = jnp.log(jnp.maximum(probs, 1e-12))
        bits = jax.random.categorical(key, logp[None, :, :], axis=-1, shape=(shots, probs.shape[0]))
        return jnp.mean(z_mean_per_bitstring[bits], axis=0)

    task = make_mackey_glass()
    x_tr, y_tr = jnp.asarray(task["x_train"], dtype=jnp.float32), jnp.asarray(task["y_train"], dtype=jnp.float32)
    x_te, y_te = jnp.asarray(task["x_test"], dtype=jnp.float32), jnp.asarray(task["y_test"], dtype=jnp.float32)
    x_sub_np, y_sub_np, x_val_np, y_val_np = make_val_split(task)
    x_sub, y_sub = jnp.asarray(x_sub_np, dtype=jnp.float32), jnp.asarray(y_sub_np, dtype=jnp.float32)
    x_val, y_val = jnp.asarray(x_val_np, dtype=jnp.float32), jnp.asarray(y_val_np, dtype=jnp.float32)

    sched_names = ["B1_1x8", "B3_4x2", "R1_4_3_1", "R2_5_2_1", "P2_1_2_5"]
    lrs = [0.01, 0.03, 0.10, 0.25, 0.60, 1.00]
    shots_list = [10, 25, 100]
    epochs = 200
    bsz = 64
    n_enc = 8 * n_qubits * 2
    n_var = 8 * n_qubits * 3
    n_tot = n_enc + n_var  # 240
    eye_shift = jnp.eye(n_tot, dtype=jnp.float32) * (0.5 * jnp.pi)

    e3_out = results.get("e3_tuned_psr", {"lrs": lrs, "shots_list": shots_list, "by_shots": {}})

    for S in shots_list:
        skey = f"S{S}"
        if skey in e3_out["by_shots"] and len(e3_out["by_shots"][skey].get("schedules", {})) == len(sched_names):
            continue
        e3_out["by_shots"].setdefault(skey, {"schedules": {}, "contrasts_vs_1x8": {}})
        by_s = e3_out["by_shots"][skey]["schedules"]

        for sname in sched_names:
            if sname in by_s:
                continue
            ts = time.time()
            model = StandardDRUPQC(n_qubits=n_qubits, schedule=SCHEDULES_8_8[sname], entangler="brickwall_cz")

            def flat_to_params(flat):
                return {"enc_angles": flat[:n_enc].reshape(8, n_qubits, 2), "var_angles": flat[n_enc:].reshape(8, n_qubits, 3)}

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

            # 1. Initial gradient SNR across 10 seeds x 16 shot-noise draws on first 64 samples
            xb0, yb0 = x_tr[:bsz], y_tr[:bsz]

            def exact_grad_fn(f_in):
                return jax.grad(lambda f: jnp.mean((probs_fn(f, xb0) @ z_mean_per_bitstring - yb0) ** 2))(f_in)

            def snr_for_seed(sk):
                p0 = model.init_params(sk, init_scale=0.25)
                f0 = jnp.concatenate([p0["enc_angles"].reshape(-1), p0["var_angles"].reshape(-1)])
                g_ex = exact_grad_fn(f0)
                draw_keys = jax.random.split(jax.random.fold_in(sk, 99), 16)
                g_draws = jax.vmap(lambda dk: psr_grad_one_batch(f0, xb0, yb0, dk))(draw_keys)
                g_std = jnp.std(g_draws, axis=0)
                snr_per_p = jnp.abs(g_ex) / jnp.maximum(g_std, 1e-12)
                return jnp.mean(snr_per_p), jnp.median(snr_per_p), jnp.sqrt(jnp.mean(g_ex ** 2)) / jnp.sqrt(jnp.mean(g_std ** 2) + 1e-12)

            snr_res = jax.device_get(jax.jit(jax.vmap(snr_for_seed))(jax.random.split(jax.random.PRNGKey(9100), 10)))
            snr_summary = {
                "param_mean_snr": float(np.mean(snr_res[0])),
                "param_median_snr": float(np.mean(snr_res[1])),
                "l2_norm_snr": float(np.mean(snr_res[2])),
            }

            # 2. Validation LR selection (5 seeds, 200 epochs) & 10-seed test with 10-epoch trajectory
            def run_psr_train(x_in, y_in, x_ev, y_ev, lr_val: float, n_seeds: int, seed_base: int, record_curve: bool):
                n_in = len(y_in)
                n_batches = max(1, n_in // bsz)
                n_use = n_batches * bsz
                total_steps = epochs * n_batches
                lr_sched = optax.cosine_decay_schedule(lr_val, total_steps, alpha=0.05)
                optim = optax.chain(optax.clip_by_global_norm(2.0), optax.adam(lr_sched))

                def train_one(seed_key):
                    ik, lk = jax.random.split(seed_key)
                    p0 = model.init_params(ik, init_scale=0.25)
                    flat0 = jnp.concatenate([p0["enc_angles"].reshape(-1), p0["var_angles"].reshape(-1)])
                    ost0 = optim.init(flat0)

                    def ep_fn(carry, ek):
                        fl, ost = carry
                        pk, nk = jax.random.split(ek)
                        perm = jax.random.permutation(pk, n_in)[:n_use].reshape(n_batches, bsz)
                        bks = jax.random.split(nk, n_batches)

                        def batch_fn(bc, item):
                            fc, oc = bc
                            b_idx, bk = item
                            gf = psr_grad_one_batch(fc, x_in[b_idx], y_in[b_idx], bk)
                            upd, oc = optim.update(gf, oc, fc)
                            return (optax.apply_updates(fc, upd), oc), None

                        (fl, ost), _ = jax.lax.scan(batch_fn, (fl, ost), (perm, bks))
                        if record_curve:
                            ev_mse = jnp.mean((probs_fn(fl, x_ev) @ z_mean_per_bitstring - y_ev) ** 2)
                            return (fl, ost), ev_mse
                        return (fl, ost), None

                    (f_fin, _), curve = jax.lax.scan(ep_fn, (flat0, ost0), jax.random.split(lk, epochs))
                    fin_mse = jnp.mean((probs_fn(f_fin, x_ev) @ z_mean_per_bitstring - y_ev) ** 2)
                    return (fin_mse, curve) if record_curve else fin_mse

                keys = jax.random.split(jax.random.PRNGKey(seed_base), n_seeds)
                return jax.device_get(jax.jit(jax.vmap(train_one))(keys))

            val_means = {}
            for lr_v in lrs:
                vm = run_psr_train(x_sub, y_sub, x_val, y_val, lr_v, n_seeds=5, seed_base=4100, record_curve=False)
                val_means[str(lr_v)] = float(np.mean(vm))
            best_lr = min(lrs, key=lambda lv: val_means[str(lv)])
            fin_mses, curves = run_psr_train(x_tr, y_tr, x_te, y_te, best_lr, n_seeds=10, seed_base=4200, record_curve=True)
            curves = np.asarray(curves, dtype=np.float64)  # (10, 200)

            # Shots per epoch = n_batches * (2P + 1) * S * bsz (total circuit executions)
            n_batches_tr = len(y_tr) // bsz
            shots_per_epoch_total = n_batches_tr * (2 * n_tot + 1) * S * bsz
            stt = {}
            for thresh_label, thresh in [("2e-3", 2e-3), ("1e-3", 1e-3)]:
                ep_hits = []
                for s_i in range(curves.shape[0]):
                    hits = np.where(curves[s_i] <= thresh)[0]
                    ep_hits.append(int(hits[0] + 1) if len(hits) else None)
                reached = [e for e in ep_hits if e is not None]
                stt[thresh_label] = {
                    "n_reached_of_10": len(reached),
                    "epochs_per_seed": ep_hits,
                    "median_epochs_if_reached": float(np.median(reached)) if reached else None,
                    "median_total_shots_if_reached": float(np.median(reached) * shots_per_epoch_total) if reached else None,
                }

            by_s[sname] = {
                "snr": snr_summary,
                "val_curve": val_means,
                "val_selected_lr": best_lr,
                "test_200ep_10seeds": summarize(fin_mses),
                "shots_per_epoch_total": int(shots_per_epoch_total),
                "shots_to_target": stt,
            }
            print(
                f"  E3 {skey} {sname:9s} ({time.time()-ts:.1f}s): lr={best_lr:4.2f} "
                f"MSE={by_s[sname]['test_200ep_10seeds']['mean']:.5f} "
                f"L2-SNR={snr_summary['l2_norm_snr']:.3f} "
                f"hit<1e-3={stt['1e-3']['n_reached_of_10']}/10",
                flush=True,
            )
            e3_out["by_shots"][skey]["schedules"] = by_s
            results["e3_tuned_psr"] = e3_out
            atomic_write_json(OUT_PATH, results)

        # Paired Wilcoxon + Holm vs 1x8 for this S
        base_arr = by_s["B1_1x8"]["test_200ep_10seeds"]["per_seed"]
        others = [s for s in sched_names if s != "B1_1x8"]
        stats_list = [paired_ratio_stats(by_s[s]["test_200ep_10seeds"]["per_seed"], base_arr) for s in others]
        p_holms = holm_adjust([st["p_raw"] for st in stats_list])
        for s, st, ph in zip(others, stats_list, p_holms):
            st["p_holm"] = ph
            e3_out["by_shots"][skey]["contrasts_vs_1x8"][s] = st
        results["e3_tuned_psr"] = e3_out
        atomic_write_json(OUT_PATH, results)

    e3_out["elapsed_sec"] = round(time.time() - t0, 1)
    results["e3_tuned_psr"] = e3_out
    atomic_write_json(OUT_PATH, results)


# ==============================================================================
# PART E4: n=8 (R=B=8, P=320) LR-Tuned MG/BG + n=8 E_hi[13,52] + Theorem 1 Check
# ==============================================================================
def run_e4(results: dict) -> None:
    print("\n=== E4: n=8 (R=B=8, P=320) Diagnostics & LR-Tuned MG/BG ===", flush=True)
    t0 = time.time()
    sched_names = ["B1_1x8", "B2_2x4", "B3_4x2", "R1_4_3_1", "R2_5_2_1", "P2_1_2_5"]
    lrs = [0.008, 0.015, 0.03, 0.06, 0.15, 0.25, 0.40, 0.60, 0.90, 1.30, 1.80]
    e4_out = results.get("e4_n8_check", {"diagnostics_n8": {}, "training_n8": {}})

    # Phase A: n=8 float64 E_hi[13,52] and Theorem 1 single-x rank verification
    jax.config.update("jax_enable_x64", True)
    for sname in sched_names:
        if sname in e4_out["diagnostics_n8"]:
            continue
        ts = time.time()
        info = compute_diagnostics_for_schedule(
            SCHEDULES_8_8[sname],
            n=8,
            hi_max=52,
            n_spec_seeds=16,
            n_single_seeds=2,
            n_single_inputs=2,
            do_multi=False,
            do_eps025_single=False,
        )
        e4_out["diagnostics_n8"][sname] = info
        print(
            f"  E4 n=8 diag {sname:9s} ({time.time()-ts:.1f}s): thm1={info['thm1_cap']} "
            f"num={info['single_eps1.0']['unique_ranks']} Ehi[13,52]={info['e_hi']['mean']:.2f}% "
            f"lmin+={info['single_eps1.0']['min_nz_median']:.2e}",
            flush=True,
        )
        results["e4_n8_check"] = e4_out
        atomic_write_json(OUT_PATH, results)

    # Phase B: n=8 float32 LR-tuned MG & BG
    jax.config.update("jax_enable_x64", False)
    for task in [make_mackey_glass(), make_burgers_pde()]:
        tkey = task["name"]
        x_tr, y_tr = task["x_train"], task["y_train"]
        x_te, y_te = task["x_test"], task["y_test"]
        x_sub, y_sub, x_val, y_val = make_val_split(task)
        e4_out["training_n8"].setdefault(tkey, {"schedules": {}, "contrasts_vs_1x8": {}})
        s_out = e4_out["training_n8"][tkey]["schedules"]

        for sname in sched_names:
            if sname in s_out:
                continue
            ts = time.time()
            model = StandardDRUPQC(n_qubits=8, schedule=SCHEDULES_8_8[sname], entangler="brickwall_cz")
            val_mses = train_reg_lrs_vmap_f32(model, x_sub, y_sub, x_val, y_val, lrs, epochs=250, n_seeds=5, seed_base=7400)
            best_i = int(np.argmin([float(np.mean(val_mses[i])) for i in range(len(lrs))]))
            best_lr = lrs[best_i]
            test_mses = train_reg_lrs_vmap_f32(model, x_tr, y_tr, x_te, y_te, [best_lr], epochs=500, n_seeds=10, seed_base=8400)[0]
            s_out[sname] = {
                "val_selected_lr": best_lr,
                "at_boundary": best_i in (0, len(lrs) - 1),
                "test_500ep_10seeds": summarize(test_mses),
            }
            print(
                f"  E4 n=8 {tkey:12s} {sname:9s} ({time.time()-ts:.1f}s): lr={best_lr:4.2f} "
                f"MSE={s_out[sname]['test_500ep_10seeds']['mean']:.6f}",
                flush=True,
            )
            results["e4_n8_check"] = e4_out
            atomic_write_json(OUT_PATH, results)

        base_arr = s_out["B1_1x8"]["test_500ep_10seeds"]["per_seed"]
        others = [s for s in sched_names if s != "B1_1x8"]
        stats_list = [paired_ratio_stats(s_out[s]["test_500ep_10seeds"]["per_seed"], base_arr) for s in others]
        p_holms = holm_adjust([st["p_raw"] for st in stats_list])
        for s, st, ph in zip(others, stats_list, p_holms):
            st["p_holm"] = ph
            e4_out["training_n8"][tkey]["contrasts_vs_1x8"][s] = st
        results["e4_n8_check"] = e4_out
        atomic_write_json(OUT_PATH, results)

    e4_out["elapsed_sec"] = round(time.time() - t0, 1)
    results["e4_n8_check"] = e4_out
    atomic_write_json(OUT_PATH, results)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--parts", default="e1diag", help="Comma-separated: e1diag,e1train,e2,e3,e4")
    args = parser.parse_args()
    parts = [p.strip() for p in args.parts.split(",") if p.strip()]
    results = load_existing()

    for part in parts:
        if part == "e1diag":
            run_e1_diag(results)
        elif part == "e1train":
            run_e1_train(results)
        elif part == "e2":
            run_e2(results)
        elif part == "e3":
            run_e3(results)
        elif part == "e4":
            run_e4(results)
        else:
            raise ValueError(f"Unknown part: {part}")


if __name__ == "__main__":
    main()
