#!/usr/bin/env python3
"""Joint Depth-Width Scaling Audit (n in {4, 6, 8, 10, 12}, R = B = n).

Directly tests the core scaling hypothesis across 5 canonical schedules at every (n, L=n):
  1. B0_seq  : [(n, n)]                        (Sequential)
  2. B1_unif : [(1, 1)] * n                    (Literature Default Uniform Interleaving)
  3. B3_half : [(n//2, n//2), (n-n//2, n-n//2)](Two-Stage Equal Split)
  4. P_asc   : exact ascending mirror          (1-1-2, 1-2-3, 1-2-5, 1-3-6, 1-2-3-6; thickest tail)
  5. R_taper : geometric tapered funnel        (2-1-1, 3-2-1, 5-2-1, 6-3-1, 6-3-2-1; tail locked at 1u1b)

Measures:
  Part A: Joint scaling gradient RMS & exponential decay slopes beta (init=0.25 & init=1.0,
          local z0 & z_mean, brickwall_cz): aggregate enc/var RMS, tail-layer u_{L-1} RMS
          (overall & in-lightcone q=0), head-layer u_0 RMS, and Meyer-Wallach entanglement Q.
  Part B: Exact QFIM effective rank & condition number k90 across n in {4, 6, 8} (L = n).
  Part C: Direct n=10, L=10 (500-param) training comparison on mackey_glass & burgers_pde (5 seeds).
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

from dru_pqc.schedules import format_schedule
from dru_pqc.circuit import StandardDRUPQC
from dru_pqc.tasks import make_mackey_glass, make_burgers_pde

jax.config.update("jax_default_matmul_precision", "highest")

TAPER_MAP = {
    4:  [(2, 2), (1, 1), (1, 1)],
    6:  [(3, 3), (2, 2), (1, 1)],
    8:  [(5, 5), (2, 2), (1, 1)],
    10: [(6, 6), (3, 3), (1, 1)],
    12: [(6, 6), (3, 3), (2, 2), (1, 1)],
}


def get_schedules_for_n(n: int) -> dict:
    taper = TAPER_MAP[n]
    asc = list(reversed(taper))
    assert sum(u for u, _ in taper) == n and sum(b for _, b in taper) == n
    assert taper[-1] == (1, 1)
    return {
        "B0_seq":  [(n, n)],
        "B1_unif": [(1, 1)] * n,
        "B3_half": [(n // 2, n // 2), (n - n // 2, n - n // 2)],
        "P_asc":   asc,
        "R_taper": taper,
    }


def atomic_write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    tmp.replace(path)


def meyer_wallach_q(psi_batch: jnp.ndarray, n: int) -> jnp.ndarray:
    bsz = psi_batch.shape[0]
    purity_sum = jnp.zeros((bsz,), dtype=jnp.float32)
    for q in range(n):
        left = 1 << q
        right = 1 << (n - 1 - q)
        t = psi_batch.reshape(bsz, left, 2, right).transpose(0, 2, 1, 3).reshape(bsz, 2, left * right)
        rho = jnp.einsum("bia,bja->bij", t, jnp.conj(t))
        purity_sum = purity_sum + jnp.real(jnp.einsum("bij,bji->b", rho, rho))
    return 2.0 * (1.0 - purity_sum / n)


def _qfim_stats(F: np.ndarray) -> dict:
    F = 0.5 * (F + F.T)
    eigs = np.maximum(np.linalg.eigvalsh(F), 0.0)
    tr = float(eigs.sum())
    if tr <= 1e-12:
        return {"trace": 0.0, "eff_rank": 0.0, "kappa_90": float("inf")}
    p = eigs / tr
    p_nz = p[p > 1e-12]
    eff_rank = float(np.exp(-np.sum(p_nz * np.log(p_nz))))
    desc = np.sort(eigs)[::-1]
    k90 = min(int(np.searchsorted(np.cumsum(desc) / tr, 0.90)), len(desc) - 1)
    kappa_90 = float(desc[0] / max(desc[k90], 1e-12))
    return {"trace": tr, "eff_rank": eff_rank, "kappa_90": kappa_90}


def part_a_joint_scaling(readout_mode="z0", init_scale=0.25, entangler="brickwall_cz", n_list=(4, 6, 8, 10, 12), n_seeds=16):
    print(f"\n=== PART A: Joint Depth-Width Scaling (R=B=n, {entangler}, {readout_mode}, init={init_scale}, n={list(n_list)}) ===", flush=True)
    sched_names = ["B0_seq", "B1_unif", "B3_half", "P_asc", "R_taper"]
    per_n = {sn: {} for sn in sched_names}

    for n in n_list:
        scheds = get_schedules_for_n(n)
        x_batch = jax.random.uniform(jax.random.PRNGKey(100 + n), (16, n), minval=-jnp.pi, maxval=jnp.pi)
        keys = jax.random.split(jax.random.PRNGKey(2000 + n), n_seeds)
        for sn in sched_names:
            sched = scheds[sn]
            m = StandardDRUPQC(n_qubits=n, schedule=sched, entangler=entangler)

            def one_seed(k):
                p = m.init_params(k, init_scale=init_scale)
                g = jax.grad(lambda pp: jnp.mean(m.readout(pp, x_batch, mode=readout_mode)))(p)
                ge = g["enc_angles"]
                gv = g["var_angles"]
                psi = m.statevector_batch(p, x_batch)
                q_mw = jnp.mean(meyer_wallach_q(psi, n))
                return (
                    jnp.mean(ge ** 2),
                    jnp.mean(gv ** 2),
                    jnp.mean(ge[-1, :, :] ** 2),
                    jnp.mean(ge[-1, 0, :] ** 2),
                    jnp.mean(ge[0, 0, :] ** 2),
                    jnp.mean(gv[-1, 0, :] ** 2),
                    q_mw,
                )

            ev, vv, ut_all, ut_q0, uh_q0, bt_q0, q_mw = jax.device_get(jax.jit(jax.vmap(one_seed))(keys))
            per_n[sn][str(n)] = {
                "schedule": format_schedule(sched),
                "enc_rms": round(float(np.sqrt(np.mean(ev))), 6),
                "var_rms": round(float(np.sqrt(np.mean(vv))), 6),
                "tail_u_rms": round(float(np.sqrt(np.mean(ut_all))), 6),
                "tail_u_q0_rms": round(float(np.sqrt(np.mean(ut_q0))), 6),
                "head_u_q0_rms": round(float(np.sqrt(np.mean(uh_q0))), 6),
                "tail_b_q0_rms": round(float(np.sqrt(np.mean(bt_q0))), 6),
                "enc_var": float(np.mean(ev)),
                "var_var": float(np.mean(vv)),
                "tail_u_q0_var": float(np.mean(ut_q0)),
                "MW_Q": round(float(np.mean(q_mw)), 4),
            }
        row = " | ".join(
            f"{sn}:enc={per_n[sn][str(n)]['enc_rms']:.4f}/uTailQ0={per_n[sn][str(n)]['tail_u_q0_rms']:.4f}"
            for sn in sched_names
        )
        print(f"  n=L={n:2d} | {row}", flush=True)

    ns = np.array(n_list, dtype=np.float64)
    summary = {}
    print(f"--- Fitted Decay Exponents beta in Var(g) ~ 2^(-beta * n) ({readout_mode}, init={init_scale}) ---", flush=True)
    for sn in sched_names:
        ev = np.array([per_n[sn][str(n)]["enc_var"] for n in n_list])
        vv = np.array([per_n[sn][str(n)]["var_var"] for n in n_list])
        ut = np.array([per_n[sn][str(n)]["tail_u_q0_var"] for n in n_list])
        be = float(-np.polyfit(ns, np.log2(np.maximum(ev, 1e-30)), 1)[0])
        bv = float(-np.polyfit(ns, np.log2(np.maximum(vv, 1e-30)), 1)[0])
        bt = float(-np.polyfit(ns, np.log2(np.maximum(ut, 1e-30)), 1)[0])
        last = per_n[sn][str(n_list[-1])]
        summary[sn] = {
            "beta_enc": round(be, 3),
            "beta_var": round(bv, 3),
            "beta_tail_u_q0": round(bt, 3),
            "n12_enc_rms": last["enc_rms"],
            "n12_var_rms": last["var_rms"],
            "n12_tail_u_q0_rms": last["tail_u_q0_rms"],
            "n12_MW_Q": last["MW_Q"],
        }
        print(
            f"  {sn:8s} | beta(enc/var/uTailQ0)={be:5.3f}/{bv:5.3f}/{bt:5.3f} | "
            f"n=12: enc={last['enc_rms']:.5f} var={last['var_rms']:.5f} uTailQ0={last['tail_u_q0_rms']:.5f} MW_Q={last['MW_Q']:.4f}",
            flush=True,
        )
    return {"per_n": per_n, "summary": summary}


def part_b_joint_qfim(init_scale=0.25, n_list=(4, 6, 8), n_seeds=8):
    print(f"\n=== PART B: Joint Scaling Exact QFIM (R=B=n, brickwall_cz, init={init_scale}, n={list(n_list)}) ===", flush=True)
    sched_names = ["B0_seq", "B1_unif", "B3_half", "P_asc", "R_taper"]
    out = {}
    for n in n_list:
        out[str(n)] = {}
        scheds = get_schedules_for_n(n)
        x_probe = jax.random.uniform(jax.random.PRNGKey(777 + n), (6, n), minval=-jnp.pi, maxval=jnp.pi)
        print(f"--- n = L = {n} (params = {5 * n * n}) ---", flush=True)
        for sn in sched_names:
            m = StandardDRUPQC(n_qubits=n, schedule=scheds[sn], entangler="brickwall_cz")
            n_enc = m.R * n * 2

            def flat_to_p(th):
                return {"enc_angles": th[:n_enc].reshape(m.R, n, 2), "var_angles": th[n_enc:].reshape(m.B, n, 3)}

            @jax.jit
            def calc_F(th):
                def psi_ri(t, xi):
                    psi = m.statevector_batch(flat_to_p(t), xi[None, :])[0]
                    return jnp.concatenate([jnp.real(psi), jnp.imag(psi)], axis=0)
                def one_F(xi):
                    psi = m.statevector_batch(flat_to_p(th), xi[None, :])[0]
                    J = jax.jacrev(psi_ri)(th, xi)
                    dim = 1 << n
                    dpsi = J[:dim, :] + 1j * J[dim:, :]
                    ov = jnp.conj(psi) @ dpsi
                    return 4.0 * jnp.real(jnp.conj(dpsi).T @ dpsi - jnp.outer(jnp.conj(ov), ov))
                return jnp.mean(jax.vmap(one_F)(x_probe), axis=0)

            fr, er, ek = [], [], []
            for s in range(n_seeds):
                p = m.init_params(jax.random.PRNGKey(3000 + s), init_scale=init_scale)
                th = jnp.concatenate([p["enc_angles"].ravel(), p["var_angles"].ravel()])
                F_np = np.asarray(jax.device_get(calc_F(th)), dtype=np.float64)
                sf = _qfim_stats(F_np)
                se = _qfim_stats(F_np[:n_enc, :n_enc])
                fr.append(sf["eff_rank"]); er.append(se["eff_rank"]); ek.append(se["kappa_90"])
            out[str(n)][sn] = {
                "schedule": format_schedule(scheds[sn]),
                "FULL_r_eff": round(float(np.mean(fr)), 2),
                "ENC_r_eff": round(float(np.mean(er)), 2),
                "ENC_k90": round(float(np.mean(ek)), 2),
            }
            r = out[str(n)][sn]
            print(f"  {sn:8s} ({r['schedule']:20s}) | FULL_r_eff={r['FULL_r_eff']:6.2f} | ENC_r_eff={r['ENC_r_eff']:6.2f} | ENC_k90={r['ENC_k90']:5.2f}", flush=True)
    return out


def part_c_deep_n10_training(n_seeds=5, epochs=150, batch_size=64, lr=0.025):
    n = 10
    scheds = get_schedules_for_n(n)
    out = {}
    for task in [make_mackey_glass(), make_burgers_pde()]:
        print(f"\n=== PART C: Deep Joint-Scaled Training (n=10, L=10, 500Q) on {task['name']} ({n_seeds} seeds) ===", flush=True)
        x_tr = jnp.asarray(task["x_train"]); y_tr = jnp.asarray(task["y_train"])
        x_te = jnp.asarray(task["x_test"]);  y_te = jnp.asarray(task["y_test"])
        n_tr = len(y_tr)
        n_batches = max(1, n_tr // batch_size)
        n_use = n_batches * batch_size
        total_steps = max(2, epochs * n_batches)

        out[task["name"]] = {}
        for sn in ["B0_seq", "B1_unif", "B3_half", "P_asc", "R_taper"]:
            m = StandardDRUPQC(n_qubits=n, schedule=scheds[sn], entangler="brickwall_cz")
            optim = optax.chain(optax.clip_by_global_norm(2.0), optax.adam(optax.cosine_decay_schedule(lr, total_steps, alpha=0.05)))

            def train_one(seed_key):
                ik, lk = jax.random.split(seed_key)
                params = m.init_params(ik, init_scale=0.25)
                ost = optim.init(params)
                def ep_fn(carry, ek):
                    p, o = carry
                    perm = jax.random.permutation(ek, n_tr)[:n_use].reshape(n_batches, batch_size)
                    def bf(bc, bidx):
                        pp, oo = bc
                        xb, yb = x_tr[bidx], y_tr[bidx]
                        _, g = jax.value_and_grad(lambda pp_in: jnp.mean((m.readout(pp_in, xb, mode="z_mean") - yb) ** 2))(pp)
                        gn = optax.global_norm(g)
                        u, oo = optim.update(g, oo, pp)
                        return (optax.apply_updates(pp, u), oo), gn
                    (p, o), gns = jax.lax.scan(bf, (p, o), perm)
                    te_mse = jnp.mean((m.readout(p, x_te, mode="z_mean") - y_te) ** 2)
                    return (p, o), (te_mse, jnp.mean(gns))
                (fp, _), (mses, gns) = jax.lax.scan(ep_fn, (params, ost), jax.random.split(lk, epochs))
                pred = m.readout(fp, x_te, mode="z_mean")
                r2 = 1.0 - jnp.sum((pred - y_te) ** 2) / (jnp.sum((y_te - jnp.mean(y_te)) ** 2) + 1e-12)
                return mses[19], mses[-1], r2, gns[0]

            t0 = time.monotonic()
            keys = jax.random.split(jax.random.PRNGKey(9000), n_seeds)
            e20, fin, r2, g1 = jax.device_get(jax.jit(jax.vmap(train_one))(keys))
            out[task["name"]][sn] = {
                "schedule": format_schedule(scheds[sn]),
                "ep20_mse_mean": round(float(np.mean(e20)), 5),
                "final_mse_mean": round(float(np.mean(fin)), 5),
                "final_mse_std": round(float(np.std(fin)), 5),
                "final_r2_mean": round(float(np.mean(r2)), 4),
                "ep1_grad_norm": round(float(np.mean(g1)), 5),
                "elapsed_sec": round(time.monotonic() - t0, 1),
            }
            r = out[task["name"]][sn]
            print(
                f"  {sn:8s} ({r['schedule']:18s}) | ep20={r['ep20_mse_mean']:.5f} | "
                f"final={r['final_mse_mean']:.5f}±{r['final_mse_std']:.5f} (R2={r['final_r2_mean']:.4f}) | g1={r['ep1_grad_norm']:.4f} [{r['elapsed_sec']}s]",
                flush=True,
            )
    return out


def main():
    t0 = time.monotonic()
    print("JAX devices:", jax.devices(), flush=True)
    out_path = ROOT / "runs" / "05_joint_depth_width_scaling.json"
    res = {}
    res["part_a_z0_is025"] = part_a_joint_scaling("z0", init_scale=0.25, n_list=(4, 6, 8, 10, 12), n_seeds=16)
    atomic_write_json(out_path, res)
    res["part_a_zmean_is025"] = part_a_joint_scaling("z_mean", init_scale=0.25, n_list=(4, 6, 8, 10, 12), n_seeds=16)
    atomic_write_json(out_path, res)
    res["part_a_z0_is100"] = part_a_joint_scaling("z0", init_scale=1.00, n_list=(4, 6, 8, 10, 12), n_seeds=16)
    atomic_write_json(out_path, res)
    res["part_b_qfim_is025"] = part_b_joint_qfim(init_scale=0.25, n_list=(4, 6, 8), n_seeds=8)
    atomic_write_json(out_path, res)
    res["part_c_n10_L10_training"] = part_c_deep_n10_training(n_seeds=5, epochs=150)
    res["elapsed_sec"] = round(time.monotonic() - t0, 1)
    atomic_write_json(out_path, res)
    print(f"\nALL JOINT SCALING COMPLETED in {res['elapsed_sec']}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
