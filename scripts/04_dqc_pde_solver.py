#!/usr/bin/env python3
"""True Physics-Informed Differentiable Quantum Circuit (DQC, Kyriienko et al. PRA 2021).

ZERO supervised interior solution labels during training!
Solves differential equations purely via JAX automatic differentiation of the quantum circuit:
  1. Nonlinear Multi-Frequency Riccati ODE: du/dx + 2 u^2 = f(x), u(0) = u*(0)
     with exact multi-frequency solution u*(x) = 0.45 sin(2pi x) + 0.25 cos(6pi x) - 0.15 sin(10pi x).
  2. 1D Viscous Burgers Nonlinear PDE: u_t + u u_x - nu u_xx = 0 (nu=0.05)
     with IC u(x,0) = -0.7 sin(pi x) and periodic BC u(-1,t)=u(1,t) using 2nd-order autodiff!

Compares all 6 core schedules (10 seeds each, GPU-fused vmap+scan) + logs full gradient dynamics.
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

from dru_pqc.schedules import SCHEDULES_8_8, format_schedule
from dru_pqc.circuit import StandardDRUPQC

jax.config.update("jax_default_matmul_precision", "highest")

CORE6 = ["B0_8_8", "B1_1x8", "B3_4x2", "P2_1_2_5", "R1_4_3_1", "R2_5_2_1"]


def atomic_write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    tmp.replace(path)


def run_dqc_nonlinear_ode(n_qubits=6, n_seeds=10, epochs=400, lr=0.02):
    print(f"\n=== DQC-1: Nonlinear Multi-Frequency Riccati ODE (n={n_qubits}, ZERO interior labels, {n_seeds} seeds) ===", flush=True)
    # Exact target u*(x) on x in [0, 1]
    def u_exact(x):
        return 0.45 * jnp.sin(2.0 * jnp.pi * x) + 0.25 * jnp.cos(6.0 * jnp.pi * x) - 0.15 * jnp.sin(10.0 * jnp.pi * x)

    def du_exact(x):
        return (
            0.45 * 2.0 * jnp.pi * jnp.cos(2.0 * jnp.pi * x)
            - 0.25 * 6.0 * jnp.pi * jnp.sin(6.0 * jnp.pi * x)
            - 0.15 * 10.0 * jnp.pi * jnp.cos(10.0 * jnp.pi * x)
        )

    # Collocation points (unlabeled!) + dense test grid
    x_col = jnp.linspace(0.0, 1.0, 64, endpoint=False)
    f_col = du_exact(x_col) + 2.0 * (u_exact(x_col) ** 2)
    u0_bc = float(u_exact(0.0))

    x_te = jnp.linspace(0.0, 1.0, 256, endpoint=False)
    y_te = u_exact(x_te)

    out = {}
    for sname in CORE6:
        model = StandardDRUPQC(n_qubits=n_qubits, schedule=SCHEDULES_8_8[sname], entangler="brickwall_cz")
        lr_sched = optax.cosine_decay_schedule(lr, epochs, alpha=0.05)
        optim = optax.chain(optax.clip_by_global_norm(2.0), optax.adam(lr_sched))

        def u_scalar(p, x_s):
            # Map x in [0, 1] -> angle in [0, 2pi]
            return model.readout(p, jnp.array([[2.0 * jnp.pi * x_s]]), mode="z_mean")[0]

        du_dx_scalar = jax.grad(u_scalar, argnums=1)

        def pde_loss(p):
            u_vals = jax.vmap(lambda xs: u_scalar(p, xs))(x_col)
            du_vals = jax.vmap(lambda xs: du_dx_scalar(p, xs))(x_col)
            # Normalize residual scale by (2pi)^2 so loss & BC are balanced
            res = (du_vals + 2.0 * u_vals ** 2 - f_col) / (2.0 * jnp.pi)
            bc = u_scalar(p, jnp.float32(0.0)) - u0_bc
            return jnp.mean(res ** 2) + 5.0 * (bc ** 2)

        def train_one(seed_key):
            params = model.init_params(seed_key, init_scale=0.25)
            opt_state = optim.init(params)

            def step_fn(carry, _):
                p, ost = carry
                loss, grad = jax.value_and_grad(pde_loss)(p)
                gn = optax.global_norm(grad)
                upd, ost = optim.update(grad, ost, p)
                p = optax.apply_updates(p, upd)
                u_pred = model.readout(p, (2.0 * jnp.pi * x_te)[:, None], mode="z_mean")
                sol_mse = jnp.mean((u_pred - y_te) ** 2)
                return (p, ost), (loss, sol_mse, gn)

            (fp, _), (ploss, smse, gns) = jax.lax.scan(step_fn, (params, opt_state), None, length=epochs)
            u_pred = model.readout(fp, (2.0 * jnp.pi * x_te)[:, None], mode="z_mean")
            ss_tot = jnp.sum((y_te - jnp.mean(y_te)) ** 2) + 1e-12
            r2 = 1.0 - jnp.sum((u_pred - y_te) ** 2) / ss_tot
            return ploss[-1], smse[49], smse[-1], r2, gns[0]

        t0 = time.monotonic()
        keys = jax.random.split(jax.random.PRNGKey(7000), n_seeds)
        pl, e50, fin, r2, g1 = jax.device_get(jax.jit(jax.vmap(train_one))(keys))
        out[sname] = {
            "schedule": format_schedule(SCHEDULES_8_8[sname]),
            "final_pde_residual_mean": round(float(np.mean(pl)), 5),
            "ep50_sol_mse_mean": round(float(np.mean(e50)), 5),
            "final_sol_mse_mean": round(float(np.mean(fin)), 5),
            "final_sol_mse_std": round(float(np.std(fin)), 5),
            "final_sol_r2_mean": round(float(np.mean(r2)), 4),
            "ep1_grad_norm": round(float(np.mean(g1)), 4),
            "elapsed_sec": round(time.monotonic() - t0, 1),
        }
        r = out[sname]
        print(
            f"  {sname:10s} | pde_res={r['final_pde_residual_mean']:.5f} | ep50_mse={r['ep50_sol_mse_mean']:.5f} | "
            f"final_sol_mse={r['final_sol_mse_mean']:.5f}±{r['final_sol_mse_std']:.5f} (R2={r['final_sol_r2_mean']:.4f}) | g1={r['ep1_grad_norm']:.3f} [{r['elapsed_sec']}s]",
            flush=True,
        )
    return out


def run_dqc_burgers_pde(n_qubits=6, n_seeds=10, epochs=300, lr=0.02):
    print(f"\n=== DQC-2: True 2D Viscous Burgers PDE Solver (u_t + u u_x = nu u_xx, ZERO interior labels, {n_seeds} seeds) ===", flush=True)
    nu = 0.05
    # Reference numerical solution for evaluation ONLY (never seen during training!)
    nx, nt = 64, 200
    xg = np.linspace(-1.0, 1.0, nx, endpoint=False)
    dx = 2.0 / nx
    dt = 1.0 / nt
    sub = 20
    u = -0.7 * np.sin(np.pi * xg)
    sol = np.zeros((nt + 1, nx), dtype=np.float64)
    sol[0] = u
    for k in range(1, nt + 1):
        for _ in range(sub):
            ux = (np.roll(u, -1) - np.roll(u, 1)) / (2.0 * dx)
            uxx = (np.roll(u, -1) - 2.0 * u + np.roll(u, 1)) / (dx * dx)
            u = u + (dt / sub) * (-u * ux + nu * uxx)
        sol[k] = u

    tg = np.linspace(0.0, 1.0, nt + 1)
    TT, XX = np.meshgrid(tg, xg, indexing="ij")
    rng = np.random.default_rng(123)
    te_idx = rng.choice(TT.size, size=512, replace=False)
    xt_te = jnp.asarray(np.stack([XX.ravel()[te_idx], TT.ravel()[te_idx]], axis=-1), dtype=jnp.float32)
    u_te = jnp.asarray(sol.ravel()[te_idx], dtype=jnp.float32)

    # Unlabeled collocation points in [-1, 1] x [0, 1] + IC points (t=0) + periodic BC points (x=-1 vs x=1)
    xc = jnp.asarray(rng.uniform(-1.0, 1.0, size=128), dtype=jnp.float32)
    tc = jnp.asarray(rng.uniform(0.0, 1.0, size=128), dtype=jnp.float32)
    x_ic = jnp.linspace(-1.0, 1.0, 48, endpoint=False)
    u_ic = -0.7 * jnp.sin(jnp.pi * x_ic)
    t_bc = jnp.linspace(0.0, 1.0, 32)

    out = {}
    for sname in CORE6:
        model = StandardDRUPQC(n_qubits=n_qubits, schedule=SCHEDULES_8_8[sname], entangler="brickwall_cz")
        lr_sched = optax.cosine_decay_schedule(lr, epochs, alpha=0.05)
        optim = optax.chain(optax.clip_by_global_norm(2.0), optax.adam(lr_sched))

        def u_fn(p, x_s, t_s):
            # Map x in [-1, 1] -> [-pi, pi] (naturally 2-periodic in x!), t in [0, 1] -> [-pi/2, pi/2]
            inp = jnp.array([[jnp.pi * x_s, jnp.pi * (t_s - 0.5)]])
            return model.readout(p, inp, mode="z_mean")[0]

        du_dx = jax.grad(u_fn, argnums=1)
        du_dt = jax.grad(u_fn, argnums=2)
        d2u_dx2 = jax.grad(du_dx, argnums=1)

        def pde_loss(p):
            def res_one(x_s, t_s):
                uv = u_fn(p, x_s, t_s)
                ut = du_dt(p, x_s, t_s)
                ux = du_dx(p, x_s, t_s)
                uxx = d2u_dx2(p, x_s, t_s)
                return ut + uv * ux - nu * uxx

            res = jax.vmap(res_one)(xc, tc)
            ic_pred = jax.vmap(lambda xs: u_fn(p, xs, jnp.float32(0.0)))(x_ic)
            bc_diff = jax.vmap(lambda ts: u_fn(p, jnp.float32(-1.0), ts) - u_fn(p, jnp.float32(1.0), ts))(t_bc)
            return jnp.mean(res ** 2) + 5.0 * jnp.mean((ic_pred - u_ic) ** 2) + 2.0 * jnp.mean(bc_diff ** 2)

        def eval_sol(p):
            inp = jnp.stack([jnp.pi * xt_te[:, 0], jnp.pi * (xt_te[:, 1] - 0.5)], axis=-1)
            pred = model.readout(p, inp, mode="z_mean")
            mse = jnp.mean((pred - u_te) ** 2)
            r2 = 1.0 - jnp.sum((pred - u_te) ** 2) / (jnp.sum((u_te - jnp.mean(u_te)) ** 2) + 1e-12)
            return mse, r2

        def train_one(seed_key):
            params = model.init_params(seed_key, init_scale=0.25)
            opt_state = optim.init(params)

            def step_fn(carry, _):
                p, ost = carry
                loss, grad = jax.value_and_grad(pde_loss)(p)
                gn = optax.global_norm(grad)
                upd, ost = optim.update(grad, ost, p)
                p = optax.apply_updates(p, upd)
                smse, _ = eval_sol(p)
                return (p, ost), (loss, smse, gn)

            (fp, _), (ploss, smse, gns) = jax.lax.scan(step_fn, (params, opt_state), None, length=epochs)
            fin_mse, fin_r2 = eval_sol(fp)
            return ploss[-1], smse[49], fin_mse, fin_r2, gns[0]

        t0 = time.monotonic()
        keys = jax.random.split(jax.random.PRNGKey(8000), n_seeds)
        pl, e50, fin, r2, g1 = jax.device_get(jax.jit(jax.vmap(train_one))(keys))
        out[sname] = {
            "schedule": format_schedule(SCHEDULES_8_8[sname]),
            "final_pde_residual_mean": round(float(np.mean(pl)), 5),
            "ep50_sol_mse_mean": round(float(np.mean(e50)), 5),
            "final_sol_mse_mean": round(float(np.mean(fin)), 5),
            "final_sol_mse_std": round(float(np.std(fin)), 5),
            "final_sol_r2_mean": round(float(np.mean(r2)), 4),
            "ep1_grad_norm": round(float(np.mean(g1)), 4),
            "elapsed_sec": round(time.monotonic() - t0, 1),
        }
        r = out[sname]
        print(
            f"  {sname:10s} | pde_res={r['final_pde_residual_mean']:.5f} | ep50_mse={r['ep50_sol_mse_mean']:.5f} | "
            f"final_sol_mse={r['final_sol_mse_mean']:.5f}±{r['final_sol_mse_std']:.5f} (R2={r['final_sol_r2_mean']:.4f}) | g1={r['ep1_grad_norm']:.3f} [{r['elapsed_sec']}s]",
            flush=True,
        )
    return out


def main():
    t0 = time.monotonic()
    print("JAX devices:", jax.devices(), flush=True)
    out_path = ROOT / "runs" / "04_dqc_pde_solver.json"
    res = {}
    res["dqc_riccati_ode"] = run_dqc_nonlinear_ode()
    atomic_write_json(out_path, res)
    res["dqc_burgers_pde"] = run_dqc_burgers_pde()
    res["elapsed_sec"] = round(time.monotonic() - t0, 1)
    atomic_write_json(out_path, res)
    print(f"\nALL DQC SOLVERS COMPLETED in {res['elapsed_sec']}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
