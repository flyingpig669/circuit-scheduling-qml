#!/usr/bin/env python3
"""Noiseless, matched-seed LR response curves for all 128 coupled DRU schedules."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import runpy
import time
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
import jax
import jax.numpy as jnp
import numpy as np
import optax

ROOT = Path(__file__).resolve().parents[1]
BASE = runpy.run_path(str(ROOT / "scripts/13_predictive_mechanism_tests.py"))
COMPOSITIONS = runpy.run_path(str(ROOT / "scripts/15_rank_audit_128.py"))["all_compositions"](8)
jax.config.update("jax_enable_x64", False)
StandardDRUPQC = BASE["StandardDRUPQC"]
TASKS = ("mackey_glass", "burgers_pde")
LRS = (0.005, 0.008, 0.015, 0.03, 0.06, 0.10, 0.15, 0.25, 0.40, 0.60, 0.90, 1.30, 1.80)
SEED_BASE = 7100
N_SEEDS = 5
BATCH_SIZE = 64
EPOCHS = 250
INIT_SCALE = 0.25
OUT = ROOT / "data" / "19_global_lr_history"


def atomic_json(path, content):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(content, indent=2) + "\n")
    tmp.replace(path)


def atomic_npz(path, **arrays):
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as stream:
        np.savez(stream, **arrays)
    tmp.replace(path)


def file_sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def train_history(model, x_train, y_train, x_val, y_val, x_test, y_test, rates, epochs):
    x_train, y_train, x_val, y_val, x_test, y_test = (
        jnp.asarray(a, dtype=jnp.float32)
        for a in (x_train, y_train, x_val, y_val, x_test, y_test)
    )
    n_train = len(y_train)
    batch_size = min(BATCH_SIZE, n_train)
    n_batches = max(1, n_train // batch_size)
    n_use = n_batches * batch_size
    total_steps = max(2, epochs * n_batches)
    seed_keys = jax.random.split(jax.random.PRNGKey(SEED_BASE), N_SEEDS)

    def predict(p, x):
        return model.readout(p, x, mode="z_mean")

    def mse(p, x, y):
        return jnp.mean((predict(p, x) - y) ** 2)

    def run_rate(rate):
        schedule = optax.cosine_decay_schedule(rate, total_steps, alpha=0.05)
        optimizer = optax.chain(optax.clip_by_global_norm(2.0), optax.adam(schedule))

        def train_one(seed_key):
            init_key, loop_key = jax.random.split(seed_key)
            initial = jax.tree.map(lambda z: z.astype(jnp.float32), model.init_params(init_key, init_scale=INIT_SCALE))
            opt_state = optimizer.init(initial)

            def epoch(carry, epoch_key):
                p, state = carry
                perm = jax.random.permutation(epoch_key, n_train)[:n_use].reshape(n_batches, batch_size)

                def batch(batch_carry, indices):
                    pp, ss = batch_carry
                    loss, grad = jax.value_and_grad(mse)(pp, x_train[indices], y_train[indices])
                    updates, ss = optimizer.update(grad, ss, pp)
                    return (optax.apply_updates(pp, updates), ss), (loss, optax.global_norm(grad))

                (p, state), (batch_loss, grad_norm) = jax.lax.scan(batch, (p, state), perm)
                values = (mse(p, x_train, y_train), mse(p, x_val, y_val), batch_loss, grad_norm, p)
                return (p, state), values

            (final, _), history = jax.lax.scan(epoch, (initial, opt_state), jax.random.split(loop_key, epochs))
            tr, val, loss, norm, params = history
            return {
                "train_mse": jnp.concatenate([mse(initial, x_train, y_train)[None], tr]),
                "validation_mse": jnp.concatenate([mse(initial, x_val, y_val)[None], val]),
                "batch_loss": loss,
                "batch_gradient_norm": norm,
                "enc_angles": jnp.concatenate([initial["enc_angles"][None], params["enc_angles"]], axis=0),
                "var_angles": jnp.concatenate([initial["var_angles"][None], params["var_angles"]], axis=0),
                "final_train_prediction": predict(final, x_train),
                "final_validation_prediction": predict(final, x_val),
                "final_test_prediction": predict(final, x_test),
                "final_test_mse": mse(final, x_test, y_test),
            }

        return jax.vmap(train_one)(seed_keys)

    return jax.device_get(jax.jit(jax.vmap(run_rate))(jnp.asarray(rates, dtype=jnp.float32)))


def load_task(task_name, out):
    maker = BASE["make_mackey_glass"] if task_name == "mackey_glass" else BASE["make_burgers_pde"]
    task = maker()
    train_idx = np.arange(len(task["y_train"]))
    if task_name == "mackey_glass":
        split = int(0.8 * len(train_idx))
        sub_idx, val_idx = train_idx[:split], train_idx[split:]
    else:
        mask = train_idx % 5 == 4
        sub_idx, val_idx = train_idx[~mask], train_idx[mask]
    arrays = {
        "x_train": np.asarray(task["x_train"])[sub_idx],
        "y_train": np.asarray(task["y_train"])[sub_idx],
        "x_validation": np.asarray(task["x_train"])[val_idx],
        "y_validation": np.asarray(task["y_train"])[val_idx],
        "x_test": np.asarray(task["x_test"]),
        "y_test": np.asarray(task["y_test"]),
        "train_indices": sub_idx,
        "validation_indices": val_idx,
        "seed_keys": np.asarray(jax.random.split(jax.random.PRNGKey(SEED_BASE), N_SEEDS)),
    }
    path = out / task_name / "dataset.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        atomic_npz(path, **arrays)
    else:
        with np.load(path) as existing:
            for key, value in arrays.items():
                if not np.array_equal(existing[key], value):
                    raise RuntimeError(f"Saved dataset differs: {task_name}/{key}")
    return arrays


def valid_result(path, epochs, rate):
    if not path.exists():
        return False
    with np.load(path) as saved:
        assert float(saved["learning_rate"]) == rate
        assert saved["train_mse"].shape == (N_SEEDS, epochs + 1)
        assert saved["validation_mse"].shape == (N_SEEDS, epochs + 1)
        assert saved["enc_angles"].shape == (N_SEEDS, epochs + 1, 8, 6, 2)
        assert saved["var_angles"].shape == (N_SEEDS, epochs + 1, 8, 6, 3)
        assert saved["batch_loss"].shape[:2] == (N_SEEDS, epochs)
        assert saved["batch_gradient_norm"].shape == saved["batch_loss"].shape
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--lr-batch", type=int, default=13)
    parser.add_argument("--limit", type=int, default=128, help="Smoke-test schedule count per task.")
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=list(TASKS))
    args = parser.parse_args()
    if args.epochs < 1 or args.lr_batch < 1 or not 1 <= args.limit <= 128:
        parser.error("invalid run dimensions")
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    lock = (out / ".run.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    assert len(COMPOSITIONS) == len(set(COMPOSITIONS)) == 128
    manifest = {
        "n_qubits": 6, "R": 8, "B": 8, "parameters": 240,
        "entangler": "brickwall_cz", "readout": "z_mean", "noise": False,
        "dtype": "float32", "epochs": args.epochs, "batch_size": BATCH_SIZE,
        "optimizer": "clipped Adam, global norm 2.0, cosine decay alpha 0.05",
        "seed_base": SEED_BASE, "n_seeds": N_SEEDS, "initialization_scale": INIT_SCALE,
        "learning_rates": list(LRS), "tasks": list(TASKS),
        "validation_split": {"mackey_glass": "chronological first 80% train, final 20% validation",
                             "burgers_pde": "indices 4::5 held out for validation"},
        "selection": "mean final-epoch validation MSE; test predictions stored for retrospective analysis only",
        "epoch_history": "epoch 0 is initialization; epochs 1..E follow optimizer updates",
        "batch_history": "pre-update minibatch MSE and global gradient norm before clipping",
        "parameter_history": "initial and post-epoch angles, seed x epoch x layer x qubit x angle",
        "schedule_names": ["-".join(map(str, p)) for p in COMPOSITIONS],
        "source_sha256": {str(p.relative_to(ROOT)): file_sha(p) for p in (
            ROOT / "scripts/13_predictive_mechanism_tests.py", ROOT / "scripts/15_rank_audit_128.py",
            ROOT / "src/dru_pqc/circuit.py", ROOT / "src/dru_pqc/tasks.py", Path(__file__).resolve())},
        "jax": jax.__version__, "optax": optax.__version__,
    }
    mp = out / "manifest.json"
    if mp.exists():
        if json.loads(mp.read_text()) != manifest:
            raise RuntimeError("Existing manifest differs; use its original configuration or a new output path.")
    else:
        atomic_json(mp, manifest)
    print(f"GPU: {jax.devices()}; schedules={len(COMPOSITIONS)} tasks={args.tasks} rates={len(LRS)} seeds={N_SEEDS} epochs={args.epochs}", flush=True)
    if not any(d.platform == "gpu" for d in jax.devices()):
        raise RuntimeError("JAX GPU not available")
    for task_name in args.tasks:
        data = load_task(task_name, out)
        x_train, y_train, x_val, y_val, x_test, y_test = (data[k] for k in (
            "x_train", "y_train", "x_validation", "y_validation", "x_test", "y_test"))
        for index, parts in enumerate(COMPOSITIONS[:args.limit], 1):
            t0 = time.time()
            name = "-".join(map(str, parts))
            directory = out / task_name / name
            directory.mkdir(parents=True, exist_ok=True)
            missing = [r for r in LRS if not valid_result(directory / f"lr_{r:.3f}.npz", args.epochs, r)]
            if missing:
                model = StandardDRUPQC(n_qubits=6, schedule=[(p, p) for p in parts], entangler="brickwall_cz")
                for offset in range(0, len(missing), args.lr_batch):
                    rates = missing[offset:offset + args.lr_batch]
                    result = train_history(model, x_train, y_train, x_val, y_val, x_test, y_test, rates, args.epochs)
                    for i, rate in enumerate(rates):
                        arrays = {k: np.asarray(v[i]) for k, v in result.items()}
                        atomic_npz(directory / f"lr_{rate:.3f}.npz",
                                   learning_rate=np.float64(rate), seed_keys=data["seed_keys"],
                                   schedule=np.asarray(parts), epoch=np.arange(args.epochs + 1),
                                   **arrays)
                    del result
                jax.clear_caches()
            means = {}
            bad = []
            for rate in LRS:
                with np.load(directory / f"lr_{rate:.3f}.npz") as saved:
                    final = saved["validation_mse"][:, -1]
                    if np.all(np.isfinite(final)):
                        means[str(rate)] = float(final.mean())
                    else:
                        means[str(rate)] = None
                        bad.append(rate)
            finite = {k: v for k, v in means.items() if v is not None}
            best = min(finite, key=finite.get) if finite else None
            summary = {"schedule": list(parts), "validation_final_mean": means, "best_lr": float(best) if best else None,
                       "nonfinite_lr": bad, "n_rates": len(LRS), "n_seeds": N_SEEDS}
            atomic_json(directory / "summary.json", summary)
            print(f"[{task_name} {index:03d}/128] {name:15s} best_lr={best} val={finite.get(best)} nonfinite={bad} {time.time()-t0:.1f}s", flush=True)
        print(f"TASK_DONE {task_name}: {args.limit} schedules", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
