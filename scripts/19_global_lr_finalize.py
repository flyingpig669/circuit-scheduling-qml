#!/usr/bin/env python3
"""Verify complete sweep, including all seed histories; write a compact index."""
from pathlib import Path
import json
import numpy as np

root = Path(__file__).resolve().parents[1] / "data/19_global_lr_history"
manifest = json.loads((root / "manifest.json").read_text())
epochs = manifest["epochs"]
n_seeds = manifest["n_seeds"]
rates = manifest["learning_rates"]
names = manifest["schedule_names"]
tasks = manifest["tasks"]
index = {"status": "complete", "epochs": epochs, "n_seeds": n_seeds, "learning_rates": rates, "tasks": {}}
expected_files = len(tasks) * len(names) * len(rates)
count = 0
for task in tasks:
    results = {}
    with np.load(root / task / "dataset.npz") as dataset:
        for name in names:
            directory = root / task / name
            result = json.loads((directory / "summary.json").read_text())
            for rate in rates:
                with np.load(directory / f"lr_{rate:.3f}.npz") as data:
                    assert data["validation_mse"].shape == data["train_mse"].shape == (n_seeds, epochs + 1)
                    assert data["enc_angles"].shape == (n_seeds, epochs + 1, 8, 6, 2)
                    assert data["var_angles"].shape == (n_seeds, epochs + 1, 8, 6, 3)
                    assert data["batch_loss"].shape == data["batch_gradient_norm"].shape
                    assert data["batch_loss"].shape[:2] == (n_seeds, epochs)
                    assert float(data["learning_rate"]) == rate
                    assert np.array_equal(data["seed_keys"], dataset["seed_keys"])
                    for split in ("train", "validation", "test"):
                        pred = data[f"final_{split}_prediction"]
                        actual = np.mean((pred - dataset[f"y_{split}"])**2, axis=-1)
                        stored = data["final_test_mse"] if split == "test" else data[f"{split}_mse"][:, -1]
                        assert np.allclose(actual, stored, rtol=1e-5, atol=1e-7, equal_nan=True)
                count += 1
            results[name] = result
    index["tasks"][task] = results
assert count == expected_files
index["verified_rate_files"] = count
index["verified_seed_runs"] = count * n_seeds
temp = root / "index.tmp"
temp.write_text(json.dumps(index, indent=2) + "\n")
temp.replace(root / "index.json")
print(f"VERIFIED: {count} rate files, {count*n_seeds} seed runs, {epochs} epochs each", flush=True)
