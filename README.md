# How layer grouping and order affect learning in data re-uploading quantum circuits

The same eight encoding layers and eight entangling blocks can be arranged in 128 ways when each stage contains equal numbers of the two layer types. At six qubits every arrangement uses 16 logical layers, 24 CZ gates and 240 trainable angles. The experiments compare test error after selecting a learning rate separately for each schedule and task.

## Main comparison

We compare grouping and ordering under a fixed gate budget. Each schedule and task gets the same 13 candidate learning rates. The [matched experiment](data/21_formal128) covers all 128 ordered compositions of eight. The 65-schedule subset permits a direct comparison with the earlier two-cohort experiment.

| Panel | Burgers below uniform | Mackey–Glass below uniform | Larger first on Burgers | Larger first on Mackey–Glass | Rank correlation |
|---|---:|---:|---:|---:|---:|
| Original 65 | 64/64 | 47/64 | 24/25 | 15/25 | 0.114 |
| Same 65, common protocol | 57/64 | 36/64 | 24/25 | 12/25 | 0.057 |
| All 128, common protocol | 102/127 | 63/127 | 36/42 | 24/42 | 0.164 |

These counts compare ten-seed mean test MSE. Each reversal pair with different opening and closing sizes is counted once. The Burgers exception changed between protocols, leaving 23 of the original 25 pairs favouring the larger opening stage in both. The all-encoding-first schedule ranked first on Burgers and last on Mackey–Glass in the full panel.

For the original nine schedules we compare each alternative to uniform alternation by an exact paired two-sided Wilcoxon test, with Holm adjustment across eight comparisons per task and protocol. Only 4-3-1 improved significantly on both tasks under both protocols. The matched experiment reused the original test data. These comparisons measure variation across training seeds on fixed benchmarks.

In filenames and tables, `8` encodes all inputs before any entangling block and `1-1-1-1-1-1-1-1` denotes uniform alternation. A pair such as `5-2-1` and `1-2-5` reverses the same stages.

## Reproduce the analysis

Run from the repository root with Python, NumPy, SciPy and Matplotlib. Archived results are sufficient for these commands.

```bash
python -m pip install -r requirements.txt
python scripts/verify_results.py
python scripts/14_cross_cell_regression.py
python data/21_formal128/compare.py
python scripts/generate_focused_tables.py
python scripts/generate_focused_figures.py
```

Figures are written to `figures_focused/` and the five main-text LaTeX tables to `tables_focused/`. Run the comparison in a clean checkout to use the archived per-seed values. A local `runs/` directory inside the formal training directory takes precedence and must contain all 256 task–schedule results.



## Experiment map

| Revised manuscript | Code and archived records |
|---|---|
| Main comparison, Table 2 | Scripts 19, data/21_formal128, scripts/verify_results.py |
| Figures 1–4 and Tables 1, 3–5 | Scripts 12–15, 17 and 18, both generate_focused scripts |
| Rank bound, prediction rules and sensitivity | Scripts 13–15, data/13_preregistration.json |
| Reversed schedules, forecast boundary and validation controls | Scripts 16 and 17 |
| Encoding ablations and budget controls, Tables 6–7 | Scripts 08b, 08d and 12 |
| Gradient scaling and width controls | Scripts 05, 08b and 12 |
| Noise and topology, Table 8 | Scripts 08c, 09 and 12 |

Run archived-result checks in a clean checkout. The verifier checks source hashes, 16,640 validation losses in [selection.csv](data/21_formal128/selection.csv), 256 selected rates and 2,560 final test errors, then recomputes comparisons and Holm tests. Figure 3b uses all 128 schedules and highlights the seven nondominated points. In Table 3, the six-qubit quantum results for Burgers and Mackey–Glass use the common protocol and the other columns retain their own experimental settings. Table 4 pairs the common-protocol errors with the 65 schedules that have complete pre-training diagnostics. The frozen prediction tests still use the original outcomes.

Script 14 includes the 56-schedule sensitivity analysis and the original panels excluding uniform alternation.

## Interpretation of the original results

The [preregistration](data/13_preregistration.json) was frozen at [cece215](https://github.com/flyingpig669/circuit-scheduling-qml/commit/cece215) before testing the 56 additional schedules. The preregistration applies to the original prediction tests. The full 128-schedule training is a follow-up.

The original nine used a ten-rate validation grid and final seed base 7200. The 56 additions used final seed base 8100. The archived experiment records and execution logs indicate that Mackey–Glass used the original eight-rate grid and Burgers used the widened eleven-rate grid. Script 13 retains the final widened grid for fresh executions. Burgers validation held out zero-based indices 0::5 in script 12 and 4::5 in script 13. Both retrained on all 512 training points. Mackey–Glass held out the last 120 of 600 training points for validation. The final ten-seed tests used all 600 training points.

## New training protocol

Each task and schedule uses the rate with the smallest mean final validation MSE over five seeds at epoch 250. The 13 candidate rates and the original validation means are in [validation.csv](data/21_formal128/validation.csv). Selection uses only validation losses. The selected values are frozen in [rates.json](data/21_formal128/rates.json).

The formal run reinitializes every model with the same ten JAX keys derived from seed base 22100, independent of the validation keys. Each run trains for 500 epochs on the complete training set, with batch size 64, initialization scale 0.25, gradient clipping at norm 2 and cosine-decayed Adam. The script uses the training function in script 13. The task, circuit and training code hashes are in the run manifest. Numerical results may vary across accelerator and compiler configurations.

To retrain in a separate working copy on Linux with a GPU-enabled JAX installation, run the following. Use WORKERS to choose concurrency. Each completed task–schedule combination is checkpointed separately.

```bash
WORKERS=1 python data/21_formal128/train.py
python data/21_formal128/compare.py
```

The archived rates suffice for formal training. To audit the validation search from scratch, scripts 19_global_lr_history.py and 19_global_lr_finalize.py regenerate and verify the large trajectory files. Run both in sequence in a separate checkout. The trainer checks a local validation archive against the frozen rates when one is present.

## Appendix controls and limitations

- Mackey–Glass preprocessing used all 600 training targets before validation splitting. The forecast horizon overlaps the first test origins. The purged control removes boundary examples but retains the original transformations.
- Fourier target amplitude was defined over the full synthetic grid. The MLP uses a separate validation budget. Fixed-rate controls describe only their specified settings.
- Script 05 calls the exploratory ten-qubit Burgers experiment with its default initial rate of 0.025. The saved scores match the reported means, but the JSON does not record the rate. The revised text identifies the value as a script default. The six-qubit budget controls in script 08d use 0.03.
- The earlier Cluster–Ising cross-validation was excluded because transformations were fitted before repartitioning. The archived five-seed Cluster–Ising depolarizing-noise control also falls outside the two-task comparison and is omitted from the manuscript. Run 08c_part23 before 08c_targeted in a fresh working copy. Both write to the same results file under runs/. The 08c_fast_dm module supplies shared channels.

## Archive

[Version v3.0.0](https://github.com/flyingpig669/circuit-scheduling-qml/tree/v3.0.0) includes the original experiments and the common-protocol results for all 128 schedules on both tasks. See [data/21_formal128](data/21_formal128) for validation scores, selected learning rates, per-seed test errors and rankings. Run [scripts/verify_results.py](scripts/verify_results.py) to check the archived comparisons without training. The earlier [v2.1.0 snapshot](https://github.com/flyingpig669/circuit-scheduling-qml/tree/v2.1.0) predates the full comparison.

[Zenodo version history](https://doi.org/10.5281/zenodo.25080203) · [License](LICENSE)
