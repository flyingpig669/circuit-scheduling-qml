# How layer grouping and order affect learning in data re-uploading quantum circuits

The same eight encoding layers and eight entangling blocks can be arranged in 128 ways when each stage contains equal numbers of the two layer types. At six qubits every arrangement uses 16 logical layers, 24 CZ gates and 240 trainable angles. The experiments compare test error after selecting a learning rate separately for each schedule and task.

## Which results to use

- **Original 65 schedules.** The paper compares all 64 compositions with at most four stages and the uniformly alternating circuit. Scripts 12 and 13 supply the original test results. The 128-schedule rank audit in script 15 tests the theoretical bound.
- **Additional 128 schedules.** The [formal training directory](data/21_formal128) contains a separate full-data experiment. The comparison ranks the original 65 within their own set before considering all 128. The original data and preregistration remain unchanged.

In filenames and tables, `8` encodes all inputs before any entangling block and `1-1-1-1-1-1-1-1` denotes uniform alternation. A pair such as `5-2-1` and `1-2-5` reverses the same stages.

## Reproduce the analysis

Run from the repository root with Python, NumPy, SciPy and Matplotlib. Archived results are sufficient for these commands.

```bash
python -m pip install -r requirements.txt
python scripts/generate_focused_tables.py
python scripts/generate_focused_figures.py
python data/21_formal128/compare.py
```

Figures are written to `figures_focused/` and LaTeX inputs to `submission_arxiv/`. Run the comparison in a clean checkout to use the archived per-seed values. A local `runs/` directory inside the formal training directory takes precedence and must contain all 256 task–schedule results.

## Original paper

| Component | Scripts and records under scripts/ and data/ |
|---|---|
| Primary nine schedules, MLP references and parameter controls | 12 |
| Held-out schedules, initialization, finite-shot training and width checks | 13, 18 |
| Leave-one-schedule-out regression and analytic rank check | 14, 15 |
| Baseline, validation duration, forecasting boundaries and decoupled controls | 16, 17 |
| Appendix scaling, spectra, encoding, noise and alternative budgets | 05, 08a–d, 09 |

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

## Archive

Earlier exploratory benchmarks and legacy figures are available at [v2.1.0](https://github.com/flyingpig669/circuit-scheduling-qml/tree/v2.1.0). The [Zenodo concept record](https://doi.org/10.5281/zenodo.25080203) covers archived releases. See [LICENSE](LICENSE).

## Matched retraining results

Across the original 65 schedules, 57 of 64 grouped circuits achieved lower mean test MSE than uniform alternation on Burgers and 36 of 64 did so on Mackey–Glass. The corresponding original counts were 64 and 47. The single-stage circuit ranked first on Burgers and last on Mackey–Glass across all 128 schedules. These counts compare means. They do not indicate significance for each comparison.

| Panel | Burgers, lower error than uniform | Mackey–Glass, lower error than uniform | Larger opening stage wins, Burgers / Mackey–Glass | Cross-task Spearman |
|---|---:|---:|---:|---:|
| Paper, 65 | 64/64 | 47/64 | 24/25 and 15/25 | 0.114 |
| Matched, 65 | 57/64 | 36/64 | 24/25 and 12/25 | 0.057 |
| Matched, 128 | 102/127 | 63/127 | 36/42 and 24/42 | 0.164 |

Reversal pairs have unequal first and last stages and are counted once. The [paired comparison](data/21_formal128/comparison65.csv) includes Holm-adjusted two-sided signed-rank tests only for the original nine schedules against uniform alternation, separately by task. [Summary statistics](data/21_formal128/summary.json) include leave-one-schedule-out regressions on the common 65. The [full ranking](data/21_formal128/ranking128.csv) is descriptive. Test data are shared with the original study. Validation splits, candidate grids and training seeds differ across protocols, so changes cannot be attributed to any one factor.
