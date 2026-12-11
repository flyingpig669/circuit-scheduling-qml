# Circuit Scheduling Shapes Learning Dynamics in Resource-Constrained Quantum Models

Code, raw JSON outputs, statistical tests, and figure-generation scripts for the manuscript:

> **Circuit scheduling shapes learning dynamics in resource-constrained quantum models**  
> Chenchen Cui, Yongjian Gu, and Zhimin Wang  
> Faculty of Information Science and Engineering, Ocean University of China, Qingdao 266100, China

## Overview

Under strictly conserved qubit count ($n$), total re-uploading count ($R=B$), trainable parameter count ($P$), and two-qubit entangling gate count, **circuit scheduling**—how encoding and entangling primitives are grouped along depth—acts as an independent structural degree of freedom. This repository reproduces all analytical diagnostics, multi-domain benchmarks, NISQ discrete-shot and composite density-matrix noise simulations, physics-informed differential quantum circuit (DQC) experiments, and publication figures.

## Repository Structure

```text
circuit-scheduling-qml/
├── src/dru_pqc/                 # Core DRU-PQC simulator, entanglers, schedules, QFIM, Pauli-path tools
├── scripts/
│   ├── 01_mechanism_audit.py                # Spectral energy, light-cone, QFIM, and gradient audits
│   ├── 02_train_benchmarks.py               # 7-domain non-image benchmark training
│   ├── 03_nisq_and_ablations.py             # Topology, init scale, decoupled, and noise ablations
│   ├── 04_dqc_pde_solver.py                 # Physics-informed DQC Riccati ODE & Burgers PDE
│   ├── 05_joint_depth_width_scaling.py      # Joint depth-width scaling (n = L = 4..12)
│   ├── 06_verify_theorems.py                # Exact algebraic & rank-cap theorem checks
│   ├── 07_eval_251.py                       # Asymmetric 2-5-1 schedule evaluation
│   ├── 08a_exact_f64_audits.py              # Double-precision float64 spectral & QFIM audits
│   ├── 08b_ablations_and_tuning.py          # Learning-rate, 2-stage, and commuting-Rx ablations
│   ├── 08c_discrete_shots_and_composite_noise.py # 64-outcome bitstring PSR & 64x64 Kraus noise
│   ├── 08d_budget_generality_R6_R10.py      # Budget generality for R = B = 6 and 10
│   ├── 09_final_controls.py                 # 10-seed NISQ controls & widened LR tuning
│   ├── 10_v4_stats_and_mlp.py               # Holm-Bonferroni stats & parameter-matched MLP baselines
│   ├── compute_paired_stats.py              # Paired Wilcoxon signed-rank & Holm-Bonferroni tests
│   └── generate_figures_and_tables.py       # Reproduces Figures 1-5 and LaTeX tables
├── data/                        # Raw verified JSON results for all experiments
└── figures/                     # Generated publication figures (PDF & PNG)
```

## Quick Start

```bash
pip install -r requirements.txt
export PYTHONPATH=src
python scripts/generate_figures_and_tables.py
```

## License

This project is released under the [MIT License](LICENSE).
