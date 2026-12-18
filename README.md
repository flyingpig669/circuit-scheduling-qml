# Beyond Uniform Interleaving: Stage Grouping, Ordering, and Encoding Geometry in Data Re-Uploading Quantum Circuits

Code, pre-registration records, raw JSON outputs, statistical tests, and figure/table generation scripts for the manuscript:

> **Beyond uniform interleaving: stage grouping, ordering, and encoding geometry in data re-uploading quantum circuits**  
> Chenchen Cui and Zhimin Wang  
> Faculty of Information Science and Engineering, Ocean University of China, Qingdao 266100, China

## Overview

Holding qubit count ($n$), total re-uploads ($R$), entangling blocks ($B$), total logical depth ($R+B$), two-qubit gate count ($Bn/2$), and trainable parameter count ($P=(2R+3B)n$) strictly invariant isolates **logical layer order** as a zero-overhead architectural degree of freedom in brick-wall data re-uploading parameterized quantum circuits (DRU-PQCs). This repository reproduces all double-precision Fourier and encoding-parameter QFIM audits (including the complete 128-schedule coupled rank audit at $n=6$ and 6-schedule audit at $n=8$), the 65-schedule learning-rate-tuned regression benchmarks (1D Fourier, 6D Mackey–Glass, 2D Burgers PDE), the 25-pair matched-reversal analysis, seven-scale initialization sweeps, exploratory finite-shot discrete bitstring parameter-shift (PSR) training, leave-one-schedule-out (LOSO) regressions, and all four publication figures and tables.

## Reproducibility Map (Focused Manuscript)

| Manuscript component | Script | Archived JSON data |
| :--- | :--- | :--- |
| Primary 9-schedule LR-tuned benchmarks ($n=6$) & classical MLPs | `scripts/12_structural_revision_experiments.py` | `data/12_structural_revision_experiments.json` |
| 65-schedule diagnostics, pre-registration, 56-schedule training, $\varepsilon$-sweep, finite-shot PSR, $n=8$ check | `scripts/13_predictive_mechanism_tests.py` | `data/13_preregistration.json`, `data/13_predictive_mechanism_tests.json` |
| Strict inside-fold LOSO regression (Models A, B, C) | `scripts/14_cross_cell_regression.py` | `data/14_cross_cell_regression.json` |
| Complete 128-schedule coupled rank audit ($n=6$, incl. all 6 two-reduction schedules) & decoupled consecutive control | `scripts/15_rank_audit_128.py` | `data/15_rank_audit_128.json` |
| Targeted protocol controls (cohort-matched `1x8`, $M\in\{5,6,7\}$ ladder, 500-ep LR selection, purged Mackey–Glass split) | `scripts/16_reviewer_controls.py` | `data/16_reviewer_controls.json` |
| QST alignment controls ($n=8, \varepsilon=0.25$ QFIM audit & LR-tuned decoupled reversal controls) | `scripts/17_qst_final_controls.py` | `data/17_qst_final_controls.json` |
| Main Figures 1–4 (`fig1_scheduling_concept` .. `fig4_finite_shot_psr`) | `scripts/generate_focused_figures.py` | Reads `data/12_`, `data/13_`, `data/15_` |
| Main Tables 1–4 (`submission_arxiv/tables.tex`) | `scripts/generate_focused_tables.py` | Reads `data/12_`, `data/13_`, `data/14_` |

*Note: Earlier exploratory scripts (`scripts/01_`–`11_`) and their JSON outputs are retained in the repository for archival provenance of appendix controls (scaling, budget generality, decoupled/commuting ablations, and composite density-matrix noise).*

## Quick Start

```bash
pip install -r requirements.txt
export PYTHONPATH=src
python scripts/generate_focused_tables.py
python scripts/generate_focused_figures.py
```

## Pre-Registration & Archival Provenance

- **Pre-registered predictors (P1–P3):** Frozen in `data/13_preregistration.json` at commit `cece215` prior to training the 56 additional $R=B=8$ schedules.
- **Zenodo archive:** Concept DOI `https://doi.org/10.5281/zenodo.25080203` (always resolves to the latest release; current release `v2.1.0`).

## License

This project is released under the [MIT License](LICENSE).
