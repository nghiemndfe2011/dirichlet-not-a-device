# Provenance: paper item → code → result file

Paths of result files are relative to `--base` (and to `results/` in this repository).

| Paper item | Produced by | Result file(s) |
|---|---|---|
| Sect. 3, Table 1 (client heterogeneity) | `src/p10_figures.py: tab1()` | `05_results/p10/figures/tab1_clients.csv` (from `05_results/p10/fl-v1.3/results.csv`, `diagnostics.csv`) |
| Sect. 4, Table 2 (test windows) | `src/p10_figures.py: tab2(), lncs_tables()` | `05_results/p10/figures/tab2_windows.csv` |
| Sect. 4, row/device counts | `src/p10_fl_v13b.py` log | `05_results/p10/fl-v1.3/run_log.txt` |
| Sect. 4, "400 training runs" | `src/p10_figures.py: run_counts()` | `05_results/p10/figures/run_counts.csv` |
| Sect. 5.1, Fig. 2, pooled and per-window ΔAUC | `src/p10_fl_v13b.py: summary()`; `src/p10_figures.py: fig2(), numbers()` | `05_results/p10/fl-v1.3/contrasts_ci.csv`, `contrasts_pooled.csv`; `figures/fig2_data.csv`, `numbers_for_text.csv` |
| Sect. 5.2, Fig. 3, per-device FPR | `src/p10_figures.py: fig3(), numbers()` | `figures/fig3_data.csv`, `numbers_for_text.csv` |
| Sect. 5.3–5.4, Table 3 (methods) | `src/p10_fl_v13b.py` blocks M, L, B, P; `src/p10_figures.py: tab3(), lncs_tables()` | `05_results/p10/fl-v1.3/gap_closure.csv`, `contrasts_ci.csv`; `figures/tab3_methods.csv` |
| Appendix, Table 5 (random rows, single temporal cut) | `src/p04b_fl_v12.py` | `05_results/p04/fl-v1.2/contrasts_ci.csv`, `summary_by_condition.csv` |
| Appendix, Table 6 (device-held-out, attack-family) | `src/p04_fl.py` | `05_results/p04/fl-v1.1/summary_by_condition.csv` |

## Experiment blocks of `src/p10_fl_v13b.py` (stage `main`)

| Block | Content | Runs |
|---|---|---|
| T | 3 forward-chaining windows × {central, device, IID, Dirichlet 0.1, Dirichlet 0.5} × 2 datasets × 5 seeds | 150 |
| M | 70% window: FedProx μ ∈ {0.01, 0.1, 1} (device and Dirichlet 0.5), local fine-tuning, FedAvg with batch normalisation, FedBN | 90 |
| L | 70% window: MLP 256-128-64 × {central, device, Dirichlet 0.5} | 30 |
| B | 3 windows × {central, device, IID, Dirichlet 0.5} with batch normalisation (10 runs shared with block M) | 110 |
| P | 70% window: fine-tuning and FedBN skipping single-class clients | 20 |
| **Total** | | **400** |

Seeds are 0–4. Each run is identified by `run_id = <view>|q<cut>|<condition>|s<seed>` in `results.csv`.

## Version history of the scripts

`p04_fl.py` (fl-v1.1) → `p04b_fl_v12.py` (fl-v1.2, imports p04_fl) → `p10_fl_v13b.py` (fl-v1.3 and fl-v1.3b, imports both). `p10_fl_v13b.py` is a superset of the earlier `p10_fl_v13.py`, which ran blocks T, M and L with identical code paths and run identifiers; it is therefore not included separately.
