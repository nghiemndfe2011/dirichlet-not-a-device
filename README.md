# Dirichlet Is Not a Device

Code, configurations and aggregated results for the paper

> **Dirichlet Is Not a Device: Synthetic Client Partitions Misstate the Cost of Federated Intrusion Detection in IoT**
> Nguyen Duy Nghiem, Hoang Nhu Vinh, Tran Trong Minh — Greenwich Vietnam, FPT University, Da Nang, Vietnam.
> Manuscript version 1.8 (December 2026).

The paper asks whether synthetic (Dirichlet or IID) client partitions behave like real devices when federated learning (FL) is evaluated for IoT intrusion detection. We use two device-annotated datasets, CIC IoT-DIAD 2024 and ToN-IoT. On each, we compare device-based, IID and Dirichlet partitions with the same number of clients, test every model on the next time window (forward chaining), and report paired, seed-level 95% confidence intervals.

**Every figure and table in the paper can be regenerated from the aggregated results in `05_results/` without retraining:**

```bash
pip install -r requirements.txt
python run_pipeline.py --stage figures      # about 1 minute on a CPU
```

## 1. Repository layout

The folder names follow the project layout used during the experiments, so the scripts run unchanged.

```
run_pipeline.py              entry point (stages: figures, fl13, fl13b, alpha, all)
04_scripts/
  p04_fl.py                  data views, client partitions (device, IID, Dirichlet), FedAvg, metrics
  p04b_fl_v12.py             FedProx
  p10_fl_v13.py              fl-v1.3: forward-chaining windows (T), FedProx/fine-tuning/FedBN (M), larger MLP (L)
  p10_fl_v13b.py             fl-v1.3b: batch normalisation on both sides (B), personalisation (P)
  p10_fl_v14.py              fl-v1.4: Dirichlet alpha sweep (A), alpha matched to device label skew (X)
  p10_figures.py             Figures 2-4, Tables 1-3, numbers in the text
05_results/p10/
  fl-v1.3/results.csv        one row per training run (610 runs: fl-v1.3, fl-v1.3b and fl-v1.4)
  fl-v1.3/diagnostics.csv    per window and seed: sizes, window bounds, unseen- and one-class-device shares
  fl-v1.3/contrasts_*.csv    paired contrasts per window and pooled; gap_closure.csv
  fl-v1.4/                   alpha_curve.csv, alpha_star.csv, alpha_matched.csv, matched_ci.csv
  figures/                   generated figures (PDF), tables (CSV, LaTeX), numbers_for_text.csv, run_counts.csv
```

## 2. Where each result comes from

| Paper item | Function | Output in `05_results/p10/figures/` |
|---|---|---|
| Figure 1 (study design) | TikZ in the manuscript | — |
| Figure 2: ΔAUC by test window | `p10_figures.fig2` | `fig2_gap_by_window.pdf`, `fig2_data.csv` |
| Figure 3: per-device FPR, 90th percentile | `p10_figures.fig3` | `fig3_device_fpr.pdf`, `fig3_data.csv` |
| Figure 4: α sweep and label-skew-matched α | `p10_figures.fig4` | `fig4_alpha_sweep.pdf`, `fig4_data.csv` |
| Table 1: client heterogeneity | `p10_figures.tab1` | `tab1_clients.{csv,tex}` |
| Table 2: test windows | `p10_figures.tab2`, `lncs_tables` | `tab2_windows_lncs.tex` |
| Table 3: FedProx, larger MLP, BN, FedBN, fine-tuning | `p10_figures.tab3`, `lncs_tables` | `tab3_methods_lncs.tex` |
| Numbers quoted in the text | `p10_figures.numbers` | `numbers_for_text.csv` |
| Number of training runs | `p10_figures.run_counts` | `run_counts.csv` |

Statistics: every Δ is paired by seed (same seed, same window, same training rows). Intervals are 95% t-intervals over five seeds. "Pooled" means that Δ is first averaged over the three test windows within each seed, and the interval is then computed across seeds. Intervals are not adjusted for multiple comparisons.

## 3. Run counts

| Experiment | Blocks | Runs |
|---|---|---|
| fl-v1.3 | T (5 partitions × 3 windows), M (9 methods), L (3) × 5 seeds × 2 datasets | 270 |
| fl-v1.3b | B (110 new runs), P (20) | 130 |
| fl-v1.4 | A (α ∈ {0.05, 0.2, 0.3, 1, 5} × 3 windows × 5 seeds × 2 datasets) | 150 |
| fl-v1.4 | X (label-skew-matched α) | 60 |
| **Total** | | **610** |

In the sweep, α = 0.1 and α = 0.5 reuse the block-T runs of fl-v1.3.

## 4. Retraining from the raw data

The datasets are public but are **not redistributed** here. Download them from the providers and cite them as they require.

| Dataset | Source | View |
|---|---|---|
| CIC IoT-DIAD 2024 (flow-based CSVs) | https://www.unb.ca/cic/datasets/iot-diad-2024.html | `iotdiad_flow_B` (clients = devices) |
| ToN-IoT, Processed Network dataset | https://research.unsw.edu.au/projects/toniot-datasets | `ton_iot` (clients = devices identified by IP) |

Rules that apply to both datasets:
- Identifier columns (MAC, IP addresses, ports, flow and stream IDs, OUI, timestamps) are used **only** to assign rows to clients and to time windows. They are never model inputs.
- IoT-DIAD flow files carry no usable label (`Label = NeedManualLabel`). Labels are taken from the folder path `<family>/<attack>/<file>`.
- ToN-IoT uses the `label` column (0/1).

The training stages read fixed preprocessed samples from `05_results/p03/eval-v1.1/samples/`. `p04_fl.init` checks that samples exist for all four views of the parent project: `iotdiad_flow_B`, `iotdiad_packet_A`, `ton_iot` and `nbaiot`. Only the first and third are used in this paper. Build the samples from the raw data first, then run:

```bash
python run_pipeline.py --stage fl13     # blocks T, M, L
python run_pipeline.py --stage fl13b    # blocks B, P
python run_pipeline.py --stage alpha    # blocks A, X
python run_pipeline.py --stage figures
```

The experiments ran on Google Colab (Python 3, one T4 GPU), and one training stage takes between about 1 and 3 hours. Runs can be resumed: a run whose `run_id` is already in `results.csv` is skipped.

## 5. Licence

The code is released under MIT (see `LICENSE`). The aggregated results in `05_results/` are released under CC BY 4.0. The datasets remain under their providers' terms.

## 6. Citation

```bibtex
@misc{nghiem2026dirichlet,
  title  = {Dirichlet Is Not a Device: Synthetic Client Partitions Misstate the Cost of Federated Intrusion Detection in IoT},
  author = {Nguyen, Duy Nghiem and Hoang, Nhu Vinh and Tran, Trong Minh},
  year   = {2026},
  note   = {Manuscript, version 1.8}
}
```

## 7. Use of AI tools

An AI assistant helped draft analysis code and documentation. The authors reviewed and executed all code, and every reported number was produced by that code.
