# Dirichlet Is Not a Device — code and results

Code to reproduce every number, table and figure of

> N. D. Nghiem, H. N. Vinh, T. T. Minh. *Dirichlet Is Not a Device: Synthetic Client Partitions Misstate the Cost of Federated Intrusion Detection in IoT.* Manuscript, 2026.

The study compares device-based, IID and Dirichlet client partitions for federated intrusion detection on IoT-DIAD (flow view) and ToN-IoT, under a forward-chaining temporal protocol with paired, seed-level confidence intervals (400 training runs in the main text).

## Contents

| Path | What it is |
|---|---|
| `run_pipeline.py` | Driver that runs the stages below in order (`python run_pipeline.py --help`) |
| `src/p02_build.py` | Labels, device keys and features from the raw datasets (IoT-DIAD flow labels and devices are derived from the packet captures; Sect. 4 of the paper) |
| `src/p03_eval_v11.py` | Fixed samples per dataset view (at most 400,000 rows, exact duplicates removed). Only `build_sample` is used here |
| `src/p04_fl.py` | FL core: partitions (device, IID, Dirichlet), FedAvg, centralised reference, metrics. Run alone it gives the device-held-out and attack-family results (Appendix, Table 6) |
| `src/p04b_fl_v12.py` | FedProx, and the random-row / single-cut temporal results (Appendix, Table 5) |
| `src/p10_fl_v13b.py` | Main experiments: three forward-chaining windows, FedProx, larger MLP, batch normalisation, local fine-tuning, FedBN (Sect. 5) |
| `src/p10_figures.py` | Fig. 2, Fig. 3, Tables 1–3 and `numbers_for_text.csv` from the result files |
| `notebooks/01_data_setup_colab.ipynb` | Google Colab notebook that downloads the public datasets and converts them to parquet |
| `data/README.md` | Where to obtain each dataset, licences, expected folder layout |
| `results/` | Aggregated result files of the reported runs (see `results/README.md`) |
| `docs/PROVENANCE.md` | Which script and which result file produce each table, figure and number in the paper |

The scripts in `src/` are kept byte-identical to the versions that produced the reported results; their inline comments are partly in Vietnamese. This README, `run_pipeline.py` and `docs/` describe them in English.

## Requirements

Python 3.10 or later; see `requirements.txt`. The experiments were run on Google Colab (one NVIDIA T4 GPU, high-RAM runtime). A GPU is optional: the models are small MLPs, but the main stage takes several hours on CPU.

```bash
pip install -r requirements.txt
```

## Reproducing the paper

All data and outputs live under one working directory, passed as `--base`.

1. **Get the data.** Follow `data/README.md`. The raw datasets are not redistributed here because of their licences. The Colab notebook in `notebooks/` downloads them and writes parquet files to `<base>/02_data/parquet/`.
2. **Build labels, device keys and features.**
   `python run_pipeline.py --base <base> --stage build`
3. **Draw the fixed samples.**
   `python run_pipeline.py --base <base> --stage samples`
   (add `--with-appendix` to both steps above for the N-BaIoT and packet-level views used in the appendix)
4. **Main experiments (Sect. 5, 400 runs).**
   `python run_pipeline.py --base <base> --stage main`
   About 3–4 hours on a T4 GPU in total. Blocks can be run separately with `--blocks T`, `--blocks M L`, `--blocks B P`; finished runs are skipped on restart.
5. **Figures and tables.**
   `python run_pipeline.py --base <base> --stage figures`
6. **Appendix (optional).** `--stage appendix-a1` (Table 5) and `--stage appendix-a2` (Table 6).

GPU training is not bit-for-bit deterministic, so a rerun reproduces the reported numbers up to small seed-level noise; conclusions are drawn from paired intervals over five seeds.

## Checking the numbers without rerunning

`results/` holds the aggregated outputs of the reported runs (`results.csv` with one row per training run, paired contrasts with confidence intervals, diagnostics). `python run_pipeline.py --base <copy of results layout> --stage figures` regenerates all figures and tables from them in about a minute.

## Licence

Code: MIT licence (see `LICENSE`). The datasets keep their own licences (see `data/README.md`).

## Citation

See `CITATION.cff`. Please also cite the datasets (IoT-DIAD, ToN-IoT, N-BaIoT) as listed in `data/README.md`.

## Use of AI tools

An AI assistant (Claude, Anthropic) helped draft parts of the analysis code. All code was reviewed and executed by the authors, and every reported number was produced by the code in this repository.
