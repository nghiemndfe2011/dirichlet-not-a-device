# Results of the reported runs

Copy here, keeping the folder structure, the aggregated outputs from the working directory used for the paper:

```
results/05_results/p10/fl-v1.3/    results.csv, contrasts_ci.csv, contrasts_pooled.csv, gap_closure.csv,
                                   diagnostics.csv, summary_by_condition.csv, run_log.txt
results/05_results/p10/figures/    all files (PDF/PNG figures, CSV and TeX tables, numbers_for_text.csv, run_counts.csv)
results/05_results/p04/fl-v1.1/    results.csv, summary_by_condition.csv, run_log.txt      (appendix, Table 6)
results/05_results/p04/fl-v1.2/    results.csv, contrasts_ci.csv, summary_by_condition.csv, diagnostics.csv, run_log.txt   (appendix, Table 5)
```

Do not copy model weights, samples or derived data. With these files in place,
`python run_pipeline.py --base results --stage figures` regenerates every figure and table of the paper.
