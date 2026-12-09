# Changelog

## v1.8 — December 2026 (matches manuscript v1.8)

### Added
- `04_scripts/p10_fl_v14.py`: fl-v1.4 experiment with two blocks:
  - block A, a Dirichlet α sweep over 0.05–5 (150 runs);
  - block X, Dirichlet partitions whose α is matched to the label skew of the device clients (60 runs). The skew is matched either on the number of one-class clients or on the SD of the attack rate.
- `05_results/p10/fl-v1.4/`: `alpha_curve.csv`, `alpha_star.csv`, `alpha_matched.csv`, `matched_ci.csv`.
- `p10_figures.fig4`: Figure 4 and `fig4_data.csv`.
- `p10_figures.lncs_tables`: compact LNCS versions of Tables 2 and 3.
- `run_pipeline.py`: stages `figures`, `fl13`, `fl13b`, `alpha` and `all`.
- `LICENSE` (MIT for code), `.gitignore`, pinned `requirements.txt`.
- README: a table mapping each figure and table to its function and output file, run counts, and the statistics conventions.

### Changed
- The folder layout now follows the project layout (`04_scripts/`, `05_results/p10/`), so the scripts run without edits.
- `05_results/p10/fl-v1.3/results.csv` now holds 610 runs (previously 400) and includes the fl-v1.4 runs.
- Figures, tables, `numbers_for_text.csv` and `run_counts.csv` were regenerated.

### Unchanged
- Preprocessing, partitions, models, training and metrics of fl-v1.3 and fl-v1.3b. The rows of the 400 earlier runs are identical.

## v1.0 — 19 November 2026
- Initial release: fl-v1.3, fl-v1.3b, Figures 2–3, Tables 1–3.
