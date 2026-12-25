# Clearance-Time Procurement Risk Versus Post-Market Surveillance Risk of Recalled 510(k) Predicates in Hip and Knee Arthroplasty: A 2003–2026 Regulatory Cohort Study

Reproducible data-acquisition scripts, predicate-genealogy DAG construction, survival and competing-risks models in R and Python, sensitivity audits, figure-generation scripts, and frozen summary tables accompanying the study above. All analyses rely exclusively on open-access US FDA CDRH, openFDA MAUDE, and Health Canada public datasets.

## Contents

### `code/`
- `code/stage1a_download_all_data.py`
- `code/stage1b_build_predicate_dag.py`
- `code/stage1b_download_510k_pdfs_and_dag.py`
- `code/stage1c_pull_maude_signals.py`
- `code/stage1c_repair_maude_monthly.py`
- `code/stage1d_health_canada_matching.py`
- `code/stage2_freeze_master_results.py`
- `code/stage2_survival_models.R`
- `code/stage2b_v32_sensitivity_and_audit.R`
- `code/stage2b_v32_sensitivity_and_audit.py`
- `code/stage3_generate_figures.py`
- `code/stat_format.py`

### `results/`
- `results/arthroplasty_devices_analytic.csv`
- `results/arthroplasty_devices_v32_posted.csv`
- `results/arthroplasty_predicate_edges.csv`
- `results/curve_cif_competing_risks.csv`
- `results/curve_km_delayed_entry.csv`
- `results/curve_km_hip_ge2003.csv`
- `results/curve_km_knee_ge2003.csv`
- `results/curve_km_naive_alltime.csv`
- `results/curve_km_primary_ge2003.csv`
- `results/curve_sm_direct_clean.csv`
- `results/curve_sm_direct_tainted.csv`
- `results/master_results.json`
- `results/maude_aligned_prerecall_counts.json`
- `results/maude_cascade_monthly_repaired.json`
- `results/stage1b_dag_summary.json`
- `results/stage1d_health_canada_summary.json`
- `results/stage2_r_survival_results.json`
- `results/stage2b_v32_sensitivity.json`
- `results/stage2b_v32_sensitivity_r.json`
- `results/us_canada_matched_recalls.csv`

### `environment/`
- `environment/manifest_sha256.json`
- `environment/python_environment.txt`
- `environment/r_session_info.txt`

## Reproduction

1. Install the Python and R dependencies recorded in `environment/python_environment.txt` and `environment/r_session_info.txt`.
2. Verify file integrity against `environment/manifest_sha256.json`.
3. Execute the data-acquisition, statistical analysis, cross-verification, and figure-generation scripts in order:

```bash
python3 code/stage1a_download_all_data.py
python3 code/stage1b_download_510k_pdfs_and_dag.py && python3 code/stage1b_build_predicate_dag.py
python3 code/stage1c_pull_maude_signals.py && python3 code/stage1c_repair_maude_monthly.py && python3 code/stage1d_health_canada_matching.py
Rscript code/stage2_survival_models.R && python3 code/stage2_freeze_master_results.py
python3 code/stage2b_v32_sensitivity_and_audit.py && python3 code/stage3_generate_figures.py
```

## License

Released under the MIT License. See `LICENSE` for details.
