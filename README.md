# Temporal E-commerce Churn and Session Drop-Off Benchmark

This final reproducibility package generated the submission-ready manuscript.

## Implemented strengthening analyses

1. Prospective temporal churn label: 365-day observation window and 270-day future inactivity horizon.
2. Repeated grouped validation for customer/user leakage control.
3. Grouped raw-feature permutation importance.
4. Profit-sensitive targeting simulations.

## Reproduce

```bash
pip install -r requirements.txt
python scripts/run_final_analysis_and_build_manuscript.py
```

For a faster rebuild using the saved repeated-validation tables, run:

```bash
python scripts/finish_outputs_from_saved_repeats.py
```

## Main outputs

- outputs/customer_churn_submission_final_more_references.docx
- outputs/tables/main_heldout_performance.csv
- outputs/tables/repeated_grouped_validation_summary.csv
- outputs/tables/temporal_churn_grouped_permutation_importance.csv
- outputs/tables/session_dropoff_grouped_permutation_importance.csv
- outputs/tables/profit_targeting_simulation.csv
- outputs/figures/*.png

## Caution

The data are benchmark/synthetic-style, so the paper is framed as a methodology and decision-support benchmark, not real-retailer deployment evidence.


## GitHub notes

Before making the repository public, verify the license/terms for every raw dataset in `raw/`. The included metadata explicitly identifies `raw/archive1` as CC0-1.0, but this package does not include equivalent license metadata for `raw/archive2` or `raw/archive4`. If those source licenses are uncertain, keep only the code, figures/tables, and instructions for downloading the data.

Suggested first push:

```bash
git init
git add README.md requirements.txt scripts raw outputs REFERENCE_UPDATE_NOTE.txt DATA_SOURCES_AND_LICENSES.md .gitignore
git commit -m "Initial reproducibility package"
```
