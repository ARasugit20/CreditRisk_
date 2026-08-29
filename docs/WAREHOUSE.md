# dbt + DuckDB Warehouse Runbook

Features for modeling are built in SQL with explicit origination dates, then exported as Parquet for optional use by the sklearn training entry point.

## Quick run

```bash
python3 scripts/load_to_duckdb.py
cd credit_risk_dbt && dbt run --profiles-dir . && dbt test --profiles-dir . && cd ..
python3 scripts/export_features.py
```

Or from repo root:

```bash
bash scripts/run_warehouse.sh
```

## Models

| Layer | Model | Purpose |
|-------|--------|---------|
| staging | `stg_loans` | Clean types, parse `issue_d`, binary `loan_status` |
| core | `dim_borrower` | Borrower segments (income tier, grade) |
| core | `fct_loan_performance` | Loan-level facts + derived FICO/util tiers |
| marts | `mart_features` | ML export grain (origination fields plus target label) |
| marts | `mart_default_metrics` | Default rate by grade × vintage |

The script stops after export; it does not retrain models or change committed result files.

## Boundaries vs the sklearn CSV path

| Topic | Warehouse mart | Default sklearn path (`run_full_analysis.sh`) |
|-------|----------------|-----------------------------------------------|
| Golden reproducible command | `bash scripts/run_warehouse.sh` | `bash scripts/run_full_analysis.sh` |
| Raw input | `data/lending_club_sample.csv` (committed) | same |
| Target universe | `stg_loans.sql` keeps Default + policy charge-off labels | `preprocessing.py` keeps Fully Paid + Charged Off only |
| Leakage policy | exports `grade`, `sub_grade`, `int_rate` for analytics | drops 22 fields in `src/utils.py` `LEAKAGE_COLUMNS` |
| Grain key | `loan_id` must not be used as a model feature | identifiers dropped before feature engineering |
| Temporal export cutoffs | train ≤ 2015-12-31, val ≤ 2016-12-31 in `export_features.py` | `preprocessing.py` defaults to 2014/2015 unless `--split-strategy temporal` flags are set |

Committed headline metrics in `results/test_metrics.csv` and `results/temporal_test_metrics.csv` were produced by the sklearn CSV pipeline, not by training directly on this mart.

## BigQuery portability (PARTIAL)

The source/staging/core/mart architecture maps to a cloud warehouse pattern, but the current implementation is tested only with DuckDB. Moving it to BigQuery requires:

1. A BigQuery adapter and profile to replace `credit_risk_dbt/profiles.yml`.
2. SQL dialect changes for DuckDB-specific expressions in `models/staging/stg_loans.sql`, including `try_strptime`, `try_cast`, and `::DATE`.
3. A BigQuery CI target that runs the same dbt schema tests.

This is not currently a configuration-only swap.
