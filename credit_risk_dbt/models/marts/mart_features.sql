-- mart_features: analytics / optional export table at loan grain
-- Committed model metrics come from the sklearn CSV path (src/preprocessing.py), not this mart.
-- loan_id is the grain key; do not one-hot encode it for training.
-- grade, sub_grade, and int_rate are included for SQL analytics but excluded from
-- sklearn training via LEAKAGE_COLUMNS in src/utils.py when using src/train.py.

{{ config(materialized='table') }}

SELECT
    f.loan_id,
    f.issue_d,
    b.grade,
    b.sub_grade,
    b.income_tier,
    b.home_ownership,
    f.loan_amnt,
    f.int_rate,
    f.dti,
    f.fico_mid,
    f.util_tier,
    f.delinq_2yrs,
    f.open_acc,
    f.pub_rec,
    f.revol_bal,
    f.total_acc,
    f.purpose,
    f.verification_status,
    f.loan_status
FROM {{ ref('fct_loan_performance') }} AS f
LEFT JOIN {{ ref('dim_borrower') }} AS b USING (loan_id)
