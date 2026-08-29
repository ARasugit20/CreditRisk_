# Credit Risk PD Pipeline

![CI](https://github.com/ARasugit20/CreditRisk_/actions/workflows/ci.yml/badge.svg)

End-to-end **probability-of-default (PD)** modeling on LendingClub loan data: preprocessing, supervised models (logistic regression, random forest, XGBoost), calibration, SHAP interpretability, portfolio simulation, and segment-level diagnostics.

Repository: [github.com/ARasugit20/CreditRisk_](https://github.com/ARasugit20/CreditRisk_)

## Data platform first

```
lending_club_sample.csv
        │
        ▼  (scripts/load_to_duckdb.py)
DuckDB [raw.loans]
        │
        ▼  (dbt run)
┌─────────────────────────────────────────┐
│  staging/stg_loans                      │  ← clean + type-cast
│  core/dim_borrower                      │  ← borrower segments
│  core/fct_loan_performance              │  ← fact table
│  marts/mart_features                    │  ← feature export
│  marts/mart_default_metrics             │  ← business KPIs
└─────────────────────────────────────────┘
        │
        ▼  (scripts/export_features.py)
data/mart_features*.parquet
        │
        ├── optional mart-backed training: src/train.py
        └── default experiment path: src/preprocessing.py → src/train.py
```

The local warehouse path is implemented by [`scripts/load_to_duckdb.py`](scripts/load_to_duckdb.py), the five SQL models under [`credit_risk_dbt/models/`](credit_risk_dbt/models/), and [`scripts/export_features.py`](scripts/export_features.py). The dimensional core is [`dim_borrower.sql`](credit_risk_dbt/models/core/dim_borrower.sql) plus [`fct_loan_performance.sql`](credit_risk_dbt/models/core/fct_loan_performance.sql); their `ref()` calls make model dependencies explicit.

The warehouse route is an **optional integration path**. The **golden reproducible command** for the committed sample and reported sklearn metrics is:

```bash
bash scripts/run_full_analysis.sh
```

That script uses random stratified splits by default. Temporal holdout metrics require the separate commands in [Temporal Robustness Experiment](#temporal-robustness-experiment). Build and validate only the warehouse layer with:

```bash
bash scripts/run_warehouse.sh
```

See [`docs/WAREHOUSE.md`](docs/WAREHOUSE.md) for the runbook. **PARTIAL — BigQuery portability:** the dbt layer demonstrates a production-style source/staging/core/mart boundary, but the committed profile and SQL are DuckDB-specific. A BigQuery migration requires a BigQuery profile and dialect changes, including date parsing in [`stg_loans.sql`](credit_risk_dbt/models/staging/stg_loans.sql).

## For data/analytics reviewers

- **SQL transformation:** [`stg_loans.sql`](credit_risk_dbt/models/staging/stg_loans.sql) parses/types source fields and filters terminal loan outcomes.
- **dbt modeling and lineage:** [`dbt_project.yml`](credit_risk_dbt/dbt_project.yml) configures the project; model dependencies use `source()` and `ref()` from staging through marts.
- **Dimensional modeling:** [`dim_borrower.sql`](credit_risk_dbt/models/core/dim_borrower.sql) and [`fct_loan_performance.sql`](credit_risk_dbt/models/core/fct_loan_performance.sql) separate borrower dimensions from loan-level facts.
- **Schema tests:** [`tests/schema.yml`](credit_risk_dbt/tests/schema.yml) declares uniqueness, non-null, accepted-value, and KPI checks.
- **Lineage-aware feature construction:** [`mart_features.sql`](credit_risk_dbt/models/marts/mart_features.sql) joins only dbt-managed core models; [`export_features.py`](scripts/export_features.py) exports dated Parquet splits.
- **Local warehouse configuration:** [`profiles.yml`](credit_risk_dbt/profiles.yml) targets `data/credit_risk.duckdb`; the database and Parquet exports are excluded by [`.gitignore`](.gitignore).

## Key modeling decisions

1. **Leakage/proxy exclusion over headline performance.** [`LEAKAGE_COLUMNS`](src/utils.py) and [`outputs/preprocessing_report.json`](outputs/preprocessing_report.json) record 22 excluded fields. The list combines post-origination outcome fields (for example, payments and recoveries) with origination-time lender proxies (`grade`, `sub_grade`, `int_rate`, and funded amount). The committed post-cleanup XGBoost result is ROC AUC **0.7383**, Brier **0.1406**, and ECE **0.0138** in [`results/test_metrics.csv`](results/test_metrics.csv).
2. **PARTIAL — legacy near-0.99 result.** [`outputs/results_summary.txt`](outputs/results_summary.txt) describes an earlier exploratory run near 0.99 AUC when future payment/recovery fields were retained, but the repository does not contain the underlying pre-fix metric artifact. It is context, not a reproducible benchmark.
3. **Threshold is a policy lever.** On the validation split, recall changes from **62.9% at 0.21** to **26.2% at 0.40**, with the corresponding precision trade-off recorded in [`results/threshold_comparison.csv`](results/threshold_comparison.csv).
4. **Temporal validation is the reality check.** XGBoost ROC AUC moves from **0.7377** on the random experiment to **0.7073** on the temporal experiment, a decrease of about **3.0 percentage points**, in [`results/split_comparison.csv`](results/split_comparison.csv).

| Model | ROC AUC | PR AUC | Brier | ECE |
|-------|---------|--------|-------|-----|
| XGBoost | 0.738 | 0.417 | 0.141 | 0.014 |
| Random Forest | 0.736 | 0.413 | 0.141 | 0.014 |
| Logistic Regression | 0.734 | 0.414 | 0.205 | 0.243 |

The table is the stratified random holdout at threshold 0.40; full values are in [`results/test_metrics.csv`](results/test_metrics.csv) and [`results/metrics.json`](results/metrics.json). Temporal holdout values are in [`results/temporal_test_metrics.csv`](results/temporal_test_metrics.csv).

**What drives default (SHAP, XGBoost).** The three strongest signals are **loan term** (36 vs 60 months—longer terms carry higher PD), **recent credit activity** (`acc_open_past_24mths`), and **debt-to-income (`dti`)**. Together they capture affordability and recent credit-seeking behavior beyond raw FICO alone. See `outputs/shap_feature_importance.csv` and the pinned summary plot below.

**Key figures**

| Figure | Description |
|--------|-------------|
| ![Reliability diagrams](docs/figures/reliability_diagrams.png) | Calibrated predicted vs observed default rates by model |
| ![SHAP summary](docs/figures/shap_summary.png) | Global feature impact on PD (XGBoost) |

Interview talking points (PD vs LGD, PR-AUC, calibration, temporal splits, fairness): **[docs/INTERVIEW.md](docs/INTERVIEW.md)**.

Model documentation: **[docs/MODEL_CARD.md](docs/MODEL_CARD.md)**.

## Known limitations / what I would build next

- The near-0.99 pre-fix result has no committed metric artifact; a reproducible before/after leakage experiment would be required to promote it beyond PARTIAL evidence.
- Schema tests currently validate keys, targets, dates, and KPI fields in [`credit_risk_dbt/tests/schema.yml`](credit_risk_dbt/tests/schema.yml); production coverage would add freshness and business-range tests.
- The SQL models use DuckDB-specific functions. Porting to BigQuery requires a second adapter profile plus tested SQL compatibility, not only a configuration swap.
- Fair-lending analysis is not implemented. [`src/segment_analysis.py`](src/segment_analysis.py) reports operational segments, but it is not a demographic fairness audit.
- Results use the committed 100,000-row LendingClub sample described in [`outputs/preprocessing_report.json`](outputs/preprocessing_report.json), not the full Kaggle corpus.

## What This Project Does

| Stage | Module | Purpose |
|-------|--------|---------|
| Preprocess | `src/preprocessing.py`, `src/pipeline.py` | Filter targets, engineer features, sklearn `Pipeline` + `ColumnTransformer`, train-only fit |
| Train | `src/train.py` | Baseline + tree/boosted models |
| Tune | `src/tune.py` | `GridSearchCV` with average precision; learning curves |
| Evaluate | `src/evaluate.py` | ROC AUC, PR AUC, Brier, ECE, bootstrap CIs |
| Calibrate | `src/calibration.py`, `src/reliability_diagrams.py` | Platt scaling, reliability diagrams |
| Explain | `src/shap_analysis.py` | SHAP summary, importance, dependence |
| Segment | `src/segment_analysis.py` | Performance by grade and loan purpose |
| NLP | `src/nlp_analysis.py` | Borrower text frequencies (charged-off vs paid) |
| Explore | `notebooks/eda.ipynb`, `notebooks/results_summary.ipynb` | EDA and output dashboard |

## Data Sources

| File | Label | Notes |
|------|-------|-------|
| `data/lending_club_sample.csv` | **Real** (demo subset) | ~100k-row reservoir sample shipped for reproducibility |
| `data/accepted_2007_to_2018Q4.csv` | **Real** (full Kaggle) | **Gitignored** — download locally; never commit |
| `tests/conftest.py` fixtures | **Synthetic** | Tiny frames for CI leakage tests only |

Do not commit Kaggle credentials or the full raw LendingClub CSV.

## Data Setup

**Raw data:** `data/lending_club_sample.csv` is included (~71MB, real LendingClub reservoir sample).

**Processed splits** (`processed_*.csv`, `temporal_processed_*.csv`) are **not** stored in git — regenerate locally:

```bash
pip install -r requirements.txt
bash scripts/run_full_analysis.sh
```

Or preprocess only:

```bash
python src/preprocessing.py
# Temporal robustness split:
python src/preprocessing.py --split-strategy temporal --train-end-date 2015-12-31 --validation-end-date 2016-12-31 --output-prefix temporal_
```

## Quick Start (developers)

**Golden path (reproduces committed sklearn artifacts on the bundled sample):**

```bash
pip install -r requirements.txt
python -m nltk.downloader punkt stopwords   # first run only, for nlp_analysis.py
bash scripts/run_full_analysis.sh
```

This uses **random stratified splits** by default. The headline table above is from that path (`results/test_metrics.csv`). Temporal metrics require the commands in [Temporal Robustness Experiment](#temporal-robustness-experiment).

The runner **fails fast** if `data/` is missing or contains no usable CSV, with instructions to add local data.

Or step-by-step (requires raw input only if `data/lending_club_sample.csv` is absent):

```bash
pip install -r requirements.txt
python src/sample_data.py --mode random --rows 100000
python src/preprocessing.py
python src/train.py --include-xgboost
python src/tune.py
MPLBACKEND=Agg python src/evaluate.py
MPLBACKEND=Agg python src/calibration.py
MPLBACKEND=Agg python src/reliability_diagrams.py
MPLBACKEND=Agg python src/portfolio_simulation.py
MPLBACKEND=Agg python src/shap_analysis.py
python src/segment_analysis.py
python src/nlp_analysis.py
MPLBACKEND=Agg python src/ablation.py --train-sample-size 0
python src/compare_experiments.py
```

## CI

GitHub Actions (`.github/workflows/ci.yml`) runs **ruff** on `src/` and `tests/`, and **pytest** on `tests/` (including leakage checks in `tests/test_no_leakage.py`).

```bash
pip install pytest ruff
ruff check src tests
pytest tests/ -v
```

## Expected Files

Place the Kaggle LendingClub accepted-loans CSV under `data/` and saved model artifacts under `models/`.

Default data names searched:

- committed raw sample: `data/lending_club_sample.csv` (default input to `preprocessing.py`)
- generated sample: `data/lending_club_sample.csv` via `src/sample_data.py` when the full Kaggle file is present locally
- full Kaggle dump (gitignored): `data/accepted_2007_to_2018Q4.csv`
- regenerated splits: `data/processed_train.csv` and `data/processed_test.csv`

**Data directory layout:** Keep CSVs directly under the project `data/` folder. Do not nest another project tree inside `data/`.

Default model artifact names searched:

- Logistic regression: `logistic_regression.pkl`, `logreg.pkl`, `lr_model.pkl`
- Random forest: `random_forest.pkl`, `rf.pkl`, `rf_model.pkl`
- XGBoost: `xgboost.pkl`, `xgb.pkl`, `xgb_model.pkl`, `xgboost.json`
- MLP: `mlp.pkl`, `mlp_model.pkl`, `neural_network.pkl`

The preprocessing script filters `loan_status` to Fully Paid / Charged Off, drops leakage features, imputes and encodes features, and creates stratified 70/15/15 splits (or optional temporal splits by `issue_d`).

## New Module Outputs (`outputs/`)

| Artifact | Produced by |
|----------|-------------|
| `learning_curves.png` | `src/tune.py` |
| `segment_performance.csv` | `src/segment_analysis.py` |
| `segment_calibration_by_grade.png` | `src/segment_analysis.py` |
| `nlp_top_words.png`, `nlp_top_bigrams.png` | `src/nlp_analysis.py` |
| `reliability_diagrams.png`, `shap_*.png` | existing analysis modules |

Serialized preprocessing artifact: `models/preprocessing_pipeline.pkl` (gitignored; regenerate via `preprocessing.py`).

## Temporal Robustness Experiment

```bash
python src/preprocessing.py --split-strategy temporal --train-end-date 2015-12-31 --validation-end-date 2016-12-31 --output-prefix temporal_
python src/train.py --include-xgboost --train-path data/temporal_processed_train.csv --validation-path data/temporal_processed_validation.csv --model-suffix _temporal --results-prefix temporal_
MPLBACKEND=Agg python src/evaluate.py --test-path data/temporal_processed_test.csv --model-suffix _temporal --results-prefix temporal_ --bootstrap-samples 200
python src/compare_experiments.py
```

## Knowledge Sources & Implementation Map

This project applies techniques from **Fabio Nelli**, *Python Data Analytics: With Pandas, NumPy, and Matplotlib* (2nd ed., Apress, 2018), accessed via [Skillsoft](https://www.skillsoft.com/book/python-data-analytics-with-pandas-numpy-and-matplotlib-second-edition-52ebe53b-efba-4688-a70d-c3c333b6aa36).

| Book chapter (Nelli, 2nd ed.) | Technique | Where used in this repo |
|-------------------------------|-----------|-------------------------|
| **Ch 6 — Pandas in Depth: Data Manipulation** | `groupby`, aggregations, pivot tables, method chaining | `notebooks/eda.ipynb`, `src/segment_analysis.py` |
| **Ch 7 — Data Visualization with Matplotlib** | Custom `rcParams`, multi-panel figures | `src/plot_style.py`, `src/segment_analysis.py`, `src/tune.py`, `src/nlp_analysis.py` |
| **Ch 13 — Textual Data Analysis with NLTK** | Tokenization, `FreqDist`, bigrams | `src/nlp_analysis.py` |
| **Ch 3 — The NumPy Library** | Vectorized numeric transforms (`log1p`, array ops) | `src/preprocessing.py` (`add_engineered_features`) |
| **Ch 8 — Machine Learning with Scikit-Learn** | Pipelines, `ColumnTransformer`, `GridSearchCV` | `src/pipeline.py`, `src/tune.py`, `src/calibration.py` |

### Citation (APA)

> Nelli, F. (2018). *Python data analytics: With Pandas, NumPy, and Matplotlib* (2nd ed.). Apress. https://www.skillsoft.com/book/python-data-analytics-with-pandas-numpy-and-matplotlib-second-edition-52ebe53b-efba-4688-a70d-c3c333b6aa36

Additional references used in the modeling stack:

- Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions (SHAP). *NeurIPS*.
- scikit-learn documentation: probability calibration (`CalibratedClassifierCV`), `learning_curve`, stratified cross-validation.

## Dependencies

See `requirements.txt`. New library for text analysis: **`nltk>=3.8`**.
