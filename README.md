# autolytics

Point it at any table of data. It loads it, cleans it, validates reliability, analyses it, charts it, trains 5 regression models to predict numeric targets, and generates an offline report — from a **CLI** or an interactive **Streamlit dashboard**.

```bash
pip install -e ".[dashboard]"

autolytics demo --open                  # messy synthetic health dataset + regression models
autolytics run clinic_visits.xlsx -t systolic_bp --open
autolytics dashboard                    # web UI: upload a file, inspect reliability, predict anything
```

## Pipeline stages

| Stage | What happens |
|---|---|
| **Ingest** | CSV, TSV, Excel, JSON, JSON Lines, Parquet, Feather, SQLite, XML, HTML tables. BOM/UTF-16/CP1252 encoding detection, structural delimiter scoring, malformed CSV row tracking, Excel banner-row header promotion, MultiIndex flattening. |
| **Clean** | `snake_case` names, nested JSON serialization, nullable extension-dtype normalization, `±inf` handling, signed currency/unit/European decimal-comma number parsing, timezone-safe mixed date parsing, case-variant merging, exact deduplication, and imputed-row index tracking (to prevent ML target leakage). |
| **Validate** | Reliability check (0–100 score) surfacing small-sample risk, parsing loss, high missingness, duplicate spikes, constant columns, heavy outliers, and multicollinearity. |
| **Analyse** | Distributions, skew, Pearson/Spearman correlations, Kruskal-Wallis group differences, Cramér's V category associations, time trends, target ranking, and plain-English insights. |
| **Model** | Leakage-safe scikit-learn `Pipeline` (`SimpleImputer`, `StandardScaler`, calendar `DatetimeFeatureExtractor`, `OneHotEncoder`) training **Linear Regression**, **Ridge**, **Lasso**, **Random Forest**, and **Gradient Boosting** with K-Fold / time-series cross-validation, held-out test metrics (`R²`, `RMSE`, `MAE`, `MAPE`), feature driver rankings, live scenario prediction, batch CSV scoring, and `.joblib` bundle export. |
| **Visualise & Report** | Histograms, box plots, correlation & category heatmaps, trends, model leaderboard, actual-vs-predicted, residual diagnostics, and feature importance charts in one offline HTML report (light/dark toggle). |

## Handling health and other personal data

Records often include names, phone numbers or national IDs. autolytics detects likely identifier columns and warns you. Before sharing any output:

```bash
autolytics run records.csv --anonymize hash   # stable pseudonyms
autolytics run records.csv --anonymize drop   # remove the columns
```

## CLI

```
autolytics run FILE [-o DIR] [-t TARGET] [-c config.yaml] [--sheet NAME] [--anonymize hash|drop]
                    [--outliers iqr|zscore|none] [--clip-outliers] [--auto-target] [--no-model]
                    [--cv 5] [--test-size 0.2] [--no-report] [--open] [--dark]
autolytics profile FILE            # column types, missing values, outliers, reliability score
autolytics predict MODEL DATA [-o] # score a new CSV/Excel/Parquet file using a saved .joblib model
autolytics dashboard [FILE]        # Streamlit web dashboard + Regression Lab
autolytics demo                    # synthetic 168-row health dataset
autolytics formats
```

## As a library

```python
import autolytics

res = autolytics.run(
    "visits.csv",
    out_dir="out",
    config=autolytics.Config(target="systolic_bp"),
)
res.df                               # cleaned DataFrame
res.validation.score                 # 0-100 data reliability score
res.modeling.leaderboard()           # comparison across Linear, Ridge, Lasso, RF, GB
pred = autolytics.predict_one(res.modeling, {"age_yrs": 52, "bmi": 28.5, "smoker": True})
print(pred.predicted_value, pred.lower_bound, pred.upper_bound)
```

## Project layout

```text
autolytics/
├── __init__.py          # Public library API
├── config.py            # Validated Config dataclass
├── schemas.py           # Typed data contracts across stages & modeling
├── pipeline.py          # End-to-end pipeline orchestration
├── cli.py               # Typer CLI (run, profile, predict, dashboard, demo)
├── dashboard.py         # Streamlit dashboard entrypoint
├── sample.py            # Synthetic messy dataset generator
├── stages/              # ingest.py, privacy.py, clean.py, validate.py, analyze.py
├── modeling/            # features.py, registry.py, trainer.py, predictor.py
├── reporting/           # visualize.py, report.py
└── ui/                  # state.py, sidebar.py, tabs/{overview,modeling,charts,data,export}.py
tests/                   # Pytest suite covering ingest, clean, modeling, pipeline & UI
```

MIT licensed.
