# Agentic-AI

Agentic-AI is a modular assistant for real-world tabular data. It can load CSV, Excel, Parquet and JSON files; infer what columns mean; screen for data-quality and business problems; create professional graphs; produce HTML/Markdown/DOCX/PDF reports; compare baseline ML models; run read-only SQL; and prepare validated Power BI assets.

## What makes this build different

- **Generic, not dataset-specific.** There is no cancellation-only or ecommerce-only core.
- **Schema before analysis.** IDs, date parts and text are excluded from invalid sums, correlations and date parsing.
- **Rows are not automatically treated as business entities.** The system reports all detected identifier cardinalities and identifies likely row-level and business-level IDs separately.
- **Evidence before language.** Python computes the findings; Gemini may help plan or explain them but cannot replace verification.
- **Safe cleaning.** Automatic analysis audits data but does not silently modify it. Applied cleaning creates an undo snapshot.
- **Honest Power BI output.** It creates import-ready data, a dictionary, DAX and blueprints. It does not pretend to create a finished `.pbix`.
- **Honest ML metrics.** Holdout and cross-validation metrics are calculated from actual predictions, with a dummy baseline included.

## Quick Windows setup

1. Extract the folder to `D:\Agentic-AI` or another location.
2. Copy `.env.example` to `.env`.
3. Add your Gemini key to `.env`. Gemini is optional; local analysis still works without it.
4. Double-click `Install_Requirements_Windows.bat` once.
5. Put datasets inside `datasets`.
6. Double-click `Start_Agentic_AI.bat`.

## Useful commands

```text
list datasets
load sales.csv
inspect workbook.xlsx sheets
understand this dataset
audit data quality
discover problems
analyze this dataset
create professional graphs
create HTML PDF and Word report
create Power BI package
train model target churn
SELECT region, SUM(revenue) FROM data GROUP BY region
remember customer_id is identifier
feedback: region should be treated as a geography field
apply safe cleaning
undo
```

## Automatic analysis flow

```text
Load safely
→ infer schema and grain
→ audit quality
→ discover and rank evidence-based signals
→ create professional charts
→ write executive report
→ optionally prepare Power BI assets or ML baselines
```

## Automatic problem discovery checks

- missing data, duplicates and constant columns
- row grain versus distinct entity counts
- potentially adverse status/outcome rates
- category concentration
- segment differences in valid measures
- numeric outliers and suspicious negative values
- time trends from validated date columns
- strong relationships among valid numeric measures

The system labels these as screening signals. It does not claim that correlation proves causality or that a negative-looking status has the same business meaning in every domain.

## Main folders

```text
app.py / agent.py / planner.py / executor.py
    Core request pipeline

data_manager.py / schema_analyzer.py
    Shared data state, loading, snapshots and semantic roles

tools/
    File, cleaning, discovery, visualization, reporting, Power BI, ML, SQL and utility tools

datasets/
    Input files

charts/ reports/ models/ powerbi_exports/
    Generated outputs

memory/
    Conversation, feedback and dataset role corrections
```

## Testing

Run from the project folder:

```text
python -m unittest discover -s tests -v
```

The tests verify tool loading, filename safety, identifier/date handling, generic discovery, charts, reports, Power BI measures, read-only SQL and stop-on-load-failure behavior.

## Boundaries

This build is designed for normal tabular business data. Images, audio, raw PDFs, large-scale distributed computing, specialized scientific formats, causal inference, production model deployment, live web research and arbitrary code execution require separate controlled modules. Regulated decisions still require human review.
