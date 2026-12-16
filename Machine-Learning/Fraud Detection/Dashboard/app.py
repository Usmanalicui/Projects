from __future__ import annotations

import re

import pandas as pd
import plotly.express as px
import streamlit as st


st.set_page_config(page_title="Fraud Detection Explorer", page_icon="🔎", layout="wide")

ALIASES = {
    "amount": {"amount", "transaction_amount"},
    "type": {"type", "transaction_type"},
    "is_fraud": {"is_fraud", "isfraud", "fraud", "fraud_label"},
    "step": {"step", "time_step"},
    "is_flagged_fraud": {"is_flagged_fraud", "isflaggedfraud", "flagged_fraud"},
}


def clean_header(value: object) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(value).strip().lower()).strip("_")


def standardize_columns(frame: pd.DataFrame) -> pd.DataFrame:
    lookup: dict[str, str] = {}
    for target, candidates in ALIASES.items():
        for column in frame.columns:
            if clean_header(column) in candidates:
                lookup[column] = target
                break
    return frame.rename(columns=lookup)


def as_binary(series: pd.Series) -> pd.Series:
    values = series.astype(str).str.strip().str.lower()
    mapping = {
        "1": 1, "1.0": 1, "true": 1, "yes": 1, "fraud": 1,
        "0": 0, "0.0": 0, "false": 0, "no": 0, "legitimate": 0,
    }
    return values.map(mapping)


def read_upload(upload) -> pd.DataFrame:
    raw = pd.read_csv(upload, low_memory=False, encoding_errors="replace")
    frame = standardize_columns(raw)
    missing = [column for column in ("amount", "type", "is_fraud") if column not in frame.columns]
    if missing:
        raise ValueError(
            "Required columns were not found: " + ", ".join(missing)
            + ". Expected transaction amount, type, and fraud label columns."
        )
    frame["amount"] = pd.to_numeric(
        frame["amount"].astype(str).str.replace(",", "", regex=False), errors="coerce"
    )
    frame["type"] = frame["type"].fillna("Unknown").astype(str).str.strip()
    frame["is_fraud"] = as_binary(frame["is_fraud"])
    if "step" in frame.columns:
        frame["step"] = pd.to_numeric(frame["step"], errors="coerce")
    if "is_flagged_fraud" in frame.columns:
        frame["is_flagged_fraud"] = as_binary(frame["is_flagged_fraud"])
    return frame.dropna(subset=["amount", "type", "is_fraud"])


st.title("Fraud Detection Explorer")
st.caption("Explore labeled transaction patterns and the dataset's built-in fraud flag.")

st.subheader("Saved notebook results")
st.write(
    "These are selected outputs already saved in the Fraud Detection notebook. The rows come from "
    "different model runs, so their metrics are not directly comparable."
)
results = pd.DataFrame([
    {
        "Run": "Logistic Regression, class balanced",
        "Fraud precision": 0.03,
        "Fraud recall": 0.92,
        "Fraud F1": 0.06,
        "Source": "Notebook classification report",
    },
    {
        "Run": "Logistic Regression, oversampled",
        "Fraud precision": None,
        "Fraud recall": None,
        "Fraud F1": 0.1482,
        "Source": "Best threshold search on test labels",
    },
    {
        "Run": "XGBoost",
        "Fraud precision": 0.87,
        "Fraud recall": 0.88,
        "Fraud F1": 0.88,
        "Source": "Threshold selected on the same test labels",
    },
])
st.dataframe(results, use_container_width=True, hide_index=True)
st.warning(
    "The notebook selects its final XGBoost threshold using the test labels. That makes the reported "
    "test scores optimistic; choose a threshold on validation data before treating them as final."
)

st.subheader("Explore transaction records")
uploaded = st.file_uploader("Upload the transaction CSV", type=["csv"])

if uploaded is None:
    st.info(
        "The transaction dataset is not stored in this repository. Upload the CSV used by the "
        "Fraud Detection notebook. Expected columns: type, amount, and isFraud. The app also "
        "recognizes isFlaggedFraud and step when present."
    )
    st.markdown(
        "For a local demo, install the packages in requirements.txt and run streamlit run app.py from this folder."
    )
    st.stop()

try:
    data = read_upload(uploaded)
except Exception as exc:
    st.error(str(exc))
    st.stop()

if data.empty:
    st.error("No usable rows remain after reading the amount and fraud label columns.")
    st.stop()

st.sidebar.header("Filters")
types = sorted(data["type"].unique().tolist())
selected_types = st.sidebar.multiselect("Transaction types", types, default=types)
filtered = data[data["type"].isin(selected_types)].copy()

if filtered.empty:
    st.warning("No rows match these filters. Change the selections in the sidebar.")
    st.stop()

fraud = filtered["is_fraud"].eq(1)
fraud_count = int(fraud.sum())
fraud_rate = float(fraud.mean()) if len(filtered) else 0.0
fraud_amount = float(filtered.loc[fraud, "amount"].sum())

metric_cols = st.columns(4)
metric_cols[0].metric("Transactions", f"{len(filtered):,}")
metric_cols[1].metric("Fraud-labeled transactions", f"{fraud_count:,}")
metric_cols[2].metric("Fraud label rate", f"{fraud_rate:.3%}")
metric_cols[3].metric("Amount on fraud-labeled rows", f"{fraud_amount:,.2f}")

st.info(
    "This is descriptive analysis of labeled data. It does not train or run a fraud prediction model, "
    "and the amount on fraud-labeled rows is not a verified loss estimate."
)

left, right = st.columns((1.4, 1))
with left:
    st.subheader("Fraud labels by transaction type")
    type_summary = filtered.assign(
        is_fraud_row=filtered["is_fraud"].eq(1).astype(int)
    ).groupby("type", as_index=False).agg(
        transactions=("is_fraud_row", "size"),
        fraud_transactions=("is_fraud_row", "sum")
    )
    type_summary["fraud_rate"] = (
        type_summary["fraud_transactions"] / type_summary["transactions"]
    )
    type_summary = type_summary.sort_values("fraud_transactions", ascending=True)
    figure = px.bar(
        type_summary, x="fraud_transactions", y="type", orientation="h",
        color="fraud_rate", hover_data=["transactions"],
        labels={
            "type": "Transaction type",
            "fraud_transactions": "Fraud-labeled transactions",
            "fraud_rate": "Label rate",
        },
        color_continuous_scale="Teal"
    )
    figure.update_layout(margin=dict(t=20, b=10), yaxis_title="")
    st.plotly_chart(figure, use_container_width=True)

with right:
    st.subheader("Transaction amount distribution")
    positive_amounts = filtered[filtered["amount"] > 0].copy()
    positive_amounts["label"] = positive_amounts["is_fraud"].map({0: "Not fraud", 1: "Fraud"})
    if not positive_amounts.empty:
        figure = px.box(
            positive_amounts, x="label", y="amount", color="label", points=False,
            log_y=True,
            labels={"label": "Dataset label", "amount": "Transaction amount (log scale)"}
        )
        figure.update_layout(showlegend=False, margin=dict(t=20, b=10))
        st.plotly_chart(figure, use_container_width=True)
    else:
        st.info("No positive transaction amounts are available for a log-scale comparison.")

if "step" in filtered.columns and filtered["step"].notna().any():
    st.subheader("Fraud-labeled activity by dataset step")
    step_summary = filtered.groupby("step", as_index=False).agg(
        transactions=("is_fraud", "size"),
        fraud_transactions=("is_fraud", "sum"),
    )
    fraud_amount_by_step = (
        filtered.loc[filtered["is_fraud"].eq(1)]
        .groupby("step")["amount"].sum()
        .rename("amount_on_fraud_rows")
    )
    step_summary = step_summary.join(fraud_amount_by_step, on="step")
    step_summary["fraud_rate"] = (
        step_summary["fraud_transactions"] / step_summary["transactions"]
    )
    figure = px.line(
        step_summary, x="step", y="fraud_transactions", markers=True,
        hover_data=["transactions", "fraud_rate", "amount_on_fraud_rows"],
        labels={"step": "Dataset step", "fraud_transactions": "Fraud-labeled transactions"}
    )
    figure.update_layout(margin=dict(t=20, b=10))
    st.plotly_chart(figure, use_container_width=True)
    st.caption("The notebook defines step as a time index. The app preserves that unit without converting it to a clock time.")

if "is_flagged_fraud" in filtered.columns and filtered["is_flagged_fraud"].notna().any():
    flagged = filtered["is_flagged_fraud"].eq(1)
    actual = filtered["is_fraud"].eq(1)
    flag_precision = float((flagged & actual).sum() / flagged.sum()) if flagged.sum() else 0.0
    flag_recall = float((flagged & actual).sum() / actual.sum()) if actual.sum() else 0.0
    st.subheader("Dataset flag compared with the fraud label")
    flag_cols = st.columns(2)
    flag_cols[0].metric("Built-in flag precision", f"{flag_precision:.2%}")
    flag_cols[1].metric("Built-in flag recall", f"{flag_recall:.2%}")
    st.caption("These describe the isFlaggedFraud field in the uploaded file; they are not model evaluation results.")

with st.expander("View filtered records"):
    preview = filtered.head(500).copy()
    preview["is_fraud"] = preview["is_fraud"].map({0: "No", 1: "Yes"})
    if "is_flagged_fraud" in preview.columns:
        preview["is_flagged_fraud"] = preview["is_flagged_fraud"].map({0: "No", 1: "Yes"})
    st.dataframe(preview, use_container_width=True, hide_index=True)
    st.caption("Showing up to 500 rows in the preview.")
    st.download_button(
        "Download filtered CSV",
        data=filtered.to_csv(index=False).encode("utf-8"),
        file_name="fraud_filtered.csv",
        mime="text/csv"
    )

st.caption(
    "This project uses a synthetic financial transaction dataset. Rates in the upload are not "
    "estimates of real-world fraud prevalence. Use only data you are authorized to upload."
)


