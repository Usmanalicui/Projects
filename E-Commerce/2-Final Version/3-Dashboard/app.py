from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st


ALIASES = {
    "date": {"created_at", "working_date", "date", "order_date", "transaction_date", "month_year"},
    "status": {"order_status", "status"},
    "category": {"category", "category_name_1", "product_category"},
    "price": {"price", "unit_price", "item_price"},
    "quantity": {"quantity", "qty_ordered", "qty"},
    "order_id": {"increment_id", "order_id", "transaction_id"},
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


def normalize_status(value: object) -> str:
    text = str(value).strip().lower().replace("_", " ")
    if text in {"complete", "completed", "received", "paid"}:
        return "Completed"
    if text in {"canceled", "cancelled", "closed"}:
        return "Cancelled"
    if text in {"refund", "refunded", "order refunded"}:
        return "Refunded"
    if text in {"pending", "processing"}:
        return "Pending"
    return "Other"


def read_upload(upload) -> pd.DataFrame:
    raw = pd.read_csv(upload, low_memory=False, encoding_errors="replace")
    frame = standardize_columns(raw)
    missing = [column for column in ("status", "category") if column not in frame.columns]
    if missing:
        raise ValueError(
            "Required columns were not found: " + ", ".join(missing)
            + ". Expected a status column and a category column."
        )
    frame["status"] = frame["status"].map(normalize_status)
    frame["category"] = frame["category"].fillna("Unknown").astype(str).str.strip()
    if "date" in frame.columns:
        frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    if "price" in frame.columns:
        frame["price"] = pd.to_numeric(
            frame["price"].astype(str).str.replace(",", "", regex=False), errors="coerce"
        )
    if "quantity" in frame.columns:
        frame["quantity"] = pd.to_numeric(
            frame["quantity"].astype(str).str.replace(",", "", regex=False), errors="coerce"
        )
    return frame


def compact_number(value: float) -> str:
    return f"{value:,.0f}"


st.set_page_config(page_title="Pakistan E-commerce Dashboard", page_icon="🛍️", layout="wide")
st.title("Pakistan E-commerce Performance")
st.caption("Interactive category, order-status, and sales analysis for the project dataset.")

uploaded = st.file_uploader("Upload the source or cleaned CSV", type=["csv"])
if uploaded is None:
    snapshot = pd.read_csv(Path(__file__).with_name("notebook_snapshot.csv"))
    selected_snapshot_categories = st.multiselect(
        "Snapshot categories", sorted(snapshot["category"].tolist()),
        default=sorted(snapshot["category"].tolist())
    )
    visible_snapshot = snapshot[snapshot["category"].isin(selected_snapshot_categories)].copy()
    if visible_snapshot.empty:
        st.info("Choose one or more categories to view the saved notebook summary.")
        st.stop()

    snapshot_rows = int(visible_snapshot["rows"].sum())
    snapshot_completed = int(visible_snapshot["completed_rows"].sum())
    snapshot_cancelled = int(visible_snapshot["cancelled_rows"].sum())
    snapshot_cancel_rate = snapshot_cancelled / snapshot_rows if snapshot_rows else 0
    snapshot_metrics = st.columns(4)
    snapshot_metrics[0].metric("Rows in notebook summary", f"{snapshot_rows:,}")
    snapshot_metrics[1].metric("Completed rows", f"{snapshot_completed:,}")
    snapshot_metrics[2].metric("Cancellation rate", f"{snapshot_cancel_rate:.1%}")
    snapshot_metrics[3].metric(
        "Reported total_price, all statuses",
        f"{visible_snapshot['total_price_all_statuses'].sum():,.0f}"
    )

    snapshot_left, snapshot_right = st.columns(2)
    with snapshot_left:
        st.subheader("Completed rows by category")
        completed_chart = visible_snapshot.sort_values("completed_rows", ascending=True)
        figure = px.bar(
            completed_chart, x="completed_rows", y="category", orientation="h",
            labels={"completed_rows": "Completed rows", "category": "Category"}
        )
        figure.update_layout(margin=dict(t=20, b=10), yaxis_title="")
        st.plotly_chart(figure, use_container_width=True)
    with snapshot_right:
        st.subheader("Cancellation rate by category")
        cancellation_chart = visible_snapshot.sort_values("cancellation_rate", ascending=True)
        figure = px.bar(
            cancellation_chart, x="cancellation_rate", y="category", orientation="h",
            labels={"cancellation_rate": "Cancelled rows / all rows", "category": "Category"}
        )
        figure.update_xaxes(tickformat=".0%")
        figure.update_layout(margin=dict(t=20, b=10), yaxis_title="")
        st.plotly_chart(figure, use_container_width=True)

    st.dataframe(
        visible_snapshot.rename(columns={
            "rows": "Rows",
            "completed_rows": "Completed rows",
            "cancelled_rows": "Cancelled rows",
            "total_price_all_statuses": "Reported total_price across all statuses",
            "cancellation_rate": "Cancellation rate",
        }),
        use_container_width=True, hide_index=True
    )
    st.caption(
        "This snapshot is transcribed from Overall_summary.ipynb. Counts are row counts, not distinct "
        "orders. total_price includes every status in the notebook. Upload the source CSV above for "
        "date filters and fresh calculations."
    )
    st.stop()

try:
    data = read_upload(uploaded)
except Exception as exc:
    st.error(str(exc))
    st.stop()

st.sidebar.header("Filters")
categories = sorted(data["category"].dropna().unique().tolist())
selected_categories = st.sidebar.multiselect("Categories", categories, default=categories)
statuses = sorted(data["status"].dropna().unique().tolist())
selected_statuses = st.sidebar.multiselect("Order status", statuses, default=statuses)

filtered = data[
    data["category"].isin(selected_categories) & data["status"].isin(selected_statuses)
].copy()

if "date" in filtered.columns and filtered["date"].notna().any():
    valid_dates = filtered["date"].dropna()
    minimum_date = valid_dates.min().date()
    maximum_date = valid_dates.max().date()
    if minimum_date < maximum_date:
        selected_dates = st.sidebar.date_input(
            "Order date range", value=(minimum_date, maximum_date),
            min_value=minimum_date, max_value=maximum_date
        )
        if isinstance(selected_dates, (tuple, list)) and len(selected_dates) == 2:
            start_date, end_date = selected_dates
            filtered = filtered[filtered["date"].dt.date.between(start_date, end_date)]
    else:
        st.sidebar.caption("The uploaded data contains one date only.")

if filtered.empty:
    st.warning("No rows match these filters. Change the selections in the sidebar.")
    st.stop()

completed = filtered[filtered["status"] == "Completed"]
cancelled_count = int((filtered["status"] == "Cancelled").sum())
cancel_rate = cancelled_count / len(filtered) if len(filtered) else 0
if "order_id" in filtered.columns:
    order_count = int(filtered["order_id"].nunique(dropna=True))
else:
    order_count = len(filtered)

metric_cols = st.columns(4)
metric_cols[0].metric("Line items", compact_number(len(filtered)))
metric_cols[1].metric("Orders", compact_number(order_count))
metric_cols[2].metric(
    "Completed item sales",
    compact_number(completed["price"].sum()) if "price" in completed else "Unavailable"
)
metric_cols[3].metric("Cancellation rate", f"{cancel_rate:.1%}")

if "price" not in filtered.columns:
    st.warning("No price column was found. Sales charts are hidden; status and category analysis remain available.")

left, right = st.columns((1.6, 1))
with left:
    st.subheader("Completed item sales over time")
    if "date" in completed.columns and "price" in completed.columns:
        trend_data = completed.dropna(subset=["date", "price"]).copy()
        if not trend_data.empty:
            trend_data["month"] = trend_data["date"].dt.to_period("M").dt.to_timestamp()
            monthly = trend_data.groupby(["month", "category"], as_index=False)["price"].sum()
            monthly = monthly.rename(columns={"price": "completed_item_sales"})
            figure = px.line(
                monthly, x="month", y="completed_item_sales", color="category",
                markers=True, labels={"month": "Month", "completed_item_sales": "Price total"}
            )
            figure.update_layout(legend_title_text="Category", margin=dict(t=20, b=10))
            st.plotly_chart(figure, use_container_width=True)
        else:
            st.info("No valid date and price rows are available for the selected filters.")
    else:
        st.info("Add a date and price column to show the monthly sales trend.")

with right:
    st.subheader("Order status mix")
    status_counts = filtered["status"].value_counts().rename_axis("status").reset_index(name="line_items")
    figure = px.pie(status_counts, names="status", values="line_items", hole=0.58)
    figure.update_layout(margin=dict(t=20, b=10), legend_title_text="Status")
    st.plotly_chart(figure, use_container_width=True)

lower_left, lower_right = st.columns(2)
with lower_left:
    st.subheader("Completed item sales by category")
    if "price" in completed.columns and completed["price"].notna().any():
        category_sales = (
            completed.groupby("category", as_index=False)["price"].sum()
            .sort_values("price", ascending=True)
        )
        category_sales = category_sales.rename(columns={"price": "completed_item_sales"})
        figure = px.bar(
            category_sales, x="completed_item_sales", y="category", orientation="h",
            labels={"category": "Category", "completed_item_sales": "Price total"}
        )
        figure.update_layout(margin=dict(t=20, b=10), yaxis_title="")
        st.plotly_chart(figure, use_container_width=True)
    else:
        st.info("No completed item prices are available.")

with lower_right:
    st.subheader("Cancellation rate by category")
    category_status = filtered.assign(
        is_cancelled=filtered["status"].eq("Cancelled")
    ).groupby("category", as_index=False).agg(
        line_items=("status", "size"), cancelled_items=("is_cancelled", "sum")
    )
    category_status["cancellation_rate"] = (
        category_status["cancelled_items"] / category_status["line_items"]
    )
    category_status = category_status.sort_values("cancellation_rate", ascending=True)
    figure = px.bar(
        category_status, x="cancellation_rate", y="category", orientation="h",
        hover_data=["line_items", "cancelled_items"],
        labels={"category": "Category", "cancellation_rate": "Cancelled line-item rate"}
    )
    figure.update_xaxes(tickformat=".0%")
    figure.update_layout(margin=dict(t=20, b=10), yaxis_title="")
    st.plotly_chart(figure, use_container_width=True)

with st.expander("View filtered records"):
    st.dataframe(filtered.head(500), use_container_width=True, hide_index=True)
    st.caption("Showing up to 500 rows in the preview.")
    st.download_button(
        "Download filtered CSV",
        data=filtered.to_csv(index=False).encode("utf-8"),
        file_name="ecommerce_filtered.csv",
        mime="text/csv"
    )

st.caption(
    "Sales uses the sum of price on completed line items, matching the notebook's category analysis. "
    "It is not profit or net revenue. Cancellation rate is calculated on filtered line items."
)



