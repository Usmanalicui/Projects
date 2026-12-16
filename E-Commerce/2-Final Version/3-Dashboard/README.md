# Pakistan E-commerce Dashboard

An interactive Streamlit dashboard for the Pakistan e-commerce analysis in this folder. It explores category sales, order status, and cancellation rates.

## Run locally

Install Python 3.10 or newer, then run these commands from this folder:

    python -m pip install -r requirements.txt
    streamlit run app.py

Upload the source CSV or the cleaned CSV when the app opens. The original data file is not included in this repository.

## Supported columns

The original project column names work directly: status, category_name_1, price, qty_ordered, created_at, and increment_id. The cleaned names order_status, category, quantity, date or month_year, and order_id are also supported. Status and category are required; date, price, quantity, and order ID are optional.

## Metric definitions

- Completed item sales is the sum of price for rows marked complete, following the notebook's sales analysis.
- Cancellation rate is canceled line items divided by all line items after filters.
- Orders use distinct increment_id or order_id when available. Otherwise the dashboard reports the row count as the order count.

Sales are not profit or net revenue. The dashboard does not upload or commit the dataset to GitHub; when hosted, upload only data you are allowed to send to that service.
