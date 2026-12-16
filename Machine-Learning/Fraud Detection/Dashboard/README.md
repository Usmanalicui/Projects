# Fraud Detection Explorer

An interactive Streamlit dashboard for exploring labeled transactions from the Fraud Detection notebook. It summarizes fraud labels by transaction type, compares amount distributions, and charts activity by the dataset's step field when present.

## Run locally

Install Python 3.10 or newer, then run these commands from this folder:

    python -m pip install -r requirements.txt
    streamlit run app.py

Upload the transaction CSV used by the notebook. The raw dataset is not included in this repository.

## Supported columns

Required: type, amount, and isFraud (or equivalent transaction_type, transaction_amount, and is_fraud). Optional: step and isFlaggedFraud.

This dashboard describes the labels in the uploaded file. It does not train or run the notebook's classifier. Amounts on fraud-labeled rows are not verified losses, and the synthetic dataset's rates are not real-world prevalence.
