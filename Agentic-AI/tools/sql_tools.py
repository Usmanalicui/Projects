from __future__ import annotations

import re
import sqlite3
from pathlib import Path

import pandas as pd

from config import DATASETS_DIR
from data_manager import DataManager


class SQLTools:
    def __init__(self, data_manager: DataManager):
        self.data = data_manager

    @staticmethod
    def _safe_table(name: str) -> str:
        return re.sub(r"[^a-zA-Z0-9_]+", "_", name).strip("_") or "data"

    def query_dataset(self, query: str, table_name: str = "data", max_rows: int = 5000) -> dict:
        df = self.data.require_data(); table = self._safe_table(table_name)
        if not re.match(r"^\s*(select|with|pragma\s+table_info)\b", query, flags=re.I):
            return {"status": "failed", "message": "Only read-only SELECT/WITH queries are allowed on the active dataset."}
        try:
            with sqlite3.connect(":memory:") as connection:
                df.to_sql(table, connection, index=False, if_exists="replace")
                result = pd.read_sql_query(query, connection)
            truncated = len(result) > max_rows; result = result.head(max_rows)
            return {"status": "success", "message": "SQL query completed.", "table_name": table, "rows_returned": len(result), "truncated": truncated, "columns": [str(c) for c in result.columns], "result": result.where(pd.notna(result), None).to_dict("records")}
        except Exception as error:
            return {"status": "failed", "message": f"SQL query failed: {type(error).__name__}: {error}"}

    def export_dataset_to_sqlite(self, db_path: str | None = None, table_name: str = "data") -> dict:
        df = self.data.require_data(); table = self._safe_table(table_name)
        target = Path(db_path) if db_path else DATASETS_DIR / "agentic_ai_data.db"
        if not target.is_absolute(): target = Path.cwd() / target
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            with sqlite3.connect(target) as connection:
                df.to_sql(table, connection, index=False, if_exists="replace")
            return {"status": "success", "message": "Dataset exported to SQLite.", "db_path": str(target), "table_name": table, "rows": len(df)}
        except Exception as error:
            return {"status": "failed", "message": f"SQLite export failed: {error}"}
