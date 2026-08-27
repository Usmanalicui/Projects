"""Generic semantic understanding for tabular datasets.

The analyzer deliberately separates identifiers, dates, date parts, categories,
status/outcome fields and real numeric measures. This prevents common errors such
as summing IDs or parsing identifier numbers as timestamps.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from config import MEMORY_DIR, MAX_CATEGORY_LEVELS


_ID_TOKENS = {
    "id", "uuid", "guid", "key", "code", "number", "no", "reference", "ref",
    "invoice", "order_id", "item_id", "customer_id", "employee_id", "account_id",
}
_DATE_TOKENS = {"date", "datetime", "timestamp", "created", "updated", "time", "day"}
_DATE_PART_TOKENS = {"year", "month", "quarter", "week", "weekday", "dayofweek"}
_STATUS_TOKENS = {
    "status", "state", "outcome", "result", "stage", "decision", "label", "class",
    "churn", "attrition", "default", "fraud", "defect", "returned", "cancelled", "canceled",
}
_CURRENCY_TOKENS = {
    "price", "amount", "revenue", "sales", "cost", "expense", "profit", "margin",
    "salary", "income", "value", "balance", "payment", "fee", "budget", "spend",
}
_QUANTITY_TOKENS = {
    "quantity", "qty", "units", "count", "volume", "hours", "duration", "stock",
    "inventory", "distance", "weight", "score", "rating", "age", "tenure",
}
_PERCENT_TOKENS = {"percent", "percentage", "pct", "rate", "ratio", "share"}
_GEO_TOKENS = {"country", "city", "state", "region", "province", "district", "location"}
_TEXT_TOKENS = {"description", "comment", "notes", "message", "text", "review", "feedback"}


def normalize_name(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(name).strip().lower()).strip("_")


def _contains_token(name: str, tokens: set[str]) -> bool:
    normalized = normalize_name(name)
    parts = set(normalized.split("_"))
    return normalized in tokens or bool(parts & tokens) or any(t in normalized for t in tokens if len(t) > 3)


@dataclass
class ColumnProfile:
    name: str
    pandas_dtype: str
    semantic_role: str
    confidence: float
    non_null_count: int
    missing_count: int
    missing_pct: float
    unique_count: int
    unique_ratio: float
    sample_values: list[Any]
    numeric_min: float | None = None
    numeric_max: float | None = None
    numeric_mean: float | None = None
    parseable_date_ratio: float | None = None
    notes: list[str] | None = None


class SchemaAnalyzer:
    def __init__(self, knowledge_path: str | Path | None = None):
        self.knowledge_path = Path(knowledge_path or (MEMORY_DIR / "dataset_knowledge.json"))
        self.knowledge_path.parent.mkdir(parents=True, exist_ok=True)
        self.knowledge = self._load_knowledge()

    def _load_knowledge(self) -> dict:
        if not self.knowledge_path.exists():
            return {"datasets": {}}
        try:
            value = json.loads(self.knowledge_path.read_text(encoding="utf-8"))
            return value if isinstance(value, dict) else {"datasets": {}}
        except Exception:
            return {"datasets": {}}

    def _save_knowledge(self) -> None:
        self.knowledge_path.write_text(json.dumps(self.knowledge, indent=2, ensure_ascii=False), encoding="utf-8")

    @staticmethod
    def fingerprint(df: pd.DataFrame, file_name: str | None = None) -> str:
        signature = {
            "file": file_name or "",
            "columns": [str(c) for c in df.columns],
            "dtypes": [str(t) for t in df.dtypes],
        }
        return hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()[:16]

    def set_override(self, df: pd.DataFrame, column: str, role: str, file_name: str | None = None) -> dict:
        if column not in df.columns:
            return {"status": "failed", "message": f"Column not found: {column}"}
        key = self.fingerprint(df, file_name)
        datasets = self.knowledge.setdefault("datasets", {})
        entry = datasets.setdefault(key, {"file_name": file_name, "roles": {}})
        entry["roles"][column] = role
        self._save_knowledge()
        return {"status": "success", "message": f"Saved role '{role}' for '{column}'.", "fingerprint": key}

    def get_overrides(self, df: pd.DataFrame, file_name: str | None = None) -> dict[str, str]:
        key = self.fingerprint(df, file_name)
        return self.knowledge.get("datasets", {}).get(key, {}).get("roles", {})

    @staticmethod
    def _date_parse_ratio(series: pd.Series) -> float:
        sample = series.dropna().astype(str).str.strip()
        sample = sample[sample.ne("")].head(1000)
        if sample.empty:
            return 0.0
        # Guard against pure numeric identifiers being interpreted as nanosecond dates.
        numeric_like = sample.str.fullmatch(r"[-+]?\d+(?:\.\d+)?").mean()
        if numeric_like > 0.8:
            return 0.0
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            parsed = pd.to_datetime(sample, errors="coerce", utc=False)
        return float(parsed.notna().mean())

    def _infer_role(self, name: str, series: pd.Series, rows: int) -> tuple[str, float, list[str], float | None]:
        normalized = normalize_name(name)
        notes: list[str] = []
        non_null = series.dropna()
        unique_count = int(non_null.nunique(dropna=True))
        unique_ratio = unique_count / max(len(non_null), 1)
        is_numeric = pd.api.types.is_numeric_dtype(series)
        is_bool = pd.api.types.is_bool_dtype(series)
        is_datetime = pd.api.types.is_datetime64_any_dtype(series)

        if is_bool:
            return "boolean", 0.99, notes, None

        if _contains_token(normalized, _DATE_PART_TOKENS):
            notes.append("Date component; use as a dimension, not an additive measure.")
            return "date_part", 0.96, notes, None

        id_by_name = _contains_token(normalized, _ID_TOKENS) or normalized.endswith("_id")
        id_by_values = rows >= 20 and unique_ratio >= 0.97
        sequential_numeric = False
        if is_numeric and len(non_null) >= 20:
            values = pd.to_numeric(non_null, errors="coerce").dropna().sort_values()
            if len(values) >= 20:
                diffs = values.diff().dropna()
                sequential_numeric = bool((diffs >= 0).all() and diffs.nunique() <= 5 and unique_ratio > 0.9)

        if id_by_name or (id_by_values and (not is_numeric or sequential_numeric)):
            notes.append("Identifier; exclude from sums, averages, correlations and date parsing.")
            return "identifier", 0.98 if id_by_name else 0.84, notes, None

        if is_datetime:
            return "datetime", 0.99, notes, 1.0

        date_ratio = None
        if _contains_token(normalized, _DATE_TOKENS) or not is_numeric:
            date_ratio = self._date_parse_ratio(series)
            if date_ratio >= 0.85:
                notes.append("Values reliably parse as dates.")
                return "datetime", min(0.98, 0.75 + 0.25 * date_ratio), notes, date_ratio

        if _contains_token(normalized, _STATUS_TOKENS):
            return "status", 0.96, notes, date_ratio
        if _contains_token(normalized, _GEO_TOKENS):
            return "geography", 0.94, notes, date_ratio
        if _contains_token(normalized, _TEXT_TOKENS):
            return "text", 0.92, notes, date_ratio

        if is_numeric:
            if _contains_token(normalized, _PERCENT_TOKENS):
                return "percentage", 0.94, notes, date_ratio
            if _contains_token(normalized, _CURRENCY_TOKENS):
                return "currency", 0.94, notes, date_ratio
            if _contains_token(normalized, _QUANTITY_TOKENS):
                return "quantity", 0.90, notes, date_ratio
            if unique_count <= min(MAX_CATEGORY_LEVELS, max(10, int(math.sqrt(max(rows, 1))))):
                notes.append("Numeric codes or discrete levels; treated as a category unless overridden.")
                return "categorical", 0.68, notes, date_ratio
            return "numeric_measure", 0.82, notes, date_ratio

        if unique_count <= 2:
            return "boolean_category", 0.90, notes, date_ratio
        if unique_count <= MAX_CATEGORY_LEVELS or unique_ratio <= 0.20:
            return "categorical", 0.86, notes, date_ratio
        if unique_ratio >= 0.95:
            notes.append("High-cardinality text; may be an identifier or free text.")
            return "high_cardinality_text", 0.72, notes, date_ratio
        return "text", 0.72, notes, date_ratio

    def analyze(self, df: pd.DataFrame, file_name: str | None = None) -> dict:
        if not isinstance(df, pd.DataFrame) or df.empty:
            return {"status": "failed", "message": "No non-empty DataFrame was provided."}

        rows = len(df)
        overrides = self.get_overrides(df, file_name)
        profiles: list[dict] = []
        roles: dict[str, list[str]] = {}

        for column in df.columns:
            series = df[column]
            non_null = series.dropna()
            unique_count = int(non_null.nunique(dropna=True))
            role, confidence, notes, date_ratio = self._infer_role(str(column), series, rows)
            if column in overrides:
                role = overrides[column]
                confidence = 1.0
                notes.append("Role supplied by saved user feedback.")

            numeric_min = numeric_max = numeric_mean = None
            if pd.api.types.is_numeric_dtype(series) and role not in {"identifier", "date_part"}:
                numeric = pd.to_numeric(series, errors="coerce")
                if numeric.notna().any():
                    numeric_min = float(numeric.min())
                    numeric_max = float(numeric.max())
                    numeric_mean = float(numeric.mean())

            samples = non_null.astype(str).drop_duplicates().head(5).tolist()
            profile = ColumnProfile(
                name=str(column), pandas_dtype=str(series.dtype), semantic_role=role,
                confidence=round(float(confidence), 3), non_null_count=int(non_null.size),
                missing_count=int(series.isna().sum()), missing_pct=round(float(series.isna().mean() * 100), 2),
                unique_count=unique_count, unique_ratio=round(unique_count / max(len(non_null), 1), 4),
                sample_values=samples, numeric_min=numeric_min, numeric_max=numeric_max,
                numeric_mean=numeric_mean, parseable_date_ratio=None if date_ratio is None else round(date_ratio, 3),
                notes=notes,
            )
            profiles.append(asdict(profile))
            roles.setdefault(role, []).append(str(column))

        identifiers = roles.get("identifier", [])
        identifier_summary = []
        for column in identifiers:
            non_null = int(df[column].notna().sum())
            unique = int(df[column].nunique(dropna=True))
            ratio = unique / max(non_null, 1)
            identifier_summary.append({
                "column": column,
                "unique_count": unique,
                "non_null_count": non_null,
                "unique_ratio": round(ratio, 4),
                "rows_per_unique_value": round(len(df) / max(unique, 1), 3),
            })

        row_identifier = None
        if identifier_summary:
            near_unique = [x for x in identifier_summary if x["unique_ratio"] >= 0.95]
            if near_unique:
                row_identifier = sorted(
                    near_unique,
                    key=lambda x: (
                        any(token in normalize_name(x["column"]) for token in ["row", "item", "line", "record"]),
                        x["unique_ratio"],
                    ),
                    reverse=True,
                )[0]["column"]

        entity_priority = ["order", "transaction", "invoice", "case", "visit", "claim", "customer", "employee", "patient", "account", "product"]
        repeated_ids = [x for x in identifier_summary if x["unique_ratio"] < 0.95 and x["unique_count"] >= 2]
        repeated_ids.sort(key=lambda x: (next((i for i,t in enumerate(entity_priority) if t in normalize_name(x["column"])), 999), -x["unique_count"]))
        entity_identifiers = [x["column"] for x in repeated_ids]
        primary_business_identifier = entity_identifiers[0] if entity_identifiers else row_identifier

        warnings: list[str] = []
        if not identifiers:
            warnings.append("No reliable identifier was detected; row count may not equal the number of real entities or events.")
        elif len(identifiers) > 1:
            warnings.append("Multiple identifiers were detected. Report row counts and distinct counts separately instead of assuming one universal grain.")
        if not roles.get("datetime"):
            warnings.append("No reliable date column was detected; time-trend analysis will be skipped.")
        if not (roles.get("numeric_measure") or roles.get("currency") or roles.get("quantity") or roles.get("percentage")):
            warnings.append("No reliable numeric measure was detected.")

        return {
            "status": "success",
            "file_name": file_name,
            "fingerprint": self.fingerprint(df, file_name),
            "rows": int(rows),
            "columns": int(len(df.columns)),
            "likely_row_identifier": row_identifier,
            "likely_primary_business_identifier": primary_business_identifier,
            "likely_entity_identifiers": entity_identifiers,
            "identifier_summary": identifier_summary,
            "roles": roles,
            "column_profiles": profiles,
            "warnings": warnings,
        }
