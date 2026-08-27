"""Safe data-quality assessment and cleaning.

Nothing destructive is performed by the automatic analysis workflow. Cleaning is
suggested first, and changes are applied only through apply_plan/apply_* methods.
Every applied change creates an undo snapshot.
"""
from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd

from data_manager import DataManager


class CleaningTools:
    def __init__(self, data_manager: DataManager):
        self.data = data_manager

    def audit(self) -> dict:
        df = self.data.require_data()
        schema = self.data.schema or self.data.refresh_schema()
        duplicate_rows = int(df.duplicated().sum())
        missing = []
        for c in df.columns:
            count = int(df[c].isna().sum())
            if count:
                missing.append({"column": str(c), "missing": count, "missing_pct": round(count / len(df) * 100, 2)})
        constant = [str(c) for c in df.columns if df[c].nunique(dropna=False) <= 1]
        unnamed = [str(c) for c in df.columns if str(c).lower().startswith("unnamed")]
        whitespace = []
        for c in df.select_dtypes(include=["object", "string"]).columns:
            sample = df[c].dropna().astype(str).head(5000)
            if not sample.empty and (sample != sample.str.strip()).mean() > 0.01:
                whitespace.append(str(c))

        suggestions: list[dict[str, Any]] = []
        if duplicate_rows:
            suggestions.append({"action": "remove_duplicates", "reason": f"{duplicate_rows} exact duplicate rows found.", "risk": "medium"})
        if unnamed:
            suggestions.append({"action": "drop_columns", "columns": unnamed, "reason": "Unnamed export/index columns.", "risk": "low"})
        if constant:
            suggestions.append({"action": "drop_columns", "columns": constant, "reason": "Constant columns add no analytical information.", "risk": "low"})
        if whitespace:
            suggestions.append({"action": "trim_text", "columns": whitespace, "reason": "Leading/trailing spaces can split categories.", "risk": "low"})
        for item in missing:
            role = next((p["semantic_role"] for p in schema["column_profiles"] if p["name"] == item["column"]), None)
            if item["missing_pct"] <= 5:
                strategy = "median" if role in {"numeric_measure", "currency", "quantity", "percentage"} else "mode"
                suggestions.append({"action": "fill_missing", "column": item["column"], "strategy": strategy, "reason": f"Low missingness ({item['missing_pct']}%).", "risk": "medium"})
            else:
                suggestions.append({"action": "review_missing", "column": item["column"], "reason": f"High missingness ({item['missing_pct']}%); automatic filling may bias results.", "risk": "high"})

        return {
            "status": "success", "message": "Data-quality audit completed.",
            "rows": len(df), "columns": len(df.columns), "duplicate_rows": duplicate_rows,
            "missing_columns": sorted(missing, key=lambda x: x["missing_pct"], reverse=True),
            "constant_columns": constant, "unnamed_columns": unnamed,
            "text_columns_with_whitespace": whitespace, "suggested_plan": suggestions,
            "note": "No changes were applied.",
        }

    def apply_plan(self, actions: list[dict], allow_high_risk: bool = False) -> dict:
        if not isinstance(actions, list):
            return {"status": "failed", "message": "actions must be a list of action dictionaries."}
        df = self.data.require_data().copy()
        self.data.create_snapshot("before cleaning plan")
        applied, skipped = [], []
        try:
            for action in actions:
                risk = action.get("risk", "medium")
                if risk == "high" and not allow_high_risk:
                    skipped.append({**action, "reason_skipped": "High-risk action requires allow_high_risk=True."})
                    continue
                name = action.get("action")
                if name == "remove_duplicates":
                    before = len(df); df = df.drop_duplicates(); applied.append({"action": name, "rows_removed": before - len(df)})
                elif name == "drop_columns":
                    cols = [c for c in action.get("columns", []) if c in df.columns]
                    df = df.drop(columns=cols); applied.append({"action": name, "columns": cols})
                elif name == "trim_text":
                    cols = [c for c in action.get("columns", []) if c in df.columns]
                    for c in cols:
                        df[c] = df[c].map(lambda x: x.strip() if isinstance(x, str) else x)
                    applied.append({"action": name, "columns": cols})
                elif name == "fill_missing":
                    col = action.get("column"); strategy = action.get("strategy", "mode")
                    if col not in df.columns:
                        skipped.append({**action, "reason_skipped": "Column not found."}); continue
                    if strategy == "median": value = pd.to_numeric(df[col], errors="coerce").median()
                    elif strategy == "mean": value = pd.to_numeric(df[col], errors="coerce").mean()
                    elif strategy == "zero": value = 0
                    elif strategy == "unknown": value = "Unknown"
                    else:
                        mode = df[col].mode(dropna=True); value = mode.iloc[0] if not mode.empty else "Unknown"
                    df[col] = df[col].fillna(value)
                    applied.append({"action": name, "column": col, "strategy": strategy, "fill_value": str(value)})
                elif name == "standardize_column_names":
                    mapping = {c: re.sub(r"[^a-z0-9]+", "_", str(c).strip().lower()).strip("_") for c in df.columns}
                    df = df.rename(columns=mapping); applied.append({"action": name, "mapping": mapping})
                elif name in {"review_missing", None}:
                    skipped.append(action)
                else:
                    skipped.append({**action, "reason_skipped": "Unknown or unsupported action."})
            self.data.df = df
            self.data.refresh_schema()
            self.data.analysis_cache.clear()
            return {"status": "success", "message": "Cleaning plan applied.", "applied": applied, "skipped": skipped, "rows": len(df), "columns": len(df.columns)}
        except Exception as error:
            self.data.undo()
            return {"status": "failed", "message": f"Cleaning failed and was rolled back: {type(error).__name__}: {error}"}

    def apply_safe_suggestions(self) -> dict:
        audit = self.audit()
        actions = [a for a in audit.get("suggested_plan", []) if a.get("risk") in {"low", "medium"} and a.get("action") != "review_missing"]
        if not actions:
            return {"status": "success", "message": "No low/medium-risk cleaning actions were suggested.", "audit": audit, "applied": []}
        result = self.apply_plan(actions, allow_high_risk=False)
        result["audit"] = audit
        return result

    def remove_duplicates(self) -> dict:
        return self.apply_plan([{"action": "remove_duplicates", "risk": "medium"}])

    def undo(self) -> dict:
        return self.data.undo()
