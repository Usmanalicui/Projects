"""Creates honest, validated Power BI preparation assets (not a fake .pbix)."""
from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path

import pandas as pd

from config import POWERBI_EXPORTS_DIR
from data_manager import DataManager


class PowerBITools:
    def __init__(self, data_manager: DataManager):
        self.data = data_manager

    @staticmethod
    def _safe(text: str) -> str:
        return re.sub(r"[^a-zA-Z0-9_]+", "_", str(text)).strip("_") or "Data"

    @staticmethod
    def _quote(name: str) -> str:
        return str(name).replace("'", "''").replace("]", "]]" )

    def _measure_lines(self, table: str, schema: dict) -> list[str]:
        table_q = self._quote(table)
        lines = [f"Total Rows = COUNTROWS('{table_q}')"]
        identifiers = schema["roles"].get("identifier", [])
        for identifier in identifiers[:8]:
            id_col = self._quote(identifier)
            lines.append(f"Distinct {identifier} = DISTINCTCOUNT('{table_q}'[{id_col}])")
        measures = []
        for role in ["currency", "quantity", "numeric_measure", "percentage"]:
            measures.extend(schema["roles"].get(role, []))
        for col in measures[:12]:
            col_q = self._quote(col); label = str(col).replace("_", " ").title()
            if col in schema["roles"].get("percentage", []):
                lines.append(f"Average {label} = AVERAGE('{table_q}'[{col_q}])")
            else:
                lines.append(f"Total {label} = SUM('{table_q}'[{col_q}])")
                lines.append(f"Average {label} = AVERAGE('{table_q}'[{col_q}])")
        return lines

    def create_dashboard_package(self, title: str = "Agentic-AI Dashboard") -> dict:
        df = self.data.require_data(); schema = self.data.schema or self.data.refresh_schema()
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        folder = Path(POWERBI_EXPORTS_DIR) / f"package_{stamp}"; folder.mkdir(parents=True, exist_ok=True)
        table_name = self._safe(Path(self.data.file_name or "Data").stem)

        data_path = folder / f"{table_name}.csv"; df.to_csv(data_path, index=False)
        dictionary_rows = []
        for profile in schema["column_profiles"]:
            dictionary_rows.append({
                "column": profile["name"], "pandas_dtype": profile["pandas_dtype"],
                "semantic_role": profile["semantic_role"], "confidence": profile["confidence"],
                "missing_pct": profile["missing_pct"], "unique_count": profile["unique_count"],
                "recommended_powerbi_use": self._recommended_use(profile["semantic_role"]),
                "notes": "; ".join(profile.get("notes") or []),
            })
        dictionary_path = folder / "data_dictionary.csv"; pd.DataFrame(dictionary_rows).to_csv(dictionary_path, index=False)

        date_columns = schema["roles"].get("datetime", [])
        date_table_path = None
        if date_columns:
            date_col = date_columns[0]
            parsed = pd.to_datetime(df[date_col], errors="coerce").dropna()
            if not parsed.empty:
                dates = pd.DataFrame({"Date": pd.date_range(parsed.min().normalize(), parsed.max().normalize(), freq="D")})
                dates["Year"] = dates["Date"].dt.year; dates["MonthNumber"] = dates["Date"].dt.month
                dates["Month"] = dates["Date"].dt.strftime("%b"); dates["YearMonth"] = dates["Date"].dt.strftime("%Y-%m")
                dates["Quarter"] = "Q" + dates["Date"].dt.quarter.astype(str); dates["Weekday"] = dates["Date"].dt.day_name()
                date_table_path = folder / "DimDate.csv"; dates.to_csv(date_table_path, index=False)

        dax_lines = self._measure_lines(table_name, schema)
        dax_path = folder / "dax_measures.txt"; dax_path.write_text("\n\n".join(dax_lines), encoding="utf-8")

        discovery = self.data.analysis_cache.get("discovery", {})
        visuals = []
        for finding in discovery.get("findings", [])[:8]:
            chart = finding.get("chart") or {}
            if chart.get("kind"):
                visuals.append({"title": chart.get("title", finding.get("title")), "visual_type": self._powerbi_visual(chart.get("kind")), "business_question": finding.get("title"), "fields": {k: v for k, v in chart.items() if k in {"x", "y", "column", "x_column", "y_column"}}})
        if not visuals:
            visuals = self._fallback_visuals(schema)

        blueprint = {
            "title": title, "fact_table": table_name,
            "grain_warning": "Use the detected identifier for distinct entity counts; row count may represent line items or events.",
            "likely_row_identifier": schema.get("likely_row_identifier"),
            "likely_primary_business_identifier": schema.get("likely_primary_business_identifier"),
            "identifier_summary": schema.get("identifier_summary", []),
            "date_table": "DimDate" if date_table_path else None,
            "date_relationship": {"from": f"{table_name}[{date_columns[0]}]", "to": "DimDate[Date]"} if date_table_path else None,
            "roles": schema["roles"], "recommended_visuals": visuals,
            "validation_rules": [
                "Never sum or average identifier columns.",
                "Treat year/month/quarter as dimensions, not additive measures.",
                "Use DISTINCTCOUNT for business entities when an identifier exists.",
                "Confirm table grain and relationship cardinality before publishing.",
                "The package prepares assets but does not create a .pbix file automatically.",
            ],
        }
        blueprint_path = folder / "dashboard_blueprint.json"; blueprint_path.write_text(json.dumps(blueprint, indent=2, ensure_ascii=False), encoding="utf-8")
        readme = f"""# {title} - Power BI Preparation Package

## Included
- `{data_path.name}`: active dataset export
- `{dictionary_path.name}`: semantic data dictionary
- `{dax_path.name}`: validated starter DAX measures
- `{blueprint_path.name}`: model and dashboard blueprint
{f'- `{date_table_path.name}`: valid date dimension' if date_table_path else '- No date table was generated because no reliable date column was detected.'}

## Important
This package does **not** claim to be a finished `.pbix`. Import the CSV files into Power BI Desktop, review the detected grain and roles, create the recommended relationships, then paste only the DAX measures you need.
"""
        readme_path = folder / "README.md"; readme_path.write_text(readme, encoding="utf-8")
        result = {"status": "success", "message": "Validated Power BI preparation package created.", "folder": str(folder), "files": [str(p) for p in [data_path, dictionary_path, dax_path, blueprint_path, readme_path] + ([date_table_path] if date_table_path else [])], "note": "No .pbix file was generated."}
        self.data.analysis_cache["powerbi"] = result
        return result

    @staticmethod
    def _recommended_use(role: str) -> str:
        return {
            "identifier": "Key / distinct count only", "datetime": "Date axis / relationship", "date_part": "Dimension / sorting",
            "categorical": "Dimension / slicer", "geography": "Geographic dimension", "status": "Outcome dimension",
            "currency": "Additive measure", "quantity": "Measure (confirm aggregation)", "numeric_measure": "Measure (confirm aggregation)",
            "percentage": "Average/rate; do not sum", "text": "Tooltip/detail", "high_cardinality_text": "Detail only",
            "boolean": "Filter / binary dimension", "boolean_category": "Filter / binary dimension",
        }.get(role, "Review manually")

    @staticmethod
    def _powerbi_visual(kind: str) -> str:
        return {"bar": "Clustered bar chart", "line": "Line chart", "histogram": "Histogram custom visual or binned column chart", "scatter": "Scatter chart"}.get(kind, "Table")

    @staticmethod
    def _fallback_visuals(schema: dict) -> list[dict]:
        visuals = [{"title": "Record overview", "visual_type": "Card", "business_question": "How many records and entities are present?", "fields": {}}]
        dates = schema["roles"].get("datetime", []); measures = schema["roles"].get("currency", []) + schema["roles"].get("quantity", []) + schema["roles"].get("numeric_measure", [])
        categories = schema["roles"].get("categorical", []) + schema["roles"].get("geography", []) + schema["roles"].get("status", [])
        if dates and measures: visuals.append({"title": f"{measures[0]} over time", "visual_type": "Line chart", "business_question": "How is the main measure changing?", "fields": {"axis": dates[0], "value": measures[0]}})
        if categories: visuals.append({"title": f"Records by {categories[0]}", "visual_type": "Clustered bar chart", "business_question": "Which groups are largest?", "fields": {"axis": categories[0]}})
        return visuals
