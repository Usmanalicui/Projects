"""Generic, evidence-based automatic problem discovery for tabular data."""
from __future__ import annotations

import json
import math
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from config import REPORTS_DIR, MAX_ANALYSIS_ROWS, MAX_CATEGORY_LEVELS
from data_manager import DataManager


_NEGATIVE_WORDS = {
    "cancel", "cancelled", "canceled", "failed", "failure", "rejected", "declined",
    "churn", "churned", "left", "terminated", "defect", "defective", "returned", "return",
    "refund", "refunded", "fraud", "late", "delayed", "absent", "inactive", "default",
    "lost", "complaint", "error", "closed_lost", "no_show", "unpaid", "overdue",
}
_POSITIVE_WORDS = {
    "complete", "completed", "success", "successful", "approved", "accepted", "active",
    "delivered", "paid", "retained", "resolved", "passed", "won", "on_time", "present",
}


class DiscoveryTools:
    def __init__(self, data_manager: DataManager):
        self.data = data_manager

    @staticmethod
    def _severity(score: float) -> str:
        if score >= 80: return "critical"
        if score >= 65: return "high"
        if score >= 45: return "medium"
        return "low"

    @staticmethod
    def _finding(kind: str, title: str, description: str, score: float, confidence: float, evidence: dict, chart: dict | None = None, recommendation: str | None = None) -> dict:
        score = max(0.0, min(100.0, float(score)))
        return {
            "type": kind, "title": title, "description": description,
            "score": round(score, 1), "severity": DiscoveryTools._severity(score),
            "confidence": round(max(0.0, min(1.0, float(confidence))), 2),
            "evidence": evidence, "chart": chart, "recommendation": recommendation,
        }

    def understand_dataset(self) -> dict:
        df = self.data.require_data()
        schema = self.data.refresh_schema()
        duplicate_rows = int(df.duplicated().sum())
        missing_cells = int(df.isna().sum().sum())
        total_cells = max(int(df.size), 1)
        identifier = schema.get("likely_row_identifier")
        entity_count = int(df[identifier].nunique(dropna=True)) if identifier else None
        understanding = {
            "status": "success", "message": "Dataset semantics and grain were analyzed.",
            "file": self.data.file_name, "rows": len(df), "columns": len(df.columns),
            "likely_row_identifier": identifier,
            "likely_primary_business_identifier": schema.get("likely_primary_business_identifier"),
            "likely_entity_identifiers": schema.get("likely_entity_identifiers", []),
            "identifier_summary": schema.get("identifier_summary", []),
            "likely_unique_entities": entity_count,
            "duplicate_rows": duplicate_rows, "missing_cells": missing_cells,
            "missing_cells_pct": round(missing_cells / total_cells * 100, 2),
            "roles": schema["roles"], "column_profiles": schema["column_profiles"],
            "warnings": schema["warnings"],
            "important_note": "Row count and business-entity count are reported separately when an identifier is detected.",
        }
        self.data.analysis_cache["understanding"] = understanding
        return understanding

    def discover_problems(self, max_findings: int = 12) -> dict:
        df_full = self.data.require_data()
        schema = self.data.schema or self.data.refresh_schema()
        roles = schema["roles"]
        df = df_full.sample(MAX_ANALYSIS_ROWS, random_state=42) if len(df_full) > MAX_ANALYSIS_ROWS else df_full.copy()
        sampled = len(df) < len(df_full)
        findings: list[dict[str, Any]] = []

        # Data-quality problems use the full dataset.
        duplicate_count = int(df_full.duplicated().sum())
        if duplicate_count:
            pct = duplicate_count / len(df_full) * 100
            findings.append(self._finding(
                "data_quality", "Duplicate rows may distort totals",
                f"{duplicate_count:,} exact duplicate rows represent {pct:.2f}% of the dataset.",
                min(95, 35 + pct * 5), 0.99,
                {"duplicate_rows": duplicate_count, "affected_pct": round(pct, 2)},
                recommendation="Confirm the business grain before removing duplicates.",
            ))

        missing = (df_full.isna().mean() * 100).sort_values(ascending=False)
        missing_data = [{"category": str(c), "value": round(float(v), 2)} for c, v in missing.items() if v > 0]
        high_missing = missing[missing >= 10]
        if not high_missing.empty:
            worst_col, worst_pct = str(high_missing.index[0]), float(high_missing.iloc[0])
            findings.append(self._finding(
                "data_quality", f"Missing data is concentrated in {worst_col}",
                f"{len(high_missing)} column(s) have at least 10% missing values; the highest is {worst_col} at {worst_pct:.1f}%.",
                min(95, 45 + worst_pct * 0.6), 0.99,
                {"columns_above_10_pct": int(len(high_missing)), "highest_missing_column": worst_col, "highest_missing_pct": round(worst_pct, 2)},
                chart={"kind": "bar", "title": "Columns with missing data", "x": "category", "y": "value", "data": missing_data[:15], "value_label": "Missing (%)", "orientation": "horizontal"},
                recommendation="Investigate why values are missing before choosing deletion or imputation.",
            ))

        constant = [str(c) for c in df_full.columns if df_full[c].nunique(dropna=False) <= 1]
        if constant:
            findings.append(self._finding(
                "data_quality", "Constant columns add no analytical value",
                f"{len(constant)} column(s) contain only one value.", 35 + min(30, len(constant) * 3), 0.99,
                {"columns": constant}, recommendation="Remove constant columns from analytical and ML features.",
            ))

        # Entity grain warning.
        identifier = schema.get("likely_row_identifier")
        primary_entity = schema.get("likely_primary_business_identifier")
        entity_ids = schema.get("likely_entity_identifiers", [])
        if primary_entity and primary_entity in df_full.columns and primary_entity != identifier:
            unique_entities = int(df_full[primary_entity].nunique(dropna=True))
            avg_rows = len(df_full) / max(unique_entities, 1)
            findings.append(self._finding(
                "grain", "Rows and business entities are not the same",
                f"The dataset has {len(df_full):,} rows but {unique_entities:,} distinct values in the likely business identifier {primary_entity} ({avg_rows:.2f} rows per identifier).",
                76, 0.91,
                {"row_count": len(df_full), "row_identifier": identifier, "business_identifier": primary_entity, "distinct_business_entities": unique_entities, "rows_per_entity": round(avg_rows, 2), "other_entity_identifiers": entity_ids[1:]},
                recommendation=f"Use DISTINCTCOUNT({primary_entity}) for entity-level KPIs and COUNTROWS only for row-level activity.",
            ))

        measure_roles = ["numeric_measure", "currency", "quantity", "percentage"]
        measures = [c for r in measure_roles for c in roles.get(r, []) if c in df.columns]
        categories = [c for r in ["categorical", "geography", "boolean_category", "status"] for c in roles.get(r, []) if c in df.columns]
        dates = [c for c in roles.get("datetime", []) if c in df.columns]
        statuses = [c for c in roles.get("status", []) if c in df.columns]

        # Status/outcome problems: generic lexicon, never assumes physical returns or causality.
        for column in statuses[:3]:
            clean = df[column].dropna().astype(str).str.strip().str.lower()
            if clean.empty: continue
            counts = clean.value_counts()
            adverse = [v for v in counts.index if any(word in v.replace(" ", "_") for word in _NEGATIVE_WORDS)]
            positive = [v for v in counts.index if any(word in v.replace(" ", "_") for word in _POSITIVE_WORDS)]
            # Binary flags such as attrition=yes, churn=1 or fraud=true carry
            # their adverse meaning in the column name rather than the value.
            normalized_column = str(column).strip().lower().replace(" ", "_")
            adverse_flag_column = any(word in normalized_column for word in [
                "attrition", "churn", "fraud", "default", "defect", "failure",
                "cancel", "return", "refund", "late", "absent", "complaint",
            ])
            if adverse_flag_column and not adverse:
                adverse = [v for v in counts.index if str(v).strip().lower() in {"yes", "y", "true", "1", "positive"}]
                positive = [v for v in counts.index if str(v).strip().lower() in {"no", "n", "false", "0", "negative"}]
            adverse_count = int(clean.isin(adverse).sum())
            if adverse_count:
                rate = adverse_count / len(clean) * 100
                data = [{"category": str(k), "value": int(v)} for k, v in counts.head(12).items()]
                score = min(95, 35 + rate * 1.2 + (10 if positive else 0))
                findings.append(self._finding(
                    "outcome_rate", f"Potentially adverse outcomes are material in {column}",
                    f"Values interpreted as potentially adverse account for {rate:.1f}% of non-missing {column} records. This is a screening signal, not a causal conclusion.",
                    score, 0.78,
                    {"column": column, "adverse_values": adverse, "positive_values": positive, "adverse_count": adverse_count, "adverse_rate_pct": round(rate, 2)},
                    chart={"kind": "bar", "title": f"{column.replace('_', ' ').title()} distribution", "x": "category", "y": "value", "data": data, "value_label": "Records", "orientation": "horizontal", "palette": "status"},
                    recommendation="Validate the meaning of each status with a domain owner, then analyze drivers by segment and time.",
                ))

        # Category concentration and disparities.
        for category in categories[:12]:
            if category in statuses:
                continue
            series = df[category].dropna().astype(str)
            nunique = series.nunique()
            if nunique < 2 or nunique > MAX_CATEGORY_LEVELS: continue
            counts = series.value_counts()
            top_share = float(counts.iloc[0] / counts.sum() * 100)
            if top_share >= 50 and nunique >= 3:
                data = [{"category": str(k), "value": int(v)} for k, v in counts.head(12).items()]
                findings.append(self._finding(
                    "concentration", f"{category} is heavily concentrated",
                    f"The largest {category} group contains {top_share:.1f}% of observed records.",
                    min(85, 35 + top_share * 0.65), 0.95,
                    {"column": category, "largest_group": str(counts.index[0]), "largest_group_share_pct": round(top_share, 2), "unique_groups": int(nunique)},
                    chart={"kind": "bar", "title": f"Record concentration by {category.replace('_', ' ')}", "x": "category", "y": "value", "data": data, "value_label": "Records", "orientation": "horizontal"},
                    recommendation="Check whether this concentration reflects the real population, a strategic dependency or sampling bias.",
                ))

            for measure in measures[:8]:
                temp = pd.DataFrame({"group": series, "value": pd.to_numeric(df.loc[series.index, measure], errors="coerce")}).dropna()
                if temp.empty: continue
                grouped = temp.groupby("group")["value"].agg(["mean", "median", "count"])
                grouped = grouped[grouped["count"] >= max(5, len(temp) * 0.002)]
                if len(grouped) < 2: continue
                overall = float(temp["value"].mean())
                spread = float(grouped["mean"].max() - grouped["mean"].min())
                relative = abs(spread) / (abs(overall) + 1e-9) * 100
                if relative >= 50:
                    top = grouped.sort_values("mean", ascending=False).head(10)
                    chart_data = [{"category": str(idx), "value": round(float(row["mean"]), 4)} for idx, row in top.iterrows()]
                    findings.append(self._finding(
                        "segment_gap", f"{measure} differs strongly across {category}",
                        f"Average {measure} varies by about {relative:.1f}% of the overall mean across sufficiently populated {category} groups.",
                        min(92, 40 + math.log10(max(len(temp), 10)) * 5 + min(relative, 150) * 0.25), 0.82,
                        {"category": category, "measure": measure, "overall_mean": round(overall, 4), "relative_mean_spread_pct": round(relative, 2), "groups_compared": int(len(grouped))},
                        chart={"kind": "bar", "title": f"Average {measure.replace('_', ' ')} by {category.replace('_', ' ')}", "x": "category", "y": "value", "data": chart_data, "value_label": f"Average {measure}", "orientation": "horizontal"},
                        recommendation="Investigate whether mix, pricing, operations or data quality explains the segment gap.",
                    ))
                    break  # Avoid flooding findings with every measure for one category.

        # Numeric outliers and suspicious zero/negative values.
        for measure in measures[:15]:
            values = pd.to_numeric(df[measure], errors="coerce").dropna()
            if len(values) < 20: continue
            q1, q3 = values.quantile([0.25, 0.75]); iqr = q3 - q1
            if iqr > 0:
                lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
                outlier_rate = float(((values < lower) | (values > upper)).mean() * 100)
                if outlier_rate >= 5:
                    findings.append(self._finding(
                        "outliers", f"{measure} contains many extreme values",
                        f"{outlier_rate:.1f}% of sampled non-missing values fall outside the standard IQR bounds.",
                        min(82, 35 + outlier_rate * 2.2), 0.90,
                        {"column": measure, "outlier_rate_pct": round(outlier_rate, 2), "lower_bound": round(float(lower), 4), "upper_bound": round(float(upper), 4)},
                        chart={"kind": "histogram", "title": f"Distribution of {measure.replace('_', ' ')}", "column": measure},
                        recommendation="Check units, data-entry errors and legitimate high-value cases before capping or removing values.",
                    ))
            role = next((p["semantic_role"] for p in schema["column_profiles"] if p["name"] == measure), "")
            if role in {"currency", "quantity"}:
                negative_rate = float((values < 0).mean() * 100)
                if negative_rate >= 1:
                    findings.append(self._finding(
                        "value_validity", f"Negative values appear in {measure}",
                        f"{negative_rate:.1f}% of observed values are negative. They may be valid adjustments or data errors.",
                        min(80, 40 + negative_rate * 3), 0.88,
                        {"column": measure, "negative_rate_pct": round(negative_rate, 2)},
                        recommendation="Confirm whether negatives represent refunds, corrections or invalid entries.",
                    ))

        # Time trends. Dates are parsed only after semantic validation.
        for date_col in dates[:2]:
            parsed = pd.to_datetime(df[date_col], errors="coerce")
            valid = parsed.notna()
            if valid.mean() < 0.75: continue
            period = parsed[valid].dt.to_period("M").dt.to_timestamp()
            for measure in measures[:6]:
                values = pd.to_numeric(df.loc[valid, measure], errors="coerce")
                temp = pd.DataFrame({"period": period, "value": values}).dropna()
                monthly = temp.groupby("period")["value"].sum().sort_index()
                if len(monthly) < 4: continue
                first_window = monthly.head(max(1, len(monthly) // 4)).mean()
                last_window = monthly.tail(max(1, len(monthly) // 4)).mean()
                change = (last_window - first_window) / (abs(first_window) + 1e-9) * 100
                x = np.arange(len(monthly)); slope = float(np.polyfit(x, monthly.values, 1)[0])
                if abs(change) >= 20:
                    direction = "increased" if change > 0 else "decreased"
                    chart_data = [{"period": idx.strftime("%Y-%m"), "value": round(float(v), 4)} for idx, v in monthly.items()]
                    findings.append(self._finding(
                        "trend", f"{measure} {direction} over time",
                        f"The recent-period average is {abs(change):.1f}% {'above' if change > 0 else 'below'} the early-period average.",
                        min(90, 40 + abs(change) * 0.5), 0.84,
                        {"date_column": date_col, "measure": measure, "change_pct": round(float(change), 2), "monthly_slope": round(slope, 4), "periods": len(monthly)},
                        chart={"kind": "line", "title": f"Monthly {measure.replace('_', ' ')} trend", "x": "period", "y": "value", "data": chart_data, "value_label": measure},
                        recommendation="Break the trend down by major segments and verify whether seasonality or incomplete periods explain it.",
                    ))
                    break

        # Strong correlations excluding IDs/date parts.
        numeric = df.select_dtypes(include=np.number)
        excluded = set(roles.get("identifier", []) + roles.get("date_part", []))
        numeric = numeric.drop(columns=[c for c in excluded if c in numeric.columns], errors="ignore")
        if 2 <= numeric.shape[1] <= 30:
            corr = numeric.corr()
            best = None
            for i, a in enumerate(corr.columns):
                for b in corr.columns[i + 1:]:
                    value = corr.loc[a, b]
                    if pd.notna(value) and abs(value) >= 0.75:
                        candidate = (abs(float(value)), str(a), str(b), float(value))
                        if best is None or candidate[0] > best[0]: best = candidate
            if best:
                _, a, b, value = best
                findings.append(self._finding(
                    "relationship", f"{a} and {b} move closely together",
                    f"Their Pearson correlation is {value:.2f}. Correlation does not prove causation and may reflect a formula or shared driver.",
                    min(82, 35 + abs(value) * 55), 0.86,
                    {"column_1": a, "column_2": b, "correlation": round(value, 4)},
                    chart={"kind": "scatter", "title": f"{a.replace('_', ' ')} vs {b.replace('_', ' ')}", "x_column": a, "y_column": b},
                    recommendation="Check whether one field is derived from the other before treating the relationship as a business driver.",
                ))

        # Rank, de-duplicate similar titles, and preserve evidence.
        unique: dict[str, dict] = {}
        for finding in findings:
            key = finding["title"].casefold()
            if key not in unique or finding["score"] > unique[key]["score"]:
                unique[key] = finding
        ranked = sorted(unique.values(), key=lambda f: (f["score"], f["confidence"]), reverse=True)
        ranked = ranked[:max(1, int(max_findings))]
        for index, finding in enumerate(ranked, 1):
            finding["rank"] = index
            finding["id"] = f"F{index:02d}"

        result = {
            "status": "success", "message": "Automatic problem discovery completed.",
            "file": self.data.file_name, "rows_analyzed": len(df), "full_rows": len(df_full),
            "sampled": sampled, "schema_summary": {"roles": roles, "likely_row_identifier": identifier},
            "finding_count": len(ranked), "findings": ranked,
            "identifier_summary": schema.get("identifier_summary", []),
            "limitations": [
                "Findings are screening signals, not proof of causality.",
                "Domain definitions and business targets should be confirmed by a human.",
                "Unstructured text, images, audio and highly specialized scientific data need additional tools.",
            ],
        }
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = Path(REPORTS_DIR) / f"discovery_findings_{stamp}.json"
        path.write_text(json.dumps(result, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
        result["findings_file"] = str(path)
        self.data.analysis_cache["discovery"] = result
        return result

    def full_analysis(self, max_findings: int = 12) -> dict:
        understanding = self.understand_dataset()
        discovery = self.discover_problems(max_findings=max_findings)
        result = {"status": "success", "message": "Dataset understanding and problem discovery completed.", "understanding": understanding, "discovery": discovery}
        self.data.analysis_cache["full_analysis"] = result
        return result
