"""Professional, business-friendly chart generation."""
from __future__ import annotations

import json
import math
import re
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, PercentFormatter
import numpy as np
import pandas as pd

from config import CHARTS_DIR, CHART_DPI, CHART_STYLE, CHART_COLORS
from data_manager import DataManager


def safe_name(text: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_-]+", "_", str(text)).strip("_").lower()[:80]


def compact_number(value, _position=None):
    try:
        value = float(value)
    except Exception:
        return str(value)
    sign = "-" if value < 0 else ""
    value = abs(value)
    for threshold, suffix in [(1e12, "T"), (1e9, "B"), (1e6, "M"), (1e3, "K")]:
        if value >= threshold:
            return f"{sign}{value / threshold:.1f}{suffix}"
    return f"{sign}{value:,.0f}" if value >= 10 else f"{sign}{value:.2f}"


def semantic_status_colors(labels: list[str]) -> list[str]:
    positive = {"complete", "completed", "success", "successful", "approved", "accepted", "active", "delivered", "paid", "retained", "resolved", "passed", "won", "on time", "present"}
    negative = {"cancel", "cancelled", "canceled", "failed", "failure", "rejected", "declined", "churn", "churned", "defect", "defective", "returned", "return", "refund", "refunded", "fraud", "late", "delayed", "absent", "inactive", "default", "lost", "unpaid", "overdue"}
    warning = {"pending", "open", "processing", "review", "hold", "waiting", "unknown"}
    colors = []
    for label in labels:
        value = str(label).strip().lower().replace("_", " ")
        if any(token in value for token in positive): colors.append(CHART_COLORS["positive"])
        elif any(token in value for token in negative): colors.append(CHART_COLORS["negative"])
        elif any(token in value for token in warning): colors.append(CHART_COLORS["warning"])
        else: colors.append(CHART_COLORS["primary"])
    return colors


class VisualizationTools:
    def __init__(self, data_manager: DataManager):
        self.data = data_manager
        try:
            plt.style.use(CHART_STYLE)
        except Exception:
            pass

    def _path(self, title: str, stamp: str | None = None) -> Path:
        stamp = stamp or datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        return Path(CHARTS_DIR) / f"{safe_name(title)}_{stamp}.png"

    def _finish(self, fig, ax, path: Path, source_note: str | None = None) -> str:
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
        if source_note:
            fig.text(0.01, 0.01, source_note, fontsize=8, color=CHART_COLORS["secondary"])
        fig.tight_layout(rect=(0, 0.03, 1, 1))
        fig.savefig(path, dpi=CHART_DPI, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        return str(path)

    @staticmethod
    def _annotate_bars(ax, horizontal: bool = False) -> None:
        for patch in ax.patches:
            if horizontal:
                value = patch.get_width()
                ax.text(value, patch.get_y() + patch.get_height() / 2, f"  {compact_number(value)}", va="center", fontsize=8)
            else:
                value = patch.get_height()
                ax.text(patch.get_x() + patch.get_width() / 2, value, compact_number(value), ha="center", va="bottom", fontsize=8)

    def bar_chart(self, data: list[dict], title: str, x: str = "category", y: str = "value", value_label: str = "Value", orientation: str = "horizontal", top_n: int = 15, palette: str = "default", subtitle: str | None = None) -> dict:
        frame = pd.DataFrame(data).dropna(subset=[x, y]).head(top_n)
        if frame.empty:
            return {"status": "failed", "message": "No chartable bar data."}
        horizontal = orientation == "horizontal" or len(frame) >= 7
        if horizontal:
            frame = frame.sort_values(y, ascending=True)
            height = max(4.8, min(11, 0.45 * len(frame) + 2))
            fig, ax = plt.subplots(figsize=(11, height))
            labels = frame[x].astype(str).tolist()
            colors = semantic_status_colors(labels) if palette == "status" else CHART_COLORS["primary"]
            ax.barh(labels, frame[y], color=colors)
            ax.set_xlabel(value_label); ax.set_ylabel(""); ax.xaxis.set_major_formatter(FuncFormatter(compact_number))
            self._annotate_bars(ax, True)
        else:
            fig, ax = plt.subplots(figsize=(10, 5.8))
            labels = frame[x].astype(str).tolist()
            colors = semantic_status_colors(labels) if palette == "status" else CHART_COLORS["primary"]
            ax.bar(labels, frame[y], color=colors)
            ax.set_ylabel(value_label); ax.set_xlabel(""); ax.yaxis.set_major_formatter(FuncFormatter(compact_number))
            ax.tick_params(axis="x", rotation=25); self._annotate_bars(ax, False)
        ax.set_title(title, loc="left", fontsize=15, fontweight="bold", pad=22 if subtitle else 14)
        if subtitle:
            ax.text(0, 1.01, subtitle, transform=ax.transAxes, fontsize=9, color=CHART_COLORS["secondary"], va="bottom")
        if "%" in value_label:
            (ax.xaxis if horizontal else ax.yaxis).set_major_formatter(PercentFormatter(xmax=100))
        path = self._path(title)
        return {"status": "success", "message": "Bar chart created.", "path": self._finish(fig, ax, path), "title": title}

    def line_chart(self, data: list[dict], title: str, x: str = "period", y: str = "value", value_label: str = "Value") -> dict:
        frame = pd.DataFrame(data).dropna(subset=[x, y])
        if frame.empty:
            return {"status": "failed", "message": "No chartable line data."}
        fig, ax = plt.subplots(figsize=(11, 5.8))
        ax.plot(frame[x].astype(str), frame[y], marker="o", markersize=3.5, linewidth=2.2, color=CHART_COLORS["primary"])
        ax.fill_between(np.arange(len(frame)), frame[y].astype(float), alpha=0.08, color=CHART_COLORS["primary"])
        ax.set_title(title, loc="left", fontsize=15, fontweight="bold", pad=14)
        ax.set_ylabel(value_label); ax.set_xlabel(""); ax.yaxis.set_major_formatter(FuncFormatter(compact_number))
        step = max(1, len(frame) // 10); ax.set_xticks(range(0, len(frame), step)); ax.set_xticklabels(frame[x].astype(str).iloc[::step], rotation=35, ha="right")
        path = self._path(title)
        return {"status": "success", "message": "Line chart created.", "path": self._finish(fig, ax, path), "title": title}

    def histogram(self, column: str, title: str | None = None) -> dict:
        df = self.data.require_data()
        if column not in df.columns:
            return {"status": "failed", "message": f"Column not found: {column}"}
        values = pd.to_numeric(df[column], errors="coerce").dropna()
        if values.empty:
            return {"status": "failed", "message": f"Column is not numeric: {column}"}
        title = title or f"Distribution of {column.replace('_', ' ')}"
        fig, ax = plt.subplots(figsize=(10, 5.8))
        ax.hist(values, bins=min(40, max(12, int(math.sqrt(len(values))))), color=CHART_COLORS["primary"], alpha=0.85, edgecolor="white")
        ax.axvline(values.median(), color=CHART_COLORS["warning"], linestyle="--", linewidth=2, label=f"Median: {compact_number(values.median())}")
        ax.set_title(title, loc="left", fontsize=15, fontweight="bold", pad=14); ax.set_xlabel(column); ax.set_ylabel("Records"); ax.legend()
        ax.xaxis.set_major_formatter(FuncFormatter(compact_number)); ax.yaxis.set_major_formatter(FuncFormatter(compact_number))
        path = self._path(title)
        return {"status": "success", "message": "Histogram created.", "path": self._finish(fig, ax, path), "title": title}

    def scatter(self, x_column: str, y_column: str, title: str | None = None) -> dict:
        df = self.data.require_data()
        if x_column not in df.columns or y_column not in df.columns:
            return {"status": "failed", "message": "One or both scatter columns are missing."}
        temp = df[[x_column, y_column]].apply(pd.to_numeric, errors="coerce").dropna()
        if len(temp) > 30000: temp = temp.sample(30000, random_state=42)
        if temp.empty:
            return {"status": "failed", "message": "No numeric data is available for the scatter plot."}
        title = title or f"{y_column.replace('_', ' ')} vs {x_column.replace('_', ' ')}"
        fig, ax = plt.subplots(figsize=(9, 6))
        ax.scatter(temp[x_column], temp[y_column], alpha=0.28, s=16, color=CHART_COLORS["primary"], edgecolors="none")
        if len(temp) >= 3:
            slope, intercept = np.polyfit(temp[x_column], temp[y_column], 1)
            x_line = np.linspace(temp[x_column].min(), temp[x_column].max(), 100)
            ax.plot(x_line, slope * x_line + intercept, color=CHART_COLORS["negative"], linewidth=2)
        ax.set_title(title, loc="left", fontsize=15, fontweight="bold", pad=14); ax.set_xlabel(x_column); ax.set_ylabel(y_column)
        ax.xaxis.set_major_formatter(FuncFormatter(compact_number)); ax.yaxis.set_major_formatter(FuncFormatter(compact_number))
        path = self._path(title)
        return {"status": "success", "message": "Scatter plot created.", "path": self._finish(fig, ax, path), "title": title}

    def correlation_heatmap(self, max_columns: int = 12) -> dict:
        df = self.data.require_data(); schema = self.data.schema or self.data.refresh_schema()
        excluded = set(schema["roles"].get("identifier", []) + schema["roles"].get("date_part", []))
        numeric = df.select_dtypes(include=np.number).drop(columns=[c for c in excluded if c in df.columns], errors="ignore")
        numeric = numeric.loc[:, numeric.nunique(dropna=True) > 1]
        if numeric.shape[1] < 2:
            return {"status": "failed", "message": "At least two valid numeric measures are needed."}
        if numeric.shape[1] > max_columns:
            numeric = numeric[numeric.var().sort_values(ascending=False).head(max_columns).index]
        corr = numeric.corr()
        fig, ax = plt.subplots(figsize=(max(8, 0.7 * len(corr) + 3), max(6, 0.65 * len(corr) + 2)))
        image = ax.imshow(corr, vmin=-1, vmax=1, cmap="RdBu_r")
        ax.set_xticks(range(len(corr))); ax.set_xticklabels(corr.columns, rotation=40, ha="right")
        ax.set_yticks(range(len(corr))); ax.set_yticklabels(corr.columns)
        for i in range(len(corr)):
            for j in range(len(corr)):
                value = corr.iloc[i, j]
                ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=8, color="white" if abs(value) > 0.55 else "black")
        fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
        title = "Correlation between valid numeric measures"
        ax.set_title(title, loc="left", fontsize=15, fontweight="bold", pad=14)
        path = self._path(title)
        return {"status": "success", "message": "Correlation heatmap created.", "path": self._finish(fig, ax, path), "title": title}

    def render_finding(self, finding: dict) -> dict:
        chart = finding.get("chart") or {}
        kind = chart.get("kind")
        if kind == "bar": return self.bar_chart(chart.get("data", []), chart.get("title", finding.get("title", "Finding")), chart.get("x", "category"), chart.get("y", "value"), chart.get("value_label", "Value"), chart.get("orientation", "horizontal"), palette=chart.get("palette", "default"), subtitle=finding.get("description"))
        if kind == "line": return self.line_chart(chart.get("data", []), chart.get("title", finding.get("title", "Trend")), chart.get("x", "period"), chart.get("y", "value"), chart.get("value_label", "Value"))
        if kind == "histogram": return self.histogram(chart.get("column"), chart.get("title"))
        if kind == "scatter": return self.scatter(chart.get("x_column"), chart.get("y_column"), chart.get("title"))
        return {"status": "skipped", "message": "This finding does not have a supported chart specification."}

    def auto_visualize(self, max_charts: int = 8) -> dict:
        discovery = self.data.analysis_cache.get("discovery")
        if not discovery:
            from tools.discovery_tools import DiscoveryTools
            discovery = DiscoveryTools(self.data).discover_problems(max_findings=max_charts * 2)
        results = []
        seen_titles = set()
        for finding in discovery.get("findings", []):
            if len(results) >= max_charts: break
            chart = finding.get("chart")
            if not chart: continue
            title = chart.get("title", finding.get("title"))
            if title in seen_titles: continue
            rendered = self.render_finding(finding)
            if rendered.get("status") == "success":
                rendered["finding_id"] = finding.get("id"); rendered["insight"] = finding.get("title")
                results.append(rendered); seen_titles.add(title)
        # Add a clean correlation view when useful and not already enough charts.
        if len(results) < max_charts:
            heatmap = self.correlation_heatmap()
            if heatmap.get("status") == "success": results.append(heatmap)
        manifest = {"status": "success", "message": f"Created {len(results)} professional chart(s).", "charts": results}
        path = Path(CHARTS_DIR) / f"chart_manifest_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
        manifest["manifest"] = str(path)
        self.data.analysis_cache["visuals"] = manifest
        return manifest
