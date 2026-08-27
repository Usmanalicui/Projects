from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from data_manager import DataManager


class StatisticsTools:
    def __init__(self, data_manager: DataManager):
        self.data = data_manager

    def summary(self) -> dict:
        df = self.data.require_data()
        numeric = df.select_dtypes(include=np.number)
        categorical = df.select_dtypes(exclude=np.number)
        return {
            "status": "success", "message": "Statistical summary created.",
            "numeric": numeric.describe().replace({np.nan: None}).to_dict() if not numeric.empty else {},
            "categorical": {
                str(c): {"unique": int(categorical[c].nunique(dropna=True)), "top": None if categorical[c].mode().empty else str(categorical[c].mode().iloc[0])}
                for c in categorical.columns
            },
        }

    def correlation(self, method: str = "pearson", min_abs: float = 0.0) -> dict:
        df = self.data.require_data()
        schema = self.data.schema or self.data.refresh_schema()
        excluded = set(schema["roles"].get("identifier", []) + schema["roles"].get("date_part", []))
        numeric = df.select_dtypes(include=np.number).drop(columns=[c for c in excluded if c in df.columns], errors="ignore")
        if numeric.shape[1] < 2:
            return {"status": "failed", "message": "At least two valid numeric measures are required."}
        corr = numeric.corr(method=method)
        pairs = []
        for i, a in enumerate(corr.columns):
            for b in corr.columns[i + 1:]:
                value = corr.loc[a, b]
                if pd.notna(value) and abs(value) >= float(min_abs):
                    pairs.append({"column_1": str(a), "column_2": str(b), "correlation": round(float(value), 4)})
        pairs.sort(key=lambda x: abs(x["correlation"]), reverse=True)
        return {"status": "success", "message": "Correlation analysis completed.", "method": method, "strongest_pairs": pairs[:50], "matrix": corr.round(4).to_dict()}

    def outliers(self, column: str) -> dict:
        df = self.data.require_data()
        if column not in df.columns:
            return {"status": "failed", "message": f"Column not found: {column}"}
        values = pd.to_numeric(df[column], errors="coerce").dropna()
        if values.empty:
            return {"status": "failed", "message": f"Column is not numeric: {column}"}
        q1, q3 = values.quantile([0.25, 0.75]); iqr = q3 - q1
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        mask = (values < lower) | (values > upper)
        return {"status": "success", "column": column, "lower_bound": float(lower), "upper_bound": float(upper), "outlier_count": int(mask.sum()), "outlier_pct": round(float(mask.mean() * 100), 2)}

    def chi_square(self, column1: str, column2: str) -> dict:
        df = self.data.require_data()
        if column1 not in df.columns or column2 not in df.columns:
            return {"status": "failed", "message": "One or both columns were not found."}
        table = pd.crosstab(df[column1], df[column2])
        if table.empty or min(table.shape) < 2:
            return {"status": "failed", "message": "Both columns need at least two observed categories."}
        chi2, p, dof, _ = stats.chi2_contingency(table)
        return {"status": "success", "chi_square": float(chi2), "p_value": float(p), "degrees_of_freedom": int(dof), "significant_at_0_05": bool(p < 0.05)}

    def anova(self, target: str, group: str) -> dict:
        df = self.data.require_data()
        if target not in df.columns or group not in df.columns:
            return {"status": "failed", "message": "Target or group column not found."}
        groups = [pd.to_numeric(g[target], errors="coerce").dropna().values for _, g in df.groupby(group, dropna=True)]
        groups = [g for g in groups if len(g) >= 2]
        if len(groups) < 2:
            return {"status": "failed", "message": "At least two groups with numeric values are required."}
        statistic, p = stats.f_oneway(*groups)
        return {"status": "success", "f_statistic": float(statistic), "p_value": float(p), "significant_at_0_05": bool(p < 0.05)}
