"""Automatic, honest baseline machine-learning comparison for tabular data."""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor, RandomForestClassifier, RandomForestRegressor, HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from config import MODELS_DIR, MAX_ML_ROWS, RANDOM_STATE
from data_manager import DataManager


class MLTools:
    def __init__(self, data_manager: DataManager):
        self.data = data_manager

    def _prepare(self, target: str) -> tuple[pd.DataFrame, pd.Series, list[str], list[str], list[str]]:
        df = self.data.require_data().copy()
        if target not in df.columns:
            raise ValueError(f"Target column not found: {target}")
        schema = self.data.schema or self.data.refresh_schema()
        excluded = set(schema["roles"].get("identifier", []) + schema["roles"].get("datetime", []) + schema["roles"].get("text", []) + schema["roles"].get("high_cardinality_text", []))
        excluded.discard(target)
        X = df.drop(columns=[target] + [c for c in excluded if c in df.columns], errors="ignore")
        y = df[target]
        valid = y.notna(); X = X.loc[valid]; y = y.loc[valid]
        if len(X) > MAX_ML_ROWS:
            sample_index = X.sample(MAX_ML_ROWS, random_state=RANDOM_STATE).index; X = X.loc[sample_index]; y = y.loc[sample_index]
        # Remove columns with no variation or extreme cardinality.
        drop = [c for c in X.columns if X[c].nunique(dropna=True) <= 1 or (not pd.api.types.is_numeric_dtype(X[c]) and X[c].nunique(dropna=True) > min(1000, len(X) * 0.5))]
        X = X.drop(columns=drop)
        numeric = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
        categorical = [c for c in X.columns if c not in numeric]
        return X, y, numeric, categorical, drop

    @staticmethod
    def _preprocessor(numeric: list[str], categorical: list[str]) -> ColumnTransformer:
        numeric_pipe = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
        category_pipe = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=2))])
        return ColumnTransformer([("num", numeric_pipe, numeric), ("cat", category_pipe, categorical)], remainder="drop")

    def auto_model(self, target: str, task: str = "auto", test_size: float = 0.2) -> dict:
        try:
            X, y, numeric, categorical, dropped = self._prepare(target)
            if X.empty or len(y) < 30:
                return {"status": "failed", "message": "Not enough usable rows/features for reliable model comparison."}
            if task == "auto":
                if pd.api.types.is_numeric_dtype(y) and y.nunique() > 15:
                    task = "regression"
                else:
                    task = "classification"
            if task not in {"classification", "regression"}:
                return {"status": "failed", "message": "task must be auto, classification or regression."}

            stratify = y if task == "classification" and y.value_counts().min() >= 2 else None
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=RANDOM_STATE, stratify=stratify)
            if task == "classification":
                models = {
                    "Dummy baseline": DummyClassifier(strategy="most_frequent"),
                    "Logistic regression": LogisticRegression(max_iter=1500, class_weight="balanced"),
                    "Random forest": RandomForestClassifier(n_estimators=180, random_state=RANDOM_STATE, class_weight="balanced_subsample", n_jobs=-1),
                    "Extra trees": ExtraTreesClassifier(n_estimators=180, random_state=RANDOM_STATE, class_weight="balanced", n_jobs=-1),
                }
                scoring = "f1_weighted"
            else:
                models = {
                    "Dummy baseline": DummyRegressor(strategy="mean"),
                    "Ridge": Ridge(),
                    "Random forest": RandomForestRegressor(n_estimators=180, random_state=RANDOM_STATE, n_jobs=-1),
                    "Extra trees": ExtraTreesRegressor(n_estimators=180, random_state=RANDOM_STATE, n_jobs=-1),
                }
                scoring = "neg_mean_absolute_error"

            results = []; fitted: dict[str, Pipeline] = {}
            cv_folds = 3
            for name, model in models.items():
                preprocessor = self._preprocessor(numeric, categorical)
                pipe = Pipeline([("preprocess", preprocessor), ("model", model)])
                try:
                    cv = cross_val_score(pipe, X_train, y_train, cv=cv_folds, scoring=scoring, n_jobs=-1)
                    pipe.fit(X_train, y_train); pred = pipe.predict(X_test); fitted[name] = pipe
                    if task == "classification":
                        metrics = {"accuracy": round(float(accuracy_score(y_test, pred)), 4), "balanced_accuracy": round(float(balanced_accuracy_score(y_test, pred)), 4), "f1_weighted": round(float(f1_score(y_test, pred, average="weighted", zero_division=0)), 4), "cv_f1_mean": round(float(cv.mean()), 4), "cv_f1_std": round(float(cv.std()), 4)}
                        rank_value = metrics["cv_f1_mean"]
                    else:
                        rmse = mean_squared_error(y_test, pred) ** 0.5
                        metrics = {"r2": round(float(r2_score(y_test, pred)), 4), "mae": round(float(mean_absolute_error(y_test, pred)), 4), "rmse": round(float(rmse), 4), "cv_mae_mean": round(float(-cv.mean()), 4), "cv_mae_std": round(float(cv.std()), 4)}
                        rank_value = -metrics["cv_mae_mean"]
                    results.append({"model": name, "metrics": metrics, "rank_value": rank_value})
                except Exception as model_error:
                    results.append({"model": name, "error": f"{type(model_error).__name__}: {model_error}", "rank_value": float("-inf")})
            successful = [r for r in results if "metrics" in r]
            if not successful:
                return {"status": "failed", "message": "All candidate models failed.", "results": results}
            best = max(successful, key=lambda r: r["rank_value"]); best_pipeline = fitted[best["model"]]
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S"); model_path = Path(MODELS_DIR) / f"{task}_{target}_{stamp}.joblib"; joblib.dump(best_pipeline, model_path)
            metadata = {
                "task": task, "target": target, "best_model": best["model"], "best_metrics": best["metrics"],
                "rows_used": len(X), "features_used": list(X.columns), "dropped_features": dropped,
                "numeric_features": numeric, "categorical_features": categorical,
                "test_size": test_size, "cross_validation_folds": cv_folds,
                "warning": "Metrics are genuine holdout/cross-validation results, but domain leakage, time dependence and deployment risk still require review.",
            }
            meta_path = model_path.with_suffix(".json"); meta_path.write_text(json.dumps(metadata, indent=2, default=str), encoding="utf-8")
            result = {"status": "success", "message": "Automatic model comparison completed.", "task": task, "target": target, "best_model": best["model"], "best_metrics": best["metrics"], "all_results": results, "model_path": str(model_path), "metadata_path": str(meta_path), "limitations": ["This is a strong baseline comparison, not final production validation.", "Time-series targets need chronological validation rather than random splitting.", "Sensitive or regulated decisions require fairness, privacy and human review."]}
            self.data.analysis_cache["ml"] = result
            return result
        except Exception as error:
            return {"status": "failed", "message": f"Automatic ML failed: {type(error).__name__}: {error}"}
