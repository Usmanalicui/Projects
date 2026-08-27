"""Shared dataset state, safe loading, snapshots and cached analysis artifacts."""
from __future__ import annotations

import difflib
import json
import os
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from config import BASE_DIR, DATASETS_DIR, SUPPORTED_DATA_FILES, MAX_PREVIEW_ROWS
from schema_analyzer import SchemaAnalyzer


class DataManager:
    def __init__(self):
        self.df: pd.DataFrame | None = None
        self.file_path: str | None = None
        self.file_name: str | None = None
        self.active_sheet: str | int | None = None
        self.sheets: dict[str, pd.DataFrame] = {}
        self.last_error: dict[str, Any] | None = None
        self.schema_analyzer = SchemaAnalyzer()
        self.schema: dict[str, Any] | None = None
        self.analysis_cache: dict[str, Any] = {}
        self.snapshots: list[tuple[str, pd.DataFrame]] = []

    @staticmethod
    def _success(message: str, **kwargs) -> dict:
        return {"status": "success", "message": message, **kwargs}

    def _failed(self, message: str, suggestion: str | None = None, **kwargs) -> dict:
        self.last_error = {"message": message, "suggestion": suggestion, "time": datetime.now().isoformat(timespec="seconds")}
        result = {"status": "failed", "message": message, **kwargs}
        if suggestion:
            result["suggestion"] = suggestion
        return result

    def has_data(self) -> bool:
        return isinstance(self.df, pd.DataFrame) and not self.df.empty

    def require_data(self) -> pd.DataFrame:
        if not self.has_data():
            raise ValueError("No dataset is loaded. Load a CSV, Excel, Parquet or JSON file first.")
        return self.df  # type: ignore[return-value]

    def get_data(self) -> pd.DataFrame:
        return self.require_data()

    def set_data(self, df: pd.DataFrame, reason: str = "dataset update") -> dict:
        if not isinstance(df, pd.DataFrame):
            return self._failed("The provided object is not a pandas DataFrame.")
        if self.has_data():
            self.create_snapshot(reason=f"before {reason}")
        self.df = df.copy()
        self.schema = self.schema_analyzer.analyze(self.df, self.file_name)
        self.analysis_cache.clear()
        return self._success("Dataset updated safely.", rows=len(df), columns=len(df.columns), schema=self.schema)

    def _dataset_files(self) -> list[Path]:
        return sorted([p for p in DATASETS_DIR.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_DATA_FILES])

    def list_datasets(self) -> dict:
        files = self._dataset_files()
        return self._success(
            f"Found {len(files)} supported dataset file(s).",
            files=[{"name": p.name, "size_mb": round(p.stat().st_size / 1024 / 1024, 2), "type": p.suffix.lower()} for p in files],
        )

    def resolve_path(self, path: str | os.PathLike | None) -> Path | None:
        if path is None:
            return None
        raw = str(path).strip().strip('"').strip("'")
        if not raw:
            return None
        expanded = Path(os.path.expanduser(os.path.expandvars(raw)))
        for candidate in [expanded, BASE_DIR / expanded, DATASETS_DIR / expanded.name]:
            if candidate.exists() and candidate.is_file():
                return candidate.resolve()
        files = self._dataset_files()
        exact = next((p for p in files if p.name.casefold() == expanded.name.casefold()), None)
        if exact:
            return exact.resolve()
        matches = difflib.get_close_matches(expanded.name, [p.name for p in files], n=1, cutoff=0.68)
        if matches:
            return next(p for p in files if p.name == matches[0]).resolve()
        return None

    def _commit_loaded(self, df: pd.DataFrame, path: Path, sheet_name: str | int | None = None) -> dict:
        if df.empty:
            return self._failed("The selected dataset is empty.")
        # Only replace active data after loading succeeds.
        self.df = df
        self.file_path = str(path)
        self.file_name = path.name
        self.active_sheet = sheet_name
        self.schema = self.schema_analyzer.analyze(df, path.name)
        self.analysis_cache.clear()
        self.snapshots.clear()
        return self._success(
            "Dataset loaded successfully.", file=path.name, path=str(path), sheet=sheet_name,
            rows=int(len(df)), columns=int(len(df.columns)), column_names=[str(c) for c in df.columns], schema=self.schema,
        )

    def load_file(self, path: str, sheet_name: str | int | None = None) -> dict:
        resolved = self.resolve_path(path)
        if resolved is None:
            return self._failed(
                f"Dataset not found: {path}",
                "Use 'list datasets' and use the exact filename.",
                available_files=[p.name for p in self._dataset_files()],
            )
        try:
            suffix = resolved.suffix.lower()
            if suffix == ".csv":
                return self._load_csv(resolved)
            if suffix in {".xlsx", ".xls"}:
                return self._load_excel(resolved, sheet_name)
            if suffix == ".parquet":
                return self._commit_loaded(pd.read_parquet(resolved), resolved)
            if suffix == ".json":
                try:
                    df = pd.read_json(resolved)
                except ValueError:
                    df = pd.read_json(resolved, lines=True)
                return self._commit_loaded(df, resolved)
            return self._failed(f"Unsupported file type: {suffix}")
        except Exception as error:
            return self._failed(f"Could not load dataset: {type(error).__name__}: {error}")

    def _load_csv(self, path: Path) -> dict:
        errors: list[str] = []
        for encoding in ["utf-8", "utf-8-sig", "cp1252", "latin1"]:
            try:
                return self._commit_loaded(pd.read_csv(path, encoding=encoding, low_memory=False), path)
            except UnicodeDecodeError as error:
                errors.append(str(error))
            except pd.errors.ParserError:
                try:
                    return self._commit_loaded(pd.read_csv(path, encoding=encoding, sep=None, engine="python"), path)
                except Exception as error:
                    errors.append(str(error))
            except Exception as error:
                errors.append(str(error))
        return self._failed("Could not parse the CSV file.", details=errors[-3:])

    def _load_excel(self, path: Path, sheet_name: str | int | None = None) -> dict:
        book = pd.ExcelFile(path)
        if sheet_name is None:
            sheet_name = book.sheet_names[0]
        df = pd.read_excel(path, sheet_name=sheet_name)
        return self._commit_loaded(df, path, sheet_name)

    def list_excel_sheets(self, path: str) -> dict:
        resolved = self.resolve_path(path)
        if resolved is None or resolved.suffix.lower() not in {".xlsx", ".xls"}:
            return self._failed(f"Excel file not found: {path}")
        try:
            sheets = pd.ExcelFile(resolved).sheet_names
            return self._success("Excel sheets inspected.", file=resolved.name, sheets=sheets)
        except Exception as error:
            return self._failed(f"Could not inspect Excel sheets: {error}")

    def inspect_excel_sheets(self, path: str, preview_rows: int = 3) -> dict:
        resolved = self.resolve_path(path)
        if resolved is None:
            return self._failed(f"Excel file not found: {path}")
        try:
            previews = {}
            for sheet in pd.ExcelFile(resolved).sheet_names:
                frame = pd.read_excel(resolved, sheet_name=sheet, nrows=preview_rows)
                previews[sheet] = {"columns": [str(c) for c in frame.columns], "preview": frame.where(pd.notna(frame), None).to_dict("records")}
            return self._success("Excel workbook inspected.", file=resolved.name, sheets=previews)
        except Exception as error:
            return self._failed(f"Could not inspect workbook: {error}")

    def load_all_excel_sheets(self, path: str) -> dict:
        resolved = self.resolve_path(path)
        if resolved is None:
            return self._failed(f"Excel file not found: {path}")
        try:
            self.sheets = pd.read_excel(resolved, sheet_name=None)
            first = next(iter(self.sheets))
            result = self._commit_loaded(self.sheets[first], resolved, first)
            result["loaded_sheets"] = {name: {"rows": len(df), "columns": len(df.columns)} for name, df in self.sheets.items()}
            return result
        except Exception as error:
            return self._failed(f"Could not load workbook: {error}")

    def set_active_sheet(self, sheet_name: str) -> dict:
        if sheet_name not in self.sheets:
            return self._failed(f"Sheet is not loaded: {sheet_name}", available_sheets=list(self.sheets))
        self.df = self.sheets[sheet_name].copy()
        self.active_sheet = sheet_name
        self.schema = self.schema_analyzer.analyze(self.df, self.file_name)
        self.analysis_cache.clear()
        return self._success("Active sheet changed.", sheet=sheet_name, rows=len(self.df), columns=len(self.df.columns), schema=self.schema)

    def refresh_schema(self) -> dict:
        df = self.require_data()
        self.schema = self.schema_analyzer.analyze(df, self.file_name)
        return self.schema

    def set_column_role(self, column: str, role: str) -> dict:
        df = self.require_data()
        result = self.schema_analyzer.set_override(df, column, role, self.file_name)
        if result["status"] == "success":
            self.refresh_schema()
        return result

    def info(self) -> dict:
        if not self.has_data():
            return {"status": "empty", "message": "No dataset is loaded."}
        df = self.require_data()
        return self._success(
            "Active dataset information.", file=self.file_name, path=self.file_path, sheet=self.active_sheet,
            rows=len(df), columns=len(df.columns), memory_mb=round(df.memory_usage(deep=True).sum() / 1024 / 1024, 2),
            schema=self.schema or self.refresh_schema(), cached_artifacts=list(self.analysis_cache),
        )

    def head(self, rows: int = MAX_PREVIEW_ROWS) -> dict:
        df = self.require_data().head(max(1, min(int(rows), 100)))
        return self._success("Dataset preview.", preview=df.where(pd.notna(df), None).to_dict("records"))

    def describe(self) -> dict:
        df = self.require_data()
        summary = df.describe(include="all").replace({float("nan"): None})
        return self._success("Descriptive statistics created.", summary=summary.to_dict())

    def create_snapshot(self, reason: str = "manual snapshot") -> dict:
        df = self.require_data()
        self.snapshots.append((reason, df.copy(deep=True)))
        self.snapshots = self.snapshots[-5:]
        return self._success("Snapshot created.", reason=reason, snapshots=len(self.snapshots))

    def undo(self) -> dict:
        if not self.snapshots:
            return self._failed("No snapshot is available to restore.")
        reason, frame = self.snapshots.pop()
        self.df = frame
        self.refresh_schema()
        self.analysis_cache.clear()
        return self._success("Last dataset change was undone.", restored_snapshot=reason, rows=len(frame), columns=len(frame.columns))

    def save(self, path: str | None = None, file_type: str = "csv") -> dict:
        df = self.require_data()
        if path is None:
            stem = Path(self.file_name or "dataset").stem + "_prepared"
            path = str(DATASETS_DIR / f"{stem}.{file_type}")
        target = Path(path)
        if not target.is_absolute():
            target = BASE_DIR / target
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            if target.suffix.lower() == ".csv":
                df.to_csv(target, index=False)
            elif target.suffix.lower() in {".xlsx", ".xls"}:
                df.to_excel(target, index=False)
            elif target.suffix.lower() == ".parquet":
                df.to_parquet(target, index=False)
            elif target.suffix.lower() == ".json":
                df.to_json(target, orient="records", date_format="iso", indent=2)
            else:
                return self._failed(f"Unsupported output type: {target.suffix}")
            return self._success("Dataset saved.", path=str(target), rows=len(df), columns=len(df.columns))
        except Exception as error:
            return self._failed(f"Could not save dataset: {error}")

    def clear(self) -> dict:
        self.df = None
        self.file_path = self.file_name = None
        self.active_sheet = None
        self.sheets = {}
        self.schema = None
        self.analysis_cache.clear()
        self.snapshots.clear()
        return self._success("Active dataset cleared.")
