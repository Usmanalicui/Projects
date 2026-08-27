from __future__ import annotations

from data_manager import DataManager


class FileTools:
    def __init__(self, data_manager: DataManager):
        self.data = data_manager

    def list_datasets(self) -> dict:
        return self.data.list_datasets()

    def load_file(self, path: str, sheet_name=None) -> dict:
        return self.data.load_file(path, sheet_name)

    def load_csv(self, path: str) -> dict:
        return self.data.load_file(path)

    def load_excel(self, path: str, sheet_name=None) -> dict:
        return self.data.load_file(path, sheet_name)

    def load_parquet(self, path: str) -> dict:
        return self.data.load_file(path)

    def load_json(self, path: str) -> dict:
        return self.data.load_file(path)

    def list_excel_sheets(self, path: str) -> dict:
        return self.data.list_excel_sheets(path)

    def inspect_excel_sheets(self, path: str, preview_rows: int = 3) -> dict:
        return self.data.inspect_excel_sheets(path, preview_rows)

    def load_all_excel_sheets(self, path: str) -> dict:
        return self.data.load_all_excel_sheets(path)

    def set_active_sheet(self, sheet_name: str) -> dict:
        return self.data.set_active_sheet(sheet_name)

    def dataset_status(self) -> dict:
        return self.data.info()

    def head(self, rows: int = 10) -> dict:
        return self.data.head(rows)

    def describe(self) -> dict:
        return self.data.describe()

    def save(self, path: str | None = None, file_type: str = "csv") -> dict:
        return self.data.save(path, file_type)

    def clear(self) -> dict:
        return self.data.clear()

    def undo(self) -> dict:
        return self.data.undo()

    def set_column_role(self, column: str, role: str) -> dict:
        return self.data.set_column_role(column, role)
