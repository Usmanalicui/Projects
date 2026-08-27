from __future__ import annotations

from datetime import datetime
from pathlib import Path

from data_manager import DataManager
from memory import Memory


class UtilityTools:
    def __init__(self, data_manager: DataManager):
        self.data = data_manager
        self.memory = Memory()

    def chat(self, message: str) -> dict:
        return {"status": "success", "message": message, "note": "No data tool was required."}

    def dataset_status(self) -> dict:
        return self.data.info()

    def current_time(self) -> dict:
        return {"status": "success", "current_time": datetime.now().isoformat(timespec="seconds")}

    def save_text(self, text: str, path: str) -> dict:
        target = Path(path); target.parent.mkdir(parents=True, exist_ok=True); target.write_text(str(text), encoding="utf-8")
        return {"status": "success", "message": "Text saved.", "path": str(target)}

    def save_feedback(self, message: str, context: dict | None = None) -> dict:
        return self.memory.add_feedback(message, context)
