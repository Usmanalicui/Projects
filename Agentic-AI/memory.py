"""Persistent conversation, project notes, user feedback and run history."""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

from config import MEMORY_DIR


class Memory:
    def __init__(self, path: str | Path | None = None):
        self.path = Path(path or (MEMORY_DIR / "memory.json"))
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.data = self._load()

    def _load(self) -> dict:
        if not self.path.exists():
            return {"conversation": [], "project_notes": [], "feedback": [], "runs": []}
        try:
            value = json.loads(self.path.read_text(encoding="utf-8"))
            return value if isinstance(value, dict) else {"conversation": [], "project_notes": [], "feedback": [], "runs": []}
        except Exception:
            return {"conversation": [], "project_notes": [], "feedback": [], "runs": []}

    def _save(self) -> None:
        self.path.write_text(json.dumps(self.data, indent=2, ensure_ascii=False, default=str), encoding="utf-8")

    def add_message(self, role: str, content: str) -> None:
        self.data.setdefault("conversation", []).append({"role": role, "content": str(content), "time": datetime.now().isoformat(timespec="seconds")})
        self.data["conversation"] = self.data["conversation"][-500:]
        self._save()

    def recent_text(self, limit: int = 8) -> str:
        messages = self.data.get("conversation", [])[-limit:]
        return "\n".join(f"{m.get('role')}: {m.get('content')}" for m in messages)

    def add_feedback(self, feedback: str, context: dict | None = None) -> dict:
        entry = {"feedback": feedback, "context": context or {}, "time": datetime.now().isoformat(timespec="seconds")}
        self.data.setdefault("feedback", []).append(entry)
        self._save()
        return {"status": "success", "message": "Feedback saved for future runs.", "entry": entry}

    def add_run(self, request: str, plan: dict, result: dict) -> None:
        self.data.setdefault("runs", []).append({"request": request, "plan": plan, "result": result, "time": datetime.now().isoformat(timespec="seconds")})
        self.data["runs"] = self.data["runs"][-100:]
        self._save()

    def project_context(self) -> dict:
        return {
            "recent_feedback": self.data.get("feedback", [])[-20:],
            "project_notes": self.data.get("project_notes", [])[-20:],
        }
