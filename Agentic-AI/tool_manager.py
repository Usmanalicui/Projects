"""Single registry and validated dispatcher for all official tools."""
from __future__ import annotations

import inspect
import traceback
from pathlib import Path
from typing import Any

from data_manager import DataManager


class ToolManager:
    def __init__(self, data_manager: DataManager | None = None):
        self.data = data_manager or DataManager()
        self.tools: dict[str, Any] = {}
        self.load_results: dict[str, dict] = {}
        self.load_tools()

    def _load(self, name: str, class_path: str, class_name: str) -> None:
        try:
            module = __import__(class_path, fromlist=[class_name])
            cls = getattr(module, class_name)
            self.tools[name] = cls(self.data)
            self.load_results[name] = {"status": "success", "message": f"{class_name} loaded."}
        except Exception as error:
            details = traceback.format_exc()
            self.load_results[name] = {"status": "failed", "message": f"{type(error).__name__}: {error}", "details": details}
            try:
                log_dir = Path(__file__).resolve().parent / "logs"
                log_dir.mkdir(parents=True, exist_ok=True)
                with (log_dir / "tool_load_errors.log").open("a", encoding="utf-8") as handle:
                    handle.write(f"\n--- {name} ---\n{details}\n")
            except Exception:
                pass

    def load_tools(self) -> None:
        registry = {
            "file": ("tools.file_tools", "FileTools"),
            "cleaning": ("tools.cleaning_tools", "CleaningTools"),
            "statistics": ("tools.statistics_tools", "StatisticsTools"),
            "discovery": ("tools.discovery_tools", "DiscoveryTools"),
            "visualization": ("tools.visualization_tools", "VisualizationTools"),
            "report": ("tools.report_tools", "ReportTools"),
            "powerbi": ("tools.powerbi_tools", "PowerBITools"),
            "ml": ("tools.ml_tools", "MLTools"),
            "sql": ("tools.sql_tools", "SQLTools"),
            "utility": ("tools.utility_tools", "UtilityTools"),
        }
        for name, (module, cls) in registry.items():
            self._load(name, module, cls)

    def list_tools(self) -> dict:
        return {
            "status": "success",
            "tools": {
                name: {"available": name in self.tools, "actions": self.get_tool_actions(name)}
                for name in self.load_results
            },
            "load_results": self.load_results,
        }

    def get_tool_actions(self, tool_name: str) -> list[str]:
        tool = self.tools.get(tool_name)
        if tool is None:
            return []
        return sorted(name for name, method in inspect.getmembers(tool, predicate=callable) if not name.startswith("_"))

    def list_all_actions(self) -> dict[str, list[str]]:
        return {name: self.get_tool_actions(name) for name in self.tools}

    def run(self, tool_name: str, action_name: str, args: dict | None = None) -> dict:
        args = args or {}
        if tool_name not in self.tools:
            return {"status": "failed", "message": f"Tool is unavailable: {tool_name}", "load_error": self.load_results.get(tool_name)}
        tool = self.tools[tool_name]
        action = getattr(tool, action_name, None)
        if not callable(action) or action_name.startswith("_"):
            return {"status": "failed", "message": f"Action '{action_name}' does not exist on tool '{tool_name}'.", "available_actions": self.get_tool_actions(tool_name)}
        try:
            signature = inspect.signature(action)
            signature.bind(**args)
        except TypeError as error:
            return {"status": "failed", "message": f"Invalid arguments for {tool_name}.{action_name}: {error}", "expected_signature": str(inspect.signature(action))}
        try:
            value = action(**args)
            if isinstance(value, dict):
                status = value.get("status", "success")
                return {"status": status, "tool": tool_name, "action": action_name, "result": value}
            return {"status": "success", "tool": tool_name, "action": action_name, "result": value}
        except Exception as error:
            return {"status": "failed", "tool": tool_name, "action": action_name, "message": f"{type(error).__name__}: {error}"}

    def dataset_status(self) -> dict:
        return self.data.info()
