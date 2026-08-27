"""Hybrid deterministic/Gemini planner with a strict tool allowlist."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Callable

from config import DATASETS_DIR, SUPPORTED_DATA_FILES


class Planner:
    def __init__(self, tool_catalog: dict[str, list[str]], reasoning_function: Callable[[str], dict] | None = None):
        self.tool_catalog = tool_catalog
        self.reasoning_function = reasoning_function

    @staticmethod
    def _plan(goal: str, steps: list[dict], source: str = "rules") -> dict:
        return {"status": "success", "goal": goal, "source": source, "steps": steps}

    def _files(self) -> list[str]:
        return sorted(p.name for p in Path(DATASETS_DIR).iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_DATA_FILES)

    def extract_file(self, message: str) -> str | None:
        lower = message.casefold()
        for name in sorted(self._files(), key=len, reverse=True):
            if name.casefold() in lower:
                return name
        quoted = re.search(r"[\"']([^\"']+\.(?:csv|xlsx|xls|parquet|json))[\"']", message, re.I)
        if quoted: return quoted.group(1)
        # Fallback for a filename that is not currently present in datasets.
        # Remove common command words so "load sales.csv" does not become the filename.
        stripped = re.sub(
            r"^\s*(?:please\s+)?(?:load|open|read|import|analy[sz]e|inspect|profile|clean|visuali[sz]e|use)\s+(?:the\s+)?(?:file\s+|dataset\s+)?",
            "",
            message,
            count=1,
            flags=re.I,
        ).strip()
        path = re.search(r"(?:[A-Za-z]:[\\/][^\n\r]+?|[^\n\r]+?)\.(?:csv|xlsx|xls|parquet|json)", stripped, re.I)
        return path.group(0).strip().strip('\"').strip("'") if path else None

    @staticmethod
    def _load_step(path: str) -> dict:
        return {"tool": "file", "action": "load_file", "args": {"path": path}, "description": f"Load {path}"}

    def rule_based_plan(self, message: str) -> dict | None:
        text = message.strip(); lower = text.casefold(); file_name = self.extract_file(text)
        load = [self._load_step(file_name)] if file_name else []

        if lower in {"status", "dataset status", "info"}:
            return self._plan("Show active dataset status", [{"tool": "file", "action": "dataset_status", "args": {}}])
        if "list dataset" in lower or "show dataset" in lower or lower == "datasets":
            return self._plan("List available datasets", [{"tool": "file", "action": "list_datasets", "args": {}}])
        if file_name and any(w in lower for w in ["load", "open", "read", "import"]) and not any(w in lower for w in ["analy", "discover", "report", "dashboard", "visual", "graph", "chart"]):
            return self._plan("Load dataset", load)
        if file_name and "sheet" in lower and any(w in lower for w in ["list", "inspect", "show"]):
            action = "inspect_excel_sheets" if "inspect" in lower or "preview" in lower else "list_excel_sheets"
            return self._plan("Inspect Excel workbook", [{"tool": "file", "action": action, "args": {"path": file_name}}])
        if any(w in lower for w in ["preview", "show rows", "head"]):
            return self._plan("Preview dataset", load + [{"tool": "file", "action": "head", "args": {"rows": 10}}])
        if any(w in lower for w in ["understand dataset", "schema", "column roles", "data dictionary", "what is in this data"]):
            return self._plan("Understand dataset structure", load + [{"tool": "discovery", "action": "understand_dataset", "args": {}}])
        if any(w in lower for w in ["audit data", "data quality", "profile dirty", "check dirty", "cleaning plan"]):
            return self._plan("Audit data quality safely", load + [{"tool": "cleaning", "action": "audit", "args": {}}])
        if any(w in lower for w in ["apply safe cleaning", "clean safely", "apply suggested cleaning"]):
            return self._plan("Apply low/medium-risk cleaning suggestions", load + [{"tool": "cleaning", "action": "apply_safe_suggestions", "args": {}}])
        if "undo" in lower:
            return self._plan("Undo last dataset change", [{"tool": "cleaning", "action": "undo", "args": {}}])
        if any(w in lower for w in ["discover problem", "find problem", "find insights", "find issues", "automatic analysis", "analyze automatically"]):
            return self._plan("Discover the strongest evidence-based problems", load + [{"tool": "discovery", "action": "full_analysis", "args": {}}, {"tool": "visualization", "action": "auto_visualize", "args": {"max_charts": 8}}])
        if any(w in lower for w in ["graph", "visual", "chart"]):
            return self._plan("Create professional automatic visuals", load + [{"tool": "discovery", "action": "full_analysis", "args": {}}, {"tool": "visualization", "action": "auto_visualize", "args": {"max_charts": 8}}])
        if "power bi" in lower or "powerbi" in lower:
            steps = load + [{"tool": "discovery", "action": "full_analysis", "args": {}}, {"tool": "visualization", "action": "auto_visualize", "args": {"max_charts": 8}}, {"tool": "powerbi", "action": "create_dashboard_package", "args": {"title": "Agentic-AI Dashboard"}}]
            return self._plan("Prepare a validated Power BI package", steps)
        if "report" in lower:
            formats = ["html", "md"]
            if "pdf" in lower: formats.append("pdf")
            if "word" in lower or "docx" in lower: formats.append("docx")
            return self._plan("Create an executive analysis report", load + [{"tool": "discovery", "action": "full_analysis", "args": {}}, {"tool": "visualization", "action": "auto_visualize", "args": {"max_charts": 8}}, {"tool": "report", "action": "create_executive_report", "args": {"title": "Automated Data Analysis Report", "formats": formats}}])
        if any(w in lower for w in ["full analysis", "complete analysis", "analyze this dataset", "analyse this dataset", "analyze data", "analyse data"]) or (file_name and re.search(r"\banaly[sz]e\b", lower)):
            steps = load + [
                {"tool": "cleaning", "action": "audit", "args": {}},
                {"tool": "discovery", "action": "full_analysis", "args": {}},
                {"tool": "visualization", "action": "auto_visualize", "args": {"max_charts": 8}},
                {"tool": "report", "action": "create_executive_report", "args": {"title": "Automated Data Analysis Report", "formats": ["html", "md"]}},
            ]
            if "power" in lower or "dashboard" in lower:
                steps.append({"tool": "powerbi", "action": "create_dashboard_package", "args": {"title": "Agentic-AI Dashboard"}})
            return self._plan("Run complete generic analysis", steps)

        ml = re.search(r"(?:predict|model|target)\s+(?:the\s+)?(?:column\s+)?[\"']?([A-Za-z0-9_ .-]+?)[\"']?(?:\s+using|\s+with|\s*$)", text, re.I)
        if any(w in lower for w in ["train model", "compare models", "predict", "machine learning"]):
            target = ml.group(1).strip() if ml else None
            if target:
                return self._plan("Compare honest ML baselines", load + [{"tool": "ml", "action": "auto_model", "args": {"target": target, "task": "auto"}}])

        sql_match = re.search(r"((?:select|with)\s+.+)", text, re.I | re.S)
        if sql_match:
            return self._plan("Run read-only SQL on the active dataset", load + [{"tool": "sql", "action": "query_dataset", "args": {"query": sql_match.group(1)}}])

        role_match = re.search(r"(?:remember|set)\s+(?:that\s+)?[\"']?(.+?)[\"']?\s+(?:is|as)\s+(identifier|datetime|date_part|categorical|status|currency|quantity|numeric_measure|percentage|text)", text, re.I)
        if role_match:
            return self._plan("Save a dataset role correction", [{"tool": "file", "action": "set_column_role", "args": {"column": role_match.group(1).strip(), "role": role_match.group(2).lower()}}])
        feedback_match = re.search(r"^(?:feedback|remember this|lesson)\s*[:\-]?\s*(.+)$", text, re.I | re.S)
        if feedback_match:
            return self._plan("Save user feedback", [{"tool": "utility", "action": "save_feedback", "args": {"message": feedback_match.group(1).strip()}}])
        return None

    def create_plan(self, message: str, dataset_status: dict | None = None) -> dict:
        rules = self.rule_based_plan(message)
        if rules: return self.validate_plan(rules)
        if self.reasoning_function:
            prompt = self._planning_prompt(message, dataset_status or {})
            response = self.reasoning_function(prompt)
            if response.get("status") == "success":
                parsed = self._extract_json(response.get("message", ""))
                if parsed:
                    validated = self.validate_plan(parsed)
                    if validated.get("status") == "success": return validated
        return self._plan("Respond safely", [{"tool": "utility", "action": "chat", "args": {"message": message}}], "fallback")

    def _planning_prompt(self, message: str, dataset_status: dict) -> str:
        return f"""You are a planner for a tabular data analysis application. Return JSON only.
Allowed tools and actions: {json.dumps(self.tool_catalog)}
Current dataset status: {json.dumps(dataset_status, default=str)[:6000]}
User request: {message}
Schema: {{"status":"success","goal":"...","source":"gemini","steps":[{{"tool":"...","action":"...","args":{{}}}}]}}
Rules: use only allowed actions; never invent files; load a requested file first; stop relying on an old dataset if loading fails; automatic analysis should use discovery.full_analysis then visualization.auto_visualize; use cleaning.audit before any cleaning; never claim Power BI creates a .pbix.
"""

    @staticmethod
    def _extract_json(text: str) -> dict | None:
        try: return json.loads(text)
        except Exception: pass
        match = re.search(r"\{.*\}", text, re.S)
        if match:
            try: return json.loads(match.group(0))
            except Exception: return None
        return None

    def validate_plan(self, plan: dict) -> dict:
        if not isinstance(plan, dict) or not isinstance(plan.get("steps"), list):
            return {"status": "failed", "message": "Planner returned an invalid plan."}
        clean_steps = []
        for step in plan["steps"][:20]:
            if not isinstance(step, dict): continue
            tool, action = step.get("tool"), step.get("action")
            if tool not in self.tool_catalog or action not in self.tool_catalog.get(tool, []):
                continue
            clean_steps.append({"tool": tool, "action": action, "args": step.get("args") if isinstance(step.get("args"), dict) else {}, "description": step.get("description"), "continue_on_error": bool(step.get("continue_on_error", False))})
        if not clean_steps:
            return {"status": "failed", "message": "No valid allowed steps were produced."}
        return {"status": "success", "goal": str(plan.get("goal", "Execute request")), "source": str(plan.get("source", "validated")), "steps": clean_steps}

    def repair_plan(self, user_message: str, failed_plan: dict, execution: dict, dataset_status: dict) -> dict | None:
        if not self.reasoning_function: return None
        prompt = f"""Repair a failed data-tool plan. Return JSON only and use only this catalog: {json.dumps(self.tool_catalog)}.
User request: {user_message}
Dataset status: {json.dumps(dataset_status, default=str)[:5000]}
Failed plan: {json.dumps(failed_plan, default=str)[:6000]}
Execution: {json.dumps(execution, default=str)[:8000]}
Do not retry a missing/failed file load with an old dataset. Use at most 5 steps.
"""
        response = self.reasoning_function(prompt)
        if response.get("status") != "success": return None
        parsed = self._extract_json(response.get("message", ""))
        if not parsed: return None
        validated = self.validate_plan(parsed)
        return validated if validated.get("status") == "success" else None
