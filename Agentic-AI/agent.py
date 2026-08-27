"""Central coordinator for memory, planning, execution, optional Gemini and one safe repair attempt."""
from __future__ import annotations

import json
from typing import Any

from config import GEMINI_API_KEY, GEMINI_MODEL
from executor import Executor
from memory import Memory
from planner import Planner
from tool_manager import ToolManager


class Agent:
    def __init__(self):
        self.memory = Memory()
        self.tool_manager = ToolManager()
        self.executor = Executor(self.tool_manager)
        self.model_name = GEMINI_MODEL
        self.gemini_error: str | None = None
        self.gemini_verified = False
        self.gemini_client = self._setup_gemini()
        self.planner = Planner(self.tool_manager.list_all_actions(), self.ask_gemini)
        self.last_plan: dict | None = None
        self.last_execution: dict | None = None

    def _setup_gemini(self):
        if not GEMINI_API_KEY:
            self.gemini_error = "No API key found. The local analytical engine still works without Gemini."
            return None
        try:
            from google import genai
            return genai.Client(api_key=GEMINI_API_KEY)
        except Exception as error:
            self.gemini_error = f"{type(error).__name__}: {error}"
            return None

    def ask_gemini(self, prompt: str) -> dict:
        if self.gemini_client is None:
            return {"status": "failed", "message": self.gemini_error or "Gemini is unavailable."}
        try:
            response = self.gemini_client.models.generate_content(model=self.model_name, contents=prompt)
            text = getattr(response, "text", None) or str(response)
            self.gemini_verified = True; self.gemini_error = None
            return {"status": "success", "message": text}
        except Exception as error:
            self.gemini_error = f"{type(error).__name__}: {error}"
            return {"status": "failed", "message": self.gemini_error}

    @staticmethod
    def _short(value: Any, limit: int = 24000) -> str:
        text = json.dumps(value, indent=2, ensure_ascii=False, default=str)
        return text if len(text) <= limit else text[:limit] + "\n... shortened ..."

    def _local_reply(self, execution: dict) -> str:
        lines = [execution.get("message", "Task finished.")]
        for step in execution.get("results", []):
            label = f"{step.get('tool')}.{step.get('action')}"
            result = step.get("result", {})
            if step.get("status") == "failed":
                lines.append(f"- FAILED {label}: {step.get('message') or result.get('message')}")
                suggestion = result.get("suggestion") if isinstance(result, dict) else None
                if suggestion: lines.append(f"  Next: {suggestion}")
                continue
            message = result.get("message") if isinstance(result, dict) else None
            lines.append(f"- OK {label}: {message or 'completed'}")
            if isinstance(result, dict):
                for key in ["file", "path", "folder", "findings_file", "manifest", "model_path", "metadata_path"]:
                    if result.get(key): lines.append(f"  {key}: {result[key]}")
                if result.get("files"):
                    for path in result["files"][:12]: lines.append(f"  file: {path}")
                if result.get("findings") and isinstance(result["findings"], list):
                    for finding in result["findings"][:5]:
                        lines.append(f"  {finding.get('rank')}. {finding.get('title')} [{finding.get('severity')}] — {finding.get('description')}")
                discovery = result.get("discovery")
                if isinstance(discovery, dict):
                    for finding in discovery.get("findings", [])[:5]:
                        lines.append(f"  {finding.get('rank')}. {finding.get('title')} [{finding.get('severity')}] — {finding.get('description')}")
        return "\n".join(lines)

    def _final_prompt(self, user_message: str, plan: dict, execution: dict) -> str:
        return f"""You are Agentic-AI. Summarize only verified execution results for the user in plain language.
Never invent metrics, causes, files or success. Distinguish row count from unique entity count. State that correlations and automatic findings do not prove causality. Mention generated paths.
User request: {user_message}
Plan: {self._short(plan, 7000)}
Execution: {self._short(execution, 20000)}
"""

    def chat(self, user_message: str) -> str:
        self.memory.add_message("user", user_message)
        status = {"dataset": self.tool_manager.dataset_status(), "memory": self.memory.project_context()}
        plan = self.planner.create_plan(user_message, status)
        self.last_plan = plan
        execution = self.executor.execute(plan)

        # One controlled repair attempt. Never repair a failed file load into stale-data analysis.
        load_failed = any(r.get("tool") == "file" and r.get("action") == "load_file" and r.get("status") == "failed" for r in execution.get("results", []))
        if execution.get("status") in {"failed", "partial_success"} and not load_failed and self.gemini_client is not None:
            repaired = self.planner.repair_plan(user_message, plan, execution, self.tool_manager.dataset_status())
            if repaired:
                repair_execution = self.executor.execute(repaired)
                execution = {"status": repair_execution.get("status"), "message": "Initial plan needed one repair attempt.", "initial_execution": execution, "repair_plan": repaired, "results": repair_execution.get("results", []), "steps_requested": repair_execution.get("steps_requested"), "steps_executed": repair_execution.get("steps_executed")}
                plan = repaired
        self.last_execution = execution
        self.memory.add_run(user_message, plan, execution)

        response = None
        if self.gemini_client is not None:
            generated = self.ask_gemini(self._final_prompt(user_message, plan, execution))
            if generated.get("status") == "success": response = generated.get("message")
        if not response:
            response = self._local_reply(execution)
        self.memory.add_message("assistant", response)
        return response

    def status(self) -> dict:
        return {
            "app": "Agentic-AI", "gemini_client_ready": self.gemini_client is not None,
            "gemini_verified_by_request": self.gemini_verified, "gemini_error": self.gemini_error,
            "model_name": self.model_name, "tools": self.tool_manager.list_tools(),
            "dataset": self.tool_manager.dataset_status(),
            "available_datasets": self.tool_manager.data.list_datasets(),
        }
