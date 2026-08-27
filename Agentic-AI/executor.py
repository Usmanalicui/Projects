"""Sequential plan executor with stop-on-load-failure and explicit partial success."""
from __future__ import annotations

from typing import Any

from tool_manager import ToolManager


class Executor:
    def __init__(self, tool_manager: ToolManager):
        self.tool_manager = tool_manager

    @staticmethod
    def normalize_plan(plan: Any) -> dict:
        if isinstance(plan, list):
            return {"status": "success", "goal": "Execute requested actions", "steps": plan}
        if not isinstance(plan, dict):
            return {"status": "failed", "message": "Plan must be a dictionary or list."}
        steps = plan.get("steps")
        if not isinstance(steps, list):
            return {"status": "failed", "message": "Plan has no valid steps list."}
        return plan

    def execute(self, plan: Any) -> dict:
        plan = self.normalize_plan(plan)
        if plan.get("status") == "failed":
            return plan
        results = []
        stopped = False
        for index, raw_step in enumerate(plan.get("steps", []), 1):
            if not isinstance(raw_step, dict):
                results.append({"step": index, "status": "failed", "message": "Invalid step format."}); stopped = True; break
            tool = raw_step.get("tool"); action = raw_step.get("action"); args = raw_step.get("args") or {}
            step_result = self.tool_manager.run(tool, action, args)
            step_result["step"] = index; step_result["description"] = raw_step.get("description")
            results.append(step_result)
            if step_result.get("status") == "failed" and not raw_step.get("continue_on_error", False):
                stopped = True; break
        failures = [r for r in results if r.get("status") == "failed"]
        successes = [r for r in results if r.get("status") == "success"]
        status = "success" if not failures and len(results) == len(plan.get("steps", [])) else ("partial_success" if successes else "failed")
        return {
            "status": status, "message": "Plan completed." if status == "success" else "Plan stopped after a failed step." if stopped else "Plan completed with failures.",
            "goal": plan.get("goal"), "source": plan.get("source"), "steps_requested": len(plan.get("steps", [])),
            "steps_executed": len(results), "stopped": stopped, "results": results,
        }
