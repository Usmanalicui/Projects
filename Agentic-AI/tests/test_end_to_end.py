from __future__ import annotations

import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from config import DATASETS_DIR, CHARTS_DIR, REPORTS_DIR, POWERBI_EXPORTS_DIR
from executor import Executor
from planner import Planner
from tool_manager import ToolManager


class AgenticAIEndToEndTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(7)
        n_orders = 160
        repeats = rng.integers(1, 4, n_orders)
        order_id = np.repeat(np.arange(5000, 5000 + n_orders), repeats)
        n = len(order_id)
        dates = pd.Timestamp("2025-01-01") + pd.to_timedelta(rng.integers(0, 240, n), unit="D")
        cls.csv_path = Path(DATASETS_DIR) / "_test_real_world.csv"
        frame = pd.DataFrame({
            "item_id": np.arange(1, n + 1),
            "order_id": order_id,
            "customer_id": rng.integers(1, 90, n),
            "order_date": dates.astype(str),
            "year": dates.year,
            "region": rng.choice(["North", "South", "East"], n),
            "status": rng.choice(["Completed", "Cancelled", "Pending"], n, p=[0.62, 0.25, 0.13]),
            "revenue": np.round(rng.lognormal(5, 0.7, n), 2),
            "quantity": rng.integers(1, 6, n),
        })
        frame.loc[:15, "region"] = None
        frame = pd.concat([frame, frame.head(5)], ignore_index=True)
        frame.to_csv(cls.csv_path, index=False)

    @classmethod
    def tearDownClass(cls):
        cls.csv_path.unlink(missing_ok=True)

    def setUp(self):
        self.manager = ToolManager()

    def test_tool_registry_loads(self):
        result = self.manager.list_tools()
        failed = [x for x in result["load_results"].values() if x["status"] != "success"]
        self.assertFalse(failed)
        self.assertIn("discovery", result["tools"])

    def test_schema_does_not_treat_ids_as_dates_or_measures(self):
        loaded = self.manager.run("file", "load_file", {"path": self.csv_path.name})
        self.assertEqual(loaded["status"], "success")
        understanding = self.manager.run("discovery", "understand_dataset", {})["result"]
        roles = understanding["roles"]
        self.assertIn("item_id", roles["identifier"])
        self.assertIn("year", roles["date_part"])
        self.assertIn("order_date", roles["datetime"])
        self.assertEqual(understanding["likely_primary_business_identifier"], "order_id")

    def test_discovery_visual_report_and_powerbi(self):
        self.manager.run("file", "load_file", {"path": self.csv_path.name})
        discovery = self.manager.run("discovery", "discover_problems", {"max_findings": 8})
        self.assertEqual(discovery["status"], "success")
        self.assertGreater(discovery["result"]["finding_count"], 0)
        visuals = self.manager.run("visualization", "auto_visualize", {"max_charts": 4})
        self.assertEqual(visuals["status"], "success")
        for chart in visuals["result"]["charts"]:
            self.assertTrue(Path(chart["path"]).exists())
        report = self.manager.run("report", "create_executive_report", {"formats": ["html", "md"]})
        self.assertEqual(report["status"], "success")
        self.assertTrue(all(Path(p).exists() for p in report["result"]["files"]))
        powerbi = self.manager.run("powerbi", "create_dashboard_package", {})
        self.assertEqual(powerbi["status"], "success")
        dax_path = next(Path(p) for p in powerbi["result"]["files"] if p.endswith("dax_measures.txt"))
        dax = dax_path.read_text(encoding="utf-8")
        self.assertNotIn("SUM('_test_real_world'[item_id])", dax)
        self.assertNotIn("SUM('_test_real_world'[year])", dax)
        self.assertIn("DISTINCTCOUNT", dax)


    def test_binary_adverse_flag_uses_column_meaning(self):
        path = Path(DATASETS_DIR) / "_test_attrition.csv"
        frame = pd.DataFrame({
            "employee_id": range(1, 101),
            "department": ["A"] * 50 + ["B"] * 50,
            "attrition": ["Yes"] * 24 + ["No"] * 76,
            "salary": np.linspace(3000, 12000, 100),
        })
        frame.to_csv(path, index=False)
        try:
            self.manager.run("file", "load_file", {"path": path.name})
            result = self.manager.run("discovery", "discover_problems", {"max_findings": 6})["result"]
            outcome = next(f for f in result["findings"] if f["type"] == "outcome_rate")
            self.assertEqual(outcome["evidence"]["adverse_values"], ["yes"])
            self.assertAlmostEqual(outcome["evidence"]["adverse_rate_pct"], 24.0)
        finally:
            path.unlink(missing_ok=True)

    def test_describe_returns_summary(self):
        self.manager.run("file", "load_file", {"path": self.csv_path.name})
        result = self.manager.run("file", "describe", {})
        self.assertEqual(result["status"], "success")
        self.assertIn("summary", result["result"])

    def test_failed_load_stops_plan_before_analysis(self):
        planner = Planner(self.manager.list_all_actions(), None)
        plan = planner.create_plan("analyze missing_file.csv", self.manager.dataset_status())
        execution = Executor(self.manager).execute(plan)
        self.assertEqual(execution["status"], "failed")
        self.assertEqual(execution["steps_executed"], 1)
        self.assertEqual(execution["results"][0]["action"], "load_file")

    def test_sql_is_read_only(self):
        self.manager.run("file", "load_file", {"path": self.csv_path.name})
        denied = self.manager.run("sql", "query_dataset", {"query": "DROP TABLE data"})
        self.assertEqual(denied["status"], "failed")
        allowed = self.manager.run("sql", "query_dataset", {"query": "SELECT COUNT(DISTINCT order_id) AS orders FROM data"})
        self.assertEqual(allowed["status"], "success")


if __name__ == "__main__":
    unittest.main()
