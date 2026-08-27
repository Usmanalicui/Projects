"""Central configuration for Agentic-AI."""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

APP_NAME = "Agentic-AI"
APP_VERSION = "1.0.0"
APP_DESCRIPTION = "Autonomous assistant for real-world tabular data"

GEMINI_API_KEY = (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").strip()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip()

DATASETS_DIR = BASE_DIR / "datasets"
CHARTS_DIR = BASE_DIR / "charts"
REPORTS_DIR = BASE_DIR / "reports"
MODELS_DIR = BASE_DIR / "models"
LOGS_DIR = BASE_DIR / "logs"
MEMORY_DIR = BASE_DIR / "memory"
TEMP_DIR = BASE_DIR / "temp"
POWERBI_EXPORTS_DIR = BASE_DIR / "powerbi_exports"

SUPPORTED_DATA_FILES = {".csv", ".xlsx", ".xls", ".parquet", ".json"}
MAX_PREVIEW_ROWS = 10
MAX_CATEGORY_LEVELS = 50
MAX_ANALYSIS_ROWS = int(os.getenv("MAX_ANALYSIS_ROWS", "250000"))
MAX_ML_ROWS = int(os.getenv("MAX_ML_ROWS", "100000"))
RANDOM_STATE = 42

# Professional chart defaults. Users can edit these later without touching tool code.
CHART_DPI = 220
CHART_STYLE = "seaborn-v0_8-whitegrid"
CHART_COLORS = {
    "primary": "#2457A7",
    "secondary": "#667085",
    "positive": "#1B8A5A",
    "negative": "#C63C3C",
    "warning": "#D48A00",
    "accent": "#6F52ED",
    "light": "#DDE6F5",
}

for folder in [
    DATASETS_DIR, CHARTS_DIR, REPORTS_DIR, MODELS_DIR, LOGS_DIR,
    MEMORY_DIR, TEMP_DIR, POWERBI_EXPORTS_DIR,
]:
    folder.mkdir(parents=True, exist_ok=True)

# Compatibility aliases for older extensions.
DATASETS_FOLDER = str(DATASETS_DIR)
DATA_FOLDER = str(DATASETS_DIR)
CHARTS_FOLDER = str(CHARTS_DIR)
REPORTS_FOLDER = str(REPORTS_DIR)
MODELS_FOLDER = str(MODELS_DIR)
POWERBI_EXPORTS_FOLDER = str(POWERBI_EXPORTS_DIR)
