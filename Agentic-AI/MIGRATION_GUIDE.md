# Move from the old project to this build

1. Keep a backup of the old `Agentic-AI` folder.
2. Use this folder as the new main project. Do not mix old root files into it.
3. Copy only your real datasets into `datasets/`.
4. Copy your local `.env` only after replacing the exposed Gemini key with a new one.
5. Do not copy the old `business_analysis_tools.py`, duplicate `core/`, `agents/`, `managers/`, generated charts, reports or `__pycache__` folders.
6. Run `Install_Requirements_Windows.bat` once, then `Start_Agentic_AI.bat`.
7. Test in this order:

```text
status
list datasets
load your_file.csv
understand this dataset
discover problems
create professional graphs
create report
create Power BI package
```

The new project keeps one official architecture, so replacing individual files inside the old mixed architecture is not recommended.
