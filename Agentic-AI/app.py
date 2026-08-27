"""Simple Windows-friendly console interface with startup self-checks."""
from __future__ import annotations

from pathlib import Path


def _repair_project_source_files() -> list[str]:
    """Remove accidental NUL bytes from project Python files before imports."""
    root = Path(__file__).resolve().parent
    repaired: list[str] = []
    for path in root.rglob("*.py"):
        try:
            raw = path.read_bytes()
            if b"\x00" in raw:
                path.write_bytes(raw.replace(b"\x00", b""))
                repaired.append(str(path.relative_to(root)))
        except Exception:
            # Never block startup because one file could not be inspected.
            pass
    return repaired


_REPAIRED_FILES = _repair_project_source_files()

from agent import Agent
from config import APP_NAME, APP_VERSION


def print_header() -> None:
    print("=" * 68)
    print(f"{APP_NAME} v{APP_VERSION} — Real-World Tabular Data Assistant")
    print("=" * 68)
    if _REPAIRED_FILES:
        print("Startup repaired NUL bytes in: " + ", ".join(_REPAIRED_FILES))
    print("Try: list datasets | load sales.csv | analyze this dataset | create report")
    print("Supported: CSV, Excel, Parquet, JSON")
    print("Also: discover problems | create graphs | create Power BI package")
    print("Type status, help, or exit.\n")


def print_status(agent: Agent) -> None:
    status = agent.status(); tools = status["tools"]
    available = [name for name, info in tools.get("tools", {}).items() if info.get("available")]
    failed = {name: value for name, value in tools.get("load_results", {}).items() if value.get("status") != "success"}
    dataset = status.get("dataset", {})
    available_data = status.get("available_datasets", {})
    files = available_data.get("files", []) if isinstance(available_data, dict) else []

    print("\nSystem Status\n" + "-" * 44)
    print(f"Gemini client ready: {status.get('gemini_client_ready')}")
    print(f"Gemini verified by a request: {status.get('gemini_verified_by_request')}")
    print(f"Model: {status.get('model_name')}")
    if status.get("gemini_error"):
        print(f"Gemini note: {status.get('gemini_error')}")
    print(f"Tools: {', '.join(available)}")
    if failed:
        print("Failed tools:")
        for name, result in failed.items():
            print(f"- {name}: {result.get('message')}")

    if dataset.get("status") == "success":
        print(f"Active dataset: {dataset.get('file')}")
        print(f"Rows: {dataset.get('rows'):,} | Columns: {dataset.get('columns'):,}")
    else:
        print("Active dataset: none loaded yet.")
        print(f"Available dataset files: {len(files)}")
        for item in files[:8]:
            print(f"  - {item.get('name')} ({item.get('type')}, {item.get('size_mb')} MB)")
        if files:
            print(f"Load one with: load {files[0].get('name')}")
        else:
            print("Put a CSV, XLSX, XLS, Parquet, or JSON file inside the datasets folder.")
    print("-" * 44 + "\n")


def print_help() -> None:
    print("""
Core commands:
  list datasets
  load my_file.csv
  load my_file.parquet
  inspect workbook.xlsx sheets
  understand this dataset
  audit data quality
  discover problems
  analyze this dataset
  create professional graphs
  create HTML PDF and Word report
  create Power BI package
  train model target churn
  SELECT * FROM data LIMIT 10
  remember customer_id is identifier
  apply safe cleaning
  undo

Automatic analysis does not silently clean data and does not claim causality.
""")


def main() -> None:
    print_header()
    try:
        agent = Agent()
    except Exception as error:
        print(f"Could not start Agentic-AI: {type(error).__name__}: {error}")
        return
    print_status(agent)
    while True:
        try:
            message = input("You: ").strip()
            if not message:
                continue
            if message.casefold() in {"exit", "quit", "close"}:
                print("Agentic-AI closed safely."); break
            if message.casefold() in {"status", "system status"}:
                print_status(agent); continue
            if message.casefold() in {"help", "commands"}:
                print_help(); continue
            print("\nAgentic-AI:\n" + agent.chat(message) + "\n")
        except KeyboardInterrupt:
            print("\nAgentic-AI closed safely."); break
        except Exception as error:
            print(f"\nUnexpected app error: {type(error).__name__}: {error}\n")


if __name__ == "__main__":
    main()
