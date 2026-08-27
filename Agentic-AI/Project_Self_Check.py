from __future__ import annotations

from pathlib import Path
import py_compile
import sys

ROOT = Path(__file__).resolve().parent
print(f"Project: {ROOT}")
repaired = []
failures = []
for path in ROOT.rglob("*.py"):
    if ".venv" in path.parts:
        continue
    raw = path.read_bytes()
    count = raw.count(b"\x00")
    if count:
        path.write_bytes(raw.replace(b"\x00", b""))
        repaired.append((str(path.relative_to(ROOT)), count))
    try:
        py_compile.compile(str(path), doraise=True)
    except Exception as error:
        failures.append((str(path.relative_to(ROOT)), str(error)))

print(f"Repaired project files: {len(repaired)}")
for name, count in repaired:
    print(f"  repaired {name}: removed {count} null byte(s)")
if failures:
    print("Syntax failures:")
    for name, error in failures:
        print(f"  {name}: {error}")
    raise SystemExit(1)

try:
    import pandas as pd
    import numpy as np
    import pyarrow as pa
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn import __version__ as sklearn_version
    print("Package imports: OK")
    print("pandas", pd.__version__)
    print("numpy", np.__version__)
    print("pyarrow", pa.__version__)
    print("matplotlib", matplotlib.__version__)
    print("sklearn", sklearn_version)
except Exception as error:
    print(f"Package import failure: {type(error).__name__}: {error}")
    raise SystemExit(2)

print("Self-check: PASS")
