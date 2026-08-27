@echo off
setlocal
title Agentic-AI Setup
cd /d "%~dp0"

echo ============================================================
echo Agentic-AI - Clean Windows Setup
echo ============================================================
echo.

where python >nul 2>&1
if errorlevel 1 (
  echo Python was not found using the command: python
  echo Make sure Python is installed and available in Windows.
  pause
  exit /b 1
)

python --version
if errorlevel 1 (
  echo Python could not start.
  pause
  exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
  echo.
  echo Creating isolated virtual environment...
  python -m venv .venv
  if errorlevel 1 (
    echo Could not create .venv
    pause
    exit /b 1
  )
)

set "PY=.venv\Scripts\python.exe"

echo.
echo Upgrading package tools...
"%PY%" -m pip install --upgrade pip setuptools wheel
if errorlevel 1 goto :fail

echo.
echo Installing Agentic-AI requirements into .venv...
"%PY%" -m pip install --no-cache-dir -r requirements.txt
if errorlevel 1 goto :fail

echo.
echo Verifying core packages...
"%PY%" -c "import pandas, numpy, pyarrow, matplotlib, sklearn; print('pandas', pandas.__version__); print('numpy', numpy.__version__); print('pyarrow', pyarrow.__version__); print('matplotlib', matplotlib.__version__); print('sklearn', sklearn.__version__)"
if errorlevel 1 goto :fail

echo.
echo Checking project Python files for null bytes and syntax errors...
"%PY%" Project_Self_Check.py
if errorlevel 1 goto :fail

echo.
echo ============================================================
echo SETUP COMPLETE

echo Now double-click Start_Agentic_AI.bat

echo ============================================================
pause
exit /b 0

:fail
echo.
echo ============================================================
echo SETUP FAILED - send the error shown above.
echo ============================================================
pause
exit /b 1
