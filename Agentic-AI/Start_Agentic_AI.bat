@echo off
setlocal
title Agentic-AI
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
  echo Agentic-AI has not been set up yet.
  echo.
  echo Double-click Setup_Agentic_AI.bat first.
  echo.
  pause
  exit /b 1
)

echo Starting Agentic-AI...
echo.
".venv\Scripts\python.exe" app.py

echo.
pause
