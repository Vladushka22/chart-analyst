@echo off
cd /d "%~dp0"
set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" (
  echo See README.md
  pause
  exit /b 1
)
"%PY%" -m streamlit run app.py --server.address 127.0.0.1 --server.headless false
if errorlevel 1 pause
