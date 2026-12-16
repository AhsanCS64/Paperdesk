@echo off
setlocal
cd /d "%~dp0"
set "PYTHONDONTWRITEBYTECODE=1"
if not exist ".venv\Scripts\python.exe" (
  echo Creating the Paperdesk environment with Python 3.13...
  py -3.13 -m venv .venv
  if errorlevel 1 goto problem
)
if not exist ".venv\paperdesk-ready" (
  echo Installing the Python packages. The first start takes a few minutes.
  ".venv\Scripts\python.exe" -m pip install -r requirements.txt
  if errorlevel 1 goto problem
  echo installed>".venv\paperdesk-ready"
)
".venv\Scripts\python.exe" -m streamlit run app.py --server.address 127.0.0.1 --server.headless false
if errorlevel 1 goto problem
exit /b 0
:problem
echo Check that Python 3.13 and the Windows Python launcher are installed.
echo See README.md for manual setup and troubleshooting.
pause
exit /b 1
