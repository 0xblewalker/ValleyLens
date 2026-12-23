@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    py -3.11 -m venv .venv || python -m venv .venv || goto fail
)
if not exist ".venv\ready-v1" (
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt || goto fail
    echo ok > ".venv\ready-v1"
)
".venv\Scripts\python.exe" app.py "%~1" || goto fail
exit /b 0
:fail
echo Install Python 3.11 x64 with Tcl/Tk, then run start.cmd again.
pause
exit /b 1
