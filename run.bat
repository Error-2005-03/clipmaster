@echo off
cd /d "%~dp0"
if not exist .venv (echo Run setup.bat first. & pause & exit /b 1)
echo Starting CLIPMASTER at http://127.0.0.1:9000  (close this window to stop)
start "" http://127.0.0.1:9000
".venv\Scripts\python.exe" -m uvicorn app.main:app --host 127.0.0.1 --port 9000
pause
