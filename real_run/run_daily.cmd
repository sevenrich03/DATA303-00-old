@echo off
setlocal
set "vae_steps_python=%~dp0..\synthetic_run\.venv\Scripts\python.exe"
if not exist "%vae_steps_python%" (
    echo Project Python environment was not found.
    exit /b 1
)
set "PYTHONUTF8=1"
"%vae_steps_python%" "%~dp0run_daily.py" %*
exit /b %ERRORLEVEL%
