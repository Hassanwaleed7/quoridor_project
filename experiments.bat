@echo off
cd /d "%~dp0"
where py >nul 2>nul && (set PY=py) || (set PY=python)
echo ==========================================================
echo   Running all experiments (E1 - E6)
echo   This can take a long time and OVERWRITES the files in results\
echo ==========================================================
echo.
choice /c YN /m "Continue"
if errorlevel 2 goto :eof
echo.
%PY% experiments.py
echo.
pause
