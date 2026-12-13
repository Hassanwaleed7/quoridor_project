@echo off
cd /d "%~dp0"
where py >nul 2>nul && (set PY=py) || (set PY=python)
echo Running the 41 unit tests...
echo.
%PY% -m unittest discover -s tests
echo.
pause
