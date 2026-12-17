@echo off
setlocal
cd /d "%~dp0"

if exist ".venv\Scripts\python.exe" (
    set "CV_ENGINE_PYTHON=.venv\Scripts\python.exe"
) else if exist ".qa\venv\Scripts\python.exe" (
    set "CV_ENGINE_PYTHON=.qa\venv\Scripts\python.exe"
) else (
    set "CV_ENGINE_PYTHON=python"
)

"%CV_ENGINE_PYTHON%" -X utf8 -m cv_engine --ui %*
set "CV_ENGINE_EXIT_CODE=%ERRORLEVEL%"
if not "%CV_ENGINE_EXIT_CODE%"=="0" (
    echo.
    echo CV Engine exited with error code %CV_ENGINE_EXIT_CODE%.
    echo Check the message above and the installation steps in README.md.
    pause
)
exit /b %CV_ENGINE_EXIT_CODE%
