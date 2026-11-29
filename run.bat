@echo off
setlocal enabledelayedexpansion
title Xiangqi Hint (Tian Tian Xiangqi)

rem Move to the parent folder so "python -m xiangqi_hint.app" can find the package.
cd /d "%~dp0.."

set "PYEXE="
set "PYTHONIOENCODING=utf-8"
set "PYTHONUTF8=1"

rem ---- 1) DSH bundled runtime (has numpy + Pillow + tkinter) ----
if exist "%USERPROFILE%\.dsh\dsh-runtimes\dsh-primary-runtime\dependencies\python\python.exe" (
    set "PYEXE=%USERPROFILE%\.dsh\dsh-runtimes\dsh-primary-runtime\dependencies\python\python.exe"
    goto :run
)

rem ---- 2) system python / py launcher, but it must have numpy and Pillow ----
for %%C in (python py) do (
    if not defined PYEXE (
        %%C -c "import numpy,PIL,tkinter" >nul 2>nul && set "PYEXE=%%C"
    )
)
if not defined PYEXE (
    echo.
    echo [ERROR] No usable Python found ^(need numpy + Pillow + tkinter^).
    echo Install Python 3.10+ and run:  pip install numpy pillow
    echo.
    pause
    exit /b 1
)

:run
echo Using interpreter: %PYEXE%
"%PYEXE%" -m xiangqi_hint.app
if errorlevel 1 pause
endlocal
