@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "OPENBLAS_NUM_THREADS=1"
set "OMP_NUM_THREADS=5"
set "PY=python"
if exist "code\.venv\Scripts\python.exe" (
    set "PY=code\.venv\Scripts\python.exe"
) else if exist "..\pyvista-env\Scripts\python.exe" (
    set "PY=..\pyvista-env\Scripts\python.exe"
    set "PYTHONPATH=%CD%\build_lib;%CD%\deps;%PYTHONPATH%"
)
"%PY%" -B code\pipeline.py %*
exit /b %errorlevel%
