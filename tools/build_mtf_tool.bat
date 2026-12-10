@echo off
setlocal

for %%I in ("%~dp0..") do set "REPO_ROOT=%%~fI"
set "MTF_ENV=%REPO_ROOT%\environments\codex-psyros_mtf_tool"

if not exist "%MTF_ENV%\python.exe" (
    echo Could not find the MTF Tool Conda environment at:
    echo   %MTF_ENV%
    echo.
    echo Create it from the repository root with:
    echo   conda env create --prefix ".\environments\codex-psyros_mtf_tool" --file ".\environments\environment.yml"
    pause
    exit /b 1
)

cd /d "%REPO_ROOT%"
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0build_executable.ps1"
if errorlevel 1 (
    echo.
    echo MTF Tool build failed.
    pause
    exit /b 1
)

echo.
echo MTF Tool build complete.
pause
