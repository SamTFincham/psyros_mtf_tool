@echo off
setlocal

for %%I in ("%~dp0..") do set "REPO_ROOT=%%~fI"
set "CONDA_ACTIVATE=%USERPROFILE%\anaconda3\Scripts\activate.bat"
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
call "%CONDA_ACTIVATE%" "%MTF_ENV%"
if errorlevel 1 (
    echo Failed to activate the MTF Tool Conda environment.
    pause
    exit /b 1
)

python app.py
if errorlevel 1 (
    echo.
    echo MTF Tool exited with an error.
    pause
)
