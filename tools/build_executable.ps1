<#
Build and check a portable MTF Tool release in a new output folder.

Author: Sam Fincham
Created: 2026-06-17
Last Modified: 2026-12-10
#>

$ErrorActionPreference = "Stop"

$RepoRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot "..")).Path
$EnvironmentRoot = Join-Path $RepoRoot "environments\codex-psyros_mtf_tool"
$PythonPath = Join-Path $EnvironmentRoot "python.exe"
if (-not (Test-Path -LiteralPath $PythonPath)) {
    throw "Create the project environment from environments\environment.yml first: $EnvironmentRoot"
}

$PreviousPath = $env:PATH
$BuildExitCode = 1
Push-Location $RepoRoot
try {
    # Expose this environment's native dependencies to PyInstaller's DLL scan.
    $env:PATH = (Join-Path $EnvironmentRoot "Library\bin") + ";" + $PreviousPath
    & $PythonPath -I (Join-Path $PSScriptRoot "build_release.py")
    $BuildExitCode = $LASTEXITCODE
}
finally {
    $env:PATH = $PreviousPath
    Pop-Location
}
exit $BuildExitCode
