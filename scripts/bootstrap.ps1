param(
    [string]$VenvPath = ".venv"
)

$ErrorActionPreference = "Stop"
$projectRoot = Split-Path -Parent $PSScriptRoot
$versionCheck = "import sys; sys.exit(0 if sys.version_info[:2] == (3, 11) else 1)"

Push-Location -LiteralPath $projectRoot
try {
    $venvPath = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($VenvPath)
    $venvPython = Join-Path $venvPath "Scripts/python.exe"

    if (-not (Test-Path -LiteralPath $venvPython -PathType Leaf)) {
        & python -c $versionCheck
        if ($LASTEXITCODE -ne 0) {
            throw "Use Python 3.11 on PATH to create the virtual environment."
        }
        & python -m venv $venvPath
        if ($LASTEXITCODE -ne 0) {
            throw "Could not create the virtual environment."
        }
    }

    & $venvPython -c $versionCheck
    if ($LASTEXITCODE -ne 0) {
        throw "The virtual environment must use Python 3.11. Choose a fresh path with -VenvPath."
    }

    & $venvPython -m pip install --disable-pip-version-check -r requirements.txt
    if ($LASTEXITCODE -ne 0) {
        throw "Could not install the pinned dependencies."
    }

    & $venvPython -m pip install --disable-pip-version-check --no-build-isolation --no-deps --editable .
    if ($LASTEXITCODE -ne 0) {
        throw "Could not install HemoTrace."
    }

    & $venvPython -m pip check
    if ($LASTEXITCODE -ne 0) {
        throw "Installed packages failed pip check."
    }

    Write-Host "HemoTrace is ready. Python executable: $venvPython"
}
finally {
    Pop-Location
}
