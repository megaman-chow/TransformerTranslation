$ErrorActionPreference = 'Stop'

$projectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$python = Join-Path $projectRoot 'venv\Scripts\python.exe'
$launcher = Join-Path $projectRoot 'resume_translation_training.py'

if (-not (Test-Path -LiteralPath $python)) {
    throw "Training Python executable not found: $python"
}
if (-not (Test-Path -LiteralPath $launcher)) {
    throw "Training launcher not found: $launcher"
}

Set-Location -LiteralPath $projectRoot
& $python -u $launcher
exit $LASTEXITCODE
