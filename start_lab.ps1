$ErrorActionPreference='Stop'
Set-Location -LiteralPath $PSScriptRoot
if (!$env:LAB_PORT) { $env:LAB_PORT='8757' }
$env:PYTHONIOENCODING='utf-8'
python -u serve_lab.py
