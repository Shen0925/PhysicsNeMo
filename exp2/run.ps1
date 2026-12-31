param(
    [string]$Python = 'python',
    [ValidateSet('all','test','train','analyze','verify')][string]$Mode = 'verify'
)
$ErrorActionPreference = 'Stop'
$Entry = Join-Path (Split-Path -Parent $PSScriptRoot) 'run.py'
if ($Mode -eq 'verify') {
    & $Python -B $Entry check
} else {
    if ($Mode -eq 'test') { $Mode = 'smoke' }
    & $Python -B $Entry $Mode 2
}
if ($LASTEXITCODE -ne 0) { throw "Experiment failed (exit code $LASTEXITCODE)" }
