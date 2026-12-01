param(
    [int]$Target = 750,
    [ValidateSet('olx', 'avtoelon', 'both')][string]$Source = 'olx'
)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$collectorPython = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $collectorPython)) {
    if (Get-Command uv -ErrorAction SilentlyContinue) {
        uv venv --python 3.12 .venv
    } else {
        py -3.12 -m venv .venv
    }
    if ($LASTEXITCODE -ne 0) { throw 'Could not create Python 3.12 environment.' }
}
if (Get-Command uv -ErrorAction SilentlyContinue) {
    uv pip install --python $collectorPython -r requirements.txt
} else {
    & $collectorPython -m pip install -r requirements.txt
}
if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed.' }
$collectorSources = if ($Source -eq 'both') { @('olx', 'avtoelon') } else { @($Source) }
& $collectorPython collector.py --target $Target --sources $collectorSources --max-pages 2500 --photos-per-listing 1
if ($LASTEXITCODE -ne 0) { throw 'Collection stopped with an error. See logs.' }
& $collectorPython review.py
