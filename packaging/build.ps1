$ErrorActionPreference = "Stop"
$root = Split-Path $PSScriptRoot -Parent
Set-Location $root
& "$root\.venv\Scripts\python.exe" -m PyInstaller --noconfirm --clean `
  "$root\packaging\facesort.spec" --distpath "$root\dist" --workpath "$root\build"
if ($LASTEXITCODE -ne 0) { throw "PyInstaller failed" }
Write-Host "built: $root\dist\FaceSort\FaceSort.exe, $root\dist\FaceSort\facesort-cli.exe"
