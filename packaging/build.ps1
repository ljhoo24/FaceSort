$ErrorActionPreference = "Stop"
$root = Split-Path $PSScriptRoot -Parent
Set-Location $root
& "$root\.venv\Scripts\python.exe" -m PyInstaller --noconfirm --clean `
  --name facesort --console `
  --paths "$root\src" `
  --collect-all onnxruntime `
  --collect-all av `
  --collect-submodules sklearn `
  --distpath "$root\dist" --workpath "$root\build" --specpath "$root\build" `
  "$root\packaging\entry.py"
if ($LASTEXITCODE -ne 0) { throw "PyInstaller failed" }
Write-Host "built: $root\dist\facesort\facesort.exe"
