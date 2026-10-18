# Run scripts/acceptance.py against a throwaway server on a COPY of the real database.
#   powershell -File scripts/run_acceptance_engine.ps1 -Name v10 -Adapter ./models/sarvam_agri_v10 -Format v10 -Port 8097
# Writes test_runs/<Name>_acceptance.txt / .json and <Name>_acceptance_server.log.
param([string]$Name, [string]$Adapter, [string]$Format, [int]$Port = 8097)
$ErrorActionPreference = "Stop"
$root = "D:\Zaids Work\Gage"
$tmp = New-Item -ItemType Directory -Force -Path (Join-Path $env:TEMP "gage_acc_$Name_$(Get-Random)")
Copy-Item "$root\storage\observations.db" "$($tmp.FullName)\observations.db"
$env:DATABASE_URL = "sqlite:///$($tmp.FullName -replace '\\','/')/observations.db"
$env:LLM_PROVIDER = "sarvam_finetuned"
$env:SARVAM_ADAPTER_PATH = $Adapter
$env:SARVAM_PROMPT_FORMAT = $Format
$env:PYTHONIOENCODING = "utf-8"
$py = "C:\Users\MOHAMMED ZAID\AppData\Local\Python\pythoncore-3.14-64\python.exe"
$log = "$root\test_runs\$($Name)_acceptance_server.log"
$srv = Start-Process -FilePath $py -ArgumentList "-m","uvicorn","backend.main:app","--host","127.0.0.1","--port","$Port" `
    -WorkingDirectory $root -RedirectStandardOutput $log -RedirectStandardError "$log.err" -PassThru -WindowStyle Hidden
try {
    for ($i = 0; $i -lt 180; $i++) { try { Invoke-WebRequest -UseBasicParsing "http://127.0.0.1:$Port/" -TimeoutSec 2 | Out-Null; break } catch { Start-Sleep 1 } }
    Set-Location $root
    # cmd does the redirect so the file keeps Python's UTF-8 (PowerShell's *> writes UTF-16).
    cmd /c "`"$py`" scripts/acceptance.py --base http://127.0.0.1:$Port --provider sarvam_finetuned --out test_runs/$($Name)_acceptance.json > test_runs\$($Name)_acceptance.txt 2>&1"
    "acceptance exit $LASTEXITCODE"
} finally {
    taskkill /T /F /PID $srv.Id | Out-Null
    Start-Sleep 2
}
