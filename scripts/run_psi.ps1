$ErrorActionPreference = "Stop"
$baseDir = "C:\Users\aa\cs212\mlb_quant"
$env:PYTHONPATH = $baseDir
Set-Location $baseDir

$logDate = Get-Date -Format "yyyyMMdd_HHmm"
$logFile = "$baseDir\logs\psi_$logDate.log"

"[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] PSI Monitor START" | Tee-Object -FilePath $logFile

try {
    & "$baseDir\.venv\Scripts\python.exe" -m mlops.psi_monitor 2>&1 |
        Tee-Object -FilePath $logFile -Append
    "[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] PSI Monitor DONE" | Tee-Object -FilePath $logFile -Append
} catch {
    "[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] PSI Monitor ERROR: $_" | Tee-Object -FilePath $logFile -Append
    exit 1
}
