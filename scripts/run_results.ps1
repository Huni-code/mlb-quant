$ErrorActionPreference = "Stop"
$baseDir = "C:\Users\aa\cs212\mlb_quant"
$env:PYTHONPATH = $baseDir
Set-Location $baseDir

$logDate = Get-Date -Format "yyyyMMdd_HHmm"
$logFile = "$baseDir\logs\results_$logDate.log"

"[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] Auto Results Update START" | Tee-Object -FilePath $logFile

try {
    & "$baseDir\.venv\Scripts\python.exe" -m pipeline.auto_results 2>&1 |
        Tee-Object -FilePath $logFile -Append
    "[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] Auto Results DONE" | Tee-Object -FilePath $logFile -Append
} catch {
    "[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] Auto Results ERROR: $_" | Tee-Object -FilePath $logFile -Append
    exit 1
}
