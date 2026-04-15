$ErrorActionPreference = "Stop"
$baseDir = "C:\Users\aa\cs212\mlb_quant"
$env:PYTHONPATH = $baseDir
Set-Location $baseDir

$logDate  = Get-Date -Format "yyyyMMdd_HHmm"
$logFile  = "$baseDir\logs\daily_$logDate.log"

"[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] MLB Quant Daily Pipeline START" | Tee-Object -FilePath $logFile

try {
    & "$baseDir\.venv\Scripts\python.exe" -m pipeline.daily_pipeline 2>&1 |
        Tee-Object -FilePath $logFile -Append
    "[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] Pipeline DONE" | Tee-Object -FilePath $logFile -Append
} catch {
    "[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] Pipeline ERROR: $_" | Tee-Object -FilePath $logFile -Append
    exit 1
}
