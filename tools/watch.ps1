# Live view of training progress (read-only; closing this window does not stop training).
$Host.UI.RawUI.WindowTitle = 'RoboTaxi training monitor'
[Console]::OutputEncoding = [Text.Encoding]::UTF8
Set-Location D:\HKT
while ($true) {
    Clear-Host
    Write-Host "=== RoboTaxi training monitor  $(Get-Date -Format 'HH:mm:ss') ===" -ForegroundColor Cyan
    $raw = [IO.File]::ReadAllText('D:\HKT\train_fast.log')
    $lines = $raw -split "[`r`n]+" | Where-Object { $_ -match 'G\s+[0-9.]+\s' }
    if ($lines) {
        Write-Host "`n      Epoch    GPU_mem   box_loss   seg_loss   cls_loss    l1_loss   sem_loss  Instances       Size"
        Write-Host (($lines[-1] -replace '\x1b\[[0-9;]*[A-Za-z]', '').Trim()) -ForegroundColor Green
    }
    if ($raw -match 'epochs completed') { Write-Host "`nTRAINING DONE" -ForegroundColor Yellow }
    if ($raw -match 'Traceback') { Write-Host "`nERROR in train_fast.log" -ForegroundColor Red }
    if (Test-Path runs\fast\results.csv) {
        Write-Host "`nLoss theo epoch (results.csv):" -ForegroundColor Cyan
        Import-Csv runs\fast\results.csv | Select-Object -Last 6 | ForEach-Object {
            "  epoch {0,3}  box {1,7}  seg {2,7}  cls {3,7}" -f $_.epoch.Trim(), $_.'train/box_loss'.Trim(), $_.'train/seg_loss'.Trim(), $_.'train/cls_loss'.Trim()
        }
    }
    $os = Get-CimInstance Win32_OperatingSystem
    "`nRAM commit: {0:N1} / {1:N1} GB" -f (($os.TotalVirtualMemorySize - $os.FreeVirtualMemory) / 1MB), ($os.TotalVirtualMemorySize / 1MB)
    if (Test-Path submissions\overnight.log) {
        Write-Host "`nXuat bai (submissions\overnight.log):" -ForegroundColor Cyan
        Get-Content submissions\overnight.log -Tail 4
    }
    Write-Host "`nSubmissions:" -ForegroundColor Cyan
    Get-ChildItem submissions\*.zip -ErrorAction SilentlyContinue | ForEach-Object { "  $($_.Name)  $([math]::Round($_.Length/1MB,1)) MB  $($_.LastWriteTime.ToString('HH:mm'))" }
    Start-Sleep 10
}
