# Install 2048 Net Trainer locally for the current Windows user (no admin rights needed).
param(
    [string]$SourceDir = "",
    [string]$InstallDir = "$env:LOCALAPPDATA\Programs\2048NetTrainer"
)

$ErrorActionPreference = "Stop"

if (-not $SourceDir) {
    $SourceDir = Join-Path (Split-Path -Parent $PSScriptRoot) "dist\2048NetTrainer"
}

if (-not (Test-Path (Join-Path $SourceDir "2048NetTrainer.exe"))) {
    throw "Build not found at $SourceDir. Run PyInstaller with packaging/nettrainer.spec first."
}

# Stop running instance if any so files can be updated cleanly
Get-Process -Name "2048NetTrainer" -ErrorAction SilentlyContinue | Stop-Process -Force
Start-Sleep -Milliseconds 300

if (Test-Path $InstallDir) {
    Remove-Item -Path $InstallDir -Recurse -Force
}
New-Item -ItemType Directory -Path $InstallDir -Force | Out-Null
Copy-Item -Path (Join-Path $SourceDir "*") -Destination $InstallDir -Recurse -Force

$exePath = Join-Path $InstallDir "2048NetTrainer.exe"
$iconPath = Join-Path $InstallDir "_internal\nettrainer\gui\assets\nettrainer.ico"
if (-not (Test-Path $iconPath)) {
    $iconPath = $exePath
}

# Create Start Menu shortcut
$startMenuDir = Join-Path $env:APPDATA "Microsoft\Windows\Start Menu\Programs"
$shortcutPath = Join-Path $startMenuDir "2048 Net Trainer.lnk"
$wsh = New-Object -ComObject WScript.Shell
$lnk = $wsh.CreateShortcut($shortcutPath)
$lnk.TargetPath = $exePath
$lnk.WorkingDirectory = $InstallDir
$lnk.IconLocation = "$iconPath,0"
$lnk.Description = "2048 Net Trainer - Neural Network Imitation Learning"
$lnk.Save()

# Write uninstall script
$uninstallScript = Join-Path $InstallDir "uninstall.ps1"
@"
`$ErrorActionPreference = 'SilentlyContinue'
Get-Process -Name '2048NetTrainer' | Stop-Process -Force
Start-Sleep -Milliseconds 300
Remove-Item -Path '$shortcutPath' -Force
Remove-Item -Path 'HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall\2048NetTrainer' -Recurse -Force
Remove-Item -Path '$InstallDir' -Recurse -Force
"@ | Set-Content -Path $uninstallScript -Encoding UTF8

# Measure installed size in KB
$bytes = (Get-ChildItem -Path $InstallDir -Recurse -File | Measure-Object -Property Length -Sum).Sum
$sizeKB = [math]::Round($bytes / 1KB)
$sizeMB = [math]::Round($bytes / 1MB, 1)

# Register in HKCU Uninstall (Windows Installed Apps)
$regPath = "HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall\2048NetTrainer"
New-Item -Path $regPath -Force | Out-Null
Set-ItemProperty -Path $regPath -Name "DisplayName" -Value "2048 Net Trainer"
Set-ItemProperty -Path $regPath -Name "DisplayVersion" -Value "0.2.0"
Set-ItemProperty -Path $regPath -Name "Publisher" -Value "TEMKENG"
Set-ItemProperty -Path $regPath -Name "DisplayIcon" -Value "$iconPath,0"
Set-ItemProperty -Path $regPath -Name "InstallLocation" -Value $InstallDir
Set-ItemProperty -Path $regPath -Name "EstimatedSize" -Value $sizeKB -Type DWord
Set-ItemProperty -Path $regPath -Name "NoModify" -Value 1 -Type DWord
Set-ItemProperty -Path $regPath -Name "NoRepair" -Value 1 -Type DWord
Set-ItemProperty -Path $regPath -Name "UninstallString" -Value "powershell.exe -NoProfile -ExecutionPolicy Bypass -File `"$uninstallScript`""

Write-Host "Installed 2048 Net Trainer to: $InstallDir"
Write-Host "Start Menu shortcut: $shortcutPath"
Write-Host "Installed size: $sizeMB MB ($bytes bytes)"
