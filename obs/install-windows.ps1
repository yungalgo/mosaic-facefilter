<#
.SYNOPSIS
    Install the Mosaic Camera native OBS Studio plugin into C:\ProgramData\obs-studio\plugins\mosaic-camera\.
.DESCRIPTION
    Works both from a downloaded release zip (where mosaic-camera\ sits next to this script) and
    from a local build (obs\build\stage\mosaic-camera\). Requires no edits to Program Files.
.EXAMPLE
    .\install-windows.ps1
#>
param(
    [string]$SourceDir = "",
    [string]$TargetDir = "C:\ProgramData\obs-studio\plugins\mosaic-camera"
)

$ErrorActionPreference = "Stop"

if (-not $SourceDir) {
    $candidates = @(
        (Join-Path $PSScriptRoot "mosaic-camera"),
        (Join-Path $PSScriptRoot "build\stage\mosaic-camera"),
        $PSScriptRoot
    )
    foreach ($c in $candidates) {
        if (Test-Path (Join-Path $c "bin\64bit\mosaic-camera.dll")) {
            $SourceDir = $c
            break
        }
    }
}

$dllPath = Join-Path $SourceDir "bin\64bit\mosaic-camera.dll"
if (-not $SourceDir -or -not (Test-Path $dllPath)) {
    throw "Could not find bin\64bit\mosaic-camera.dll. Run obs\build-obs-dll.ps1 or extract mosaic-camera-obs-win64.zip first."
}

$obsProc = Get-Process -Name "obs64" -ErrorAction SilentlyContinue
if ($obsProc) {
    Write-Warning "OBS Studio (obs64.exe) is currently running. Close OBS first if replacing an older version fails."
}

New-Item -ItemType Directory -Force -Path $TargetDir | Out-Null
Copy-Item -Recurse -Force (Join-Path $SourceDir "bin") $TargetDir
Copy-Item -Recurse -Force (Join-Path $SourceDir "data") $TargetDir
if (Test-Path (Join-Path $SourceDir "LICENSE.txt")) {
    Copy-Item -Force (Join-Path $SourceDir "LICENSE.txt") $TargetDir
}

Write-Host "Installed Mosaic Camera OBS plugin -> $TargetDir"
Write-Host "Restart OBS Studio, click '+' under Sources, and add 'Mosaic Camera'."
