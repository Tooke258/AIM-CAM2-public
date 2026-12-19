param(
    [string]$InputVideo=(Join-Path $PSScriptRoot 'assets\sphere-diagonal\off_axis_height.mp4'),
    [string]$Profile=(Join-Path $PSScriptRoot 'assets\sphere-diagonal\off_axis_height-profile.json'),
    [string]$OutputDir=(Join-Path $PSScriptRoot 'results\sphere'),
    [string]$Calibration,
    [string]$TimestampCsv,
    [string]$TimingProfile,
    [switch]$NoVideo,
    [switch]$Diagnostics,
    [string]$OpenCvRoot='E:\opencv-cuda-4.13.0'
)
$ErrorActionPreference='Stop'
$tracker=Join-Path $PSScriptRoot 'build\Release\ball_tracker_sphere.exe'
if (-not (Test-Path -LiteralPath $tracker)) { $tracker=Join-Path $PSScriptRoot 'bin\ball_tracker_sphere.exe' }
if (-not (Test-Path -LiteralPath $tracker)) { throw 'Build the experimental sphere target first.' }
$runtimeDirs=@(Get-ChildItem -LiteralPath $OpenCvRoot -Filter '*.dll' -Recurse | ForEach-Object DirectoryName | Sort-Object -Unique)
if ($runtimeDirs.Count -eq 0) { throw 'CUDA OpenCV runtime unavailable; set OpenCvRoot.' }
$arguments=@('--input',$InputVideo,'--profile',$Profile,'--output',$OutputDir)
if ($Calibration) { $arguments+=@('--calibration',$Calibration) }
if ($TimestampCsv) { $arguments+=@('--timestamps',$TimestampCsv) }
if ($TimingProfile) { $arguments+=@('--timing-profile',$TimingProfile) }
if ($NoVideo) { $arguments+='--no-video' }
if ($Diagnostics) { $arguments+='--diagnostics' }
$savedTrackerPath=$env:PATH
try {
    $env:PATH=($runtimeDirs -join ';')+';'+$env:PATH
    & $tracker @arguments
    if ($LASTEXITCODE -ne 0) { throw ('Sphere tracker failed: '+$LASTEXITCODE) }
} finally { $env:PATH=$savedTrackerPath }
