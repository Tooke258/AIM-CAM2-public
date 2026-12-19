param(
    [string]$InputVideo=(Join-Path $PSScriptRoot 'assets\arcs.mp4'),
    [string]$OutputDir=(Join-Path $PSScriptRoot 'results\manual'),
    [string]$Calibration,
    [string]$TimestampCsv,
    [string]$TimingProfile,
    [string]$KinematicsProfile=(Join-Path $PSScriptRoot 'configs\kinematics-placeholder-800x600.json'),
    [switch]$PixelOnly,
    [ValidateSet('slow','adaptive')][string]$RadiusDynamics='slow',
    [double[]]$Seed,
    [switch]$NoVideo,
    [string]$OpenCvRoot='E:\opencv-cuda-4.13.0'
)
$ErrorActionPreference='Stop'
$tracker=Join-Path $PSScriptRoot 'bin\ball_tracker_v2.exe'
if (Test-Path -LiteralPath (Join-Path $PSScriptRoot 'build\Release\ball_tracker_v2.exe')) { $tracker=Join-Path $PSScriptRoot 'build\Release\ball_tracker_v2.exe' }
if (-not (Test-Path -LiteralPath $tracker)) { throw 'V2 executable not found. Run build.ps1.' }
$runtimeDirs=@(Get-ChildItem -LiteralPath $OpenCvRoot -Filter '*.dll' -Recurse | ForEach-Object DirectoryName | Sort-Object -Unique)
if ($runtimeDirs.Count -eq 0) { throw 'CUDA OpenCV runtime not found; set OpenCvRoot.' }
$trackerArgs=@('--input',$InputVideo,'--output',$OutputDir)
$trackerArgs+=@('--radius-dynamics',$RadiusDynamics)
if ($Calibration) { $trackerArgs+=@('--calibration',$Calibration) }
if ($TimestampCsv) { $trackerArgs+=@('--timestamps',$TimestampCsv) }
if ($TimingProfile) { $trackerArgs+=@('--timing-profile',$TimingProfile) }
if (-not $PixelOnly) { $trackerArgs+=@('--kinematics',$KinematicsProfile) }
if ($Seed) {
    if ($Seed.Count -ne 3) { throw 'Seed requires X,Y,R in the processing coordinate system.' }
    $trackerArgs+=@('--seed',[string]$Seed[0],[string]$Seed[1],[string]$Seed[2])
}
if ($NoVideo) { $trackerArgs+='--no-video' }
$trackerSavedPath=$env:PATH
try {
    $env:PATH=($runtimeDirs -join ';')+';'+$env:PATH
    & $tracker @trackerArgs
    if ($LASTEXITCODE -ne 0) { throw ('V2 tracker failed with exit '+$LASTEXITCODE) }
} finally { $env:PATH=$trackerSavedPath }
