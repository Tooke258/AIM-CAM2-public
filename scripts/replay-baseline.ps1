param(
    [string]$Python='python',
    [Parameter(Mandatory=$true)][string]$ArtifactsRoot,
    [string]$OutputDir=''
)
$ErrorActionPreference='Stop'
$repoRoot=Split-Path -Parent $PSScriptRoot
if (-not $OutputDir) { $OutputDir=Join-Path $repoRoot ('results/baseline-'+(Get-Date -Format 'yyyyMMdd-HHmmss')) }
if (Test-Path -LiteralPath $OutputDir) { throw 'Replay output directory must not already exist.' }
& $Python (Join-Path $PSScriptRoot 'verify-artifacts.py') --artifacts-root $ArtifactsRoot
if ($LASTEXITCODE -ne 0) { throw 'Baseline input verification failed.' }
$sourceVideo=Join-Path $ArtifactsRoot 'cam2-motion-batch-20261118-2110/clip_5/source.mp4'
$coarsePath=Join-Path $ArtifactsRoot 'cam2-motion-batch-20261118-2110/clip_5/coarse/coarse.json'
$oldMeasures=Join-Path $ArtifactsRoot 'cam2-comparison-videos-20261118/clip5_measurements.json'
$modelPath=Join-Path $repoRoot 'v2/docs/data/cam2-trough-coverage-20261119/scale-model.provisional.json'
& $Python (Join-Path $repoRoot 'v2/tools/replay_trough_reference.py') --video $sourceVideo --coarse $coarsePath --old-measurements $oldMeasures --model $modelPath --output $OutputDir
if ($LASTEXITCODE -ne 0) { throw 'Baseline replay failed.' }
Write-Output ('Replay completed: '+$OutputDir)
