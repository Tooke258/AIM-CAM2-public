param(
    [Parameter(Mandatory=$true)][string]$Python,
    [Parameter(Mandatory=$true)][string]$ArtifactsRoot,
    [Parameter(Mandatory=$true)][string]$Output,
    [string]$Dataset,
    [ValidateSet('development','held-out-candidate','diagnostic')][string]$Role = 'development',
    [switch]$NoVideo
)

$ErrorActionPreference = 'Stop'
$replayRoot = (Resolve-Path -LiteralPath $ArtifactsRoot).Path
if (-not $Dataset) {
    $Dataset = Join-Path $replayRoot 'cam2-glint-priority-20261201/v2-live-board'
}
$replayDataset = (Resolve-Path -LiteralPath $Dataset).Path
$replayScript = Join-Path (Split-Path -Parent $PSScriptRoot) 'v2/tools/run_tracking_replay.py'
$replayBaseline = Join-Path $replayRoot 'cam2-usb-output-20261126/staging/dist/aim_glint_30_v0.5.1.zip'
$replayModel = Join-Path $replayRoot 'yolo26-steelball-20261118/export-one2many/export.onnx'
$replayDependencies = Join-Path $replayRoot 'yolo-steel3mm-20261112/cam2-mirror-deps'
foreach ($replayPath in @($replayScript, $replayBaseline, $replayModel, $replayDependencies)) {
    if (-not (Test-Path -LiteralPath $replayPath)) { throw "Missing existing dependency: $replayPath" }
}
$replayArgs = @($replayScript, '--dataset', $replayDataset, '--baseline-zip', $replayBaseline,
    '--model', $replayModel, '--dependency-dir', $replayDependencies, '--role', $Role, '--output', $Output)
if ($NoVideo) { $replayArgs += '--no-video' }
& $Python @replayArgs
exit $LASTEXITCODE
