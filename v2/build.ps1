param([string]$OpenCvRoot='E:/opencv-cuda-4.13.0',[string]$CudaArchitectures='89')
$ErrorActionPreference='Stop'
& cmake -S $PSScriptRoot -B (Join-Path $PSScriptRoot 'build') -G 'Visual Studio 17 2022' -A x64 "-DOpenCV_DIR=$OpenCvRoot" "-DCMAKE_CUDA_ARCHITECTURES=$CudaArchitectures"
if ($LASTEXITCODE -ne 0) { throw 'V2 configuration failed; CUDA OpenCV is required.' }
& cmake --build (Join-Path $PSScriptRoot 'build') --config Release --parallel 4
if ($LASTEXITCODE -ne 0) { throw 'V2 build failed.' }
