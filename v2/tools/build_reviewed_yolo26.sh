#!/usr/bin/env bash
# Full-NPU candidate only. AIISP must be disabled during the isolated board test.
set -euo pipefail
[[ $# == 2 ]] || { echo 'Usage: build_reviewed_yolo26.sh EXPORT_DIR NEW_OUTPUT_DIR' >&2; exit 2; }
src=$(cd -- "$1" && pwd -P)
out=$2
[[ ! -e $out ]] || { echo 'Refusing existing output' >&2; exit 2; }
image=pulsar2:6.0-lite
docker image inspect "$image" >/dev/null
work=$(mktemp -d /root/maix-ax620e/reviewed.XXXXXXXX)
cp -a "$src/." "$work/"
docker image inspect --format '{{.Id}}' "$image" > "$work/compiler-image.txt"
echo "BUILD_DIRECTORY=$work"
docker run --rm --network none --env OMP_NUM_THREADS=4 \
 --mount "type=bind,source=$work,target=/data" --workdir /data \
 --entrypoint pulsar2 "$image" build --target_hardware AX620E \
 --input export.onnx --output_dir npu --config config/steel_ball.npu.json \
 > "$work/npu.log" 2>&1
test -s "$work/npu/compiled.axmodel"
cp "$work/npu/compiled.axmodel" "$work/steel_ball_npu.axmodel"
(cd "$work" && sha256sum steel_ball_npu.axmodel export.onnx datasets/train.tar > SHA256SUMS)
mkdir -p -- "$out"
cp "$work"/{steel_ball_npu.axmodel,SHA256SUMS,npu.log,compiler-image.txt,export-status.json} "$out/"
echo "BUILT_NPU2=$work"
