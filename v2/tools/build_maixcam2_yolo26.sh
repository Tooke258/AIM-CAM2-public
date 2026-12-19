#!/usr/bin/env bash
# Run in native Linux/WSL2; keep compiler scratch files on the Linux filesystem.
set -euo pipefail
[[ $# == 2 ]] || { echo 'Usage: build_maixcam2_yolo26.sh EXPORT_DIR NEW_OUTPUT_DIR' >&2; exit 2; }
src=$(cd -- "$1" && pwd -P)
out=$2
[[ ! -e $out ]] || { echo 'Output directory already exists' >&2; exit 2; }
image=${PULSAR2_IMAGE:-pulsar2:6.0-lite}
docker image inspect "$image" >/dev/null
for f in export.onnx steel_ball.mud datasets/train.tar config/steel_ball.npu.json config/steel_ball.vnpu.json; do
    [[ -s $src/$f ]] || { echo "Missing: $f" >&2; exit 1; }
done
work=$(mktemp -d /root/maix-ax620e/yolo26.XXXXXXXX)
cp -a "$src/." "$work/"
docker image inspect --format '{{.Id}}' "$image" > "$work/compiler-image.txt"
for mode in vnpu npu; do
    docker run --rm --network none --env OMP_NUM_THREADS=4 \
        --mount "type=bind,source=$work,target=/data" --workdir /data \
        --entrypoint pulsar2 "$image" build --target_hardware AX620E \
        --input export.onnx --output_dir "$mode" --config "config/steel_ball.$mode.json" \
        > "$work/$mode.log" 2>&1
    test -s "$work/$mode/compiled.axmodel"
    cp "$work/$mode/compiled.axmodel" "$work/steel_ball_$mode.axmodel"
    echo "BUILT $mode $work"
done
(cd "$work" && sha256sum steel_ball.mud steel_ball_{npu,vnpu}.axmodel > SHA256SUMS)
mkdir -p -- "$out"
cp "$work"/{steel_ball.mud,steel_ball_npu.axmodel,steel_ball_vnpu.axmodel,SHA256SUMS,npu.log,vnpu.log,compiler-image.txt} "$out/"
(cd "$out" && sha256sum -c SHA256SUMS)
echo "Linux build directory: $work"
