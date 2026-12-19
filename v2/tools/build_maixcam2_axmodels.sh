#!/usr/bin/env bash
# Build the original and hard-negative exports for both CAM2 ISP modes.
set -euo pipefail

if (( $# != 3 )); then
    printf 'Usage: %s BASELINE_EXPORT HARDNEG_EXPORT NEW_OUTPUT_DIR\n' "$0" >&2
    exit 2
fi

image=${PULSAR2_IMAGE:-pulsar2:6.0}
baseline=$(cd -- "$1" && pwd -P)
hardneg=$(cd -- "$2" && pwd -P)

for src in "$baseline" "$hardneg"; do
    for file in export.onnx steel_ball.mud datasets/train.tar \
        config/steel_ball.npu.json config/steel_ball.vnpu.json; do
        if [[ ! -s $src/$file ]]; then
            printf 'Missing or empty: %s\n' "$src/$file" >&2
            exit 1
        fi
    done
done

docker image inspect --format '{{.Id}}' "$image" >/dev/null
mkdir -- "$3"
out=$(cd -- "$3" && pwd -P)
docker image inspect --format '{{.Id}}' "$image" > "$out/compiler-image.txt"
failed=0

for variant in baseline hardneg; do
    src=${!variant}
    dest=$out/$variant
    mkdir -p -- "$dest/config" "$dest/datasets"
    cp -- "$src/export.onnx" "$src/steel_ball.mud" "$dest/"
    cp -- "$src"/config/steel_ball.{npu,vnpu}.json "$dest/config/"
    cp -- "$src/datasets/train.tar" "$dest/datasets/"
    for mode in npu vnpu; do
        printf '\nBuilding %s/%s\n' "$variant" "$mode"
        if docker run --rm --network none --env OMP_NUM_THREADS=4 \
            --mount "type=bind,source=$dest,target=/data" --workdir /data \
            --entrypoint pulsar2 "$image" build --target_hardware AX620E \
            --input export.onnx --output_dir "$mode" \
            --config "config/steel_ball.$mode.json" 2>&1 | tee "$dest/$mode.log" &&
            [[ -s $dest/$mode/compiled.axmodel ]]; then
            cp -- "$dest/$mode/compiled.axmodel" "$dest/steel_ball_$mode.axmodel"
        else
            printf 'Build failed: %s/%s (see %s/%s.log)\n' "$variant" "$mode" "$dest" "$mode" >&2
            failed=1
        fi
    done
    if [[ -s $dest/steel_ball_npu.axmodel && -s $dest/steel_ball_vnpu.axmodel ]]; then
        (cd -- "$dest" && sha256sum steel_ball.mud steel_ball_{npu,vnpu}.axmodel > SHA256SUMS)
    fi
done

exit "$failed"
