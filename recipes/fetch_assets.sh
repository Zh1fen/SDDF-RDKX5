#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
scale=${1:-s}
case "$scale" in s|m|l|test-annotations) ;; *) echo "Usage: $0 [s|m|l|test-annotations]" >&2; exit 2 ;; esac

download() {
  local url=$1 output=$2 expected temporary
  expected=$(awk -v file="$output" '$2 == file {print $1}' recipes/assets.sha256)
  if [[ ! $expected =~ ^[a-f0-9]{64}$ ]]; then
    echo "Missing release checksum for $output" >&2
    return 1
  fi
  if [[ -f "$output" ]] && printf '%s  %s\n' "$expected" "$output" | sha256sum --check --status; then
    return
  fi
  mkdir -p "$(dirname "$output")"
  temporary=$(mktemp "$output.part.XXXXXX")
  if curl --fail --location --retry 3 --connect-timeout 15 --output "$temporary" "$url" &&
     printf '%s  %s\n' "$expected" "$temporary" | sha256sum --check --status; then
    mv -f -- "$temporary" "$output"
  else
    rm -f -- "$temporary"
    echo "Could not download and verify $output from $url" >&2
    return 1
  fi
}

dataset=https://www.modelscope.cn/datasets/yifengzhan/OVCOD-D/resolve/master
model=https://www.modelscope.cn/models/yifengzhan/SDDF/resolve/master
clip=https://www.modelscope.cn/models/openai-mirror/clip-vit-base-patch32/resolve/master
if [[ $scale == test-annotations ]]; then
  download "$dataset/annotations/test.json" downloads/ovcod/annotations/test.json
  exit
fi
for path in annotations/train.json annotations/test.json texts/generated_class_texts_id.json; do
  download "$dataset/$path" "downloads/ovcod/$path"
done
if [[ -z ${SDDF_CHECKPOINT:-} ]]; then
  download "$model/sddf-$scale.pth" "downloads/sddf-$scale.pth"
fi
for file in config.json merges.txt special_tokens_map.json tokenizer.json tokenizer_config.json vocab.json; do
  download "$clip/$file" "downloads/clip-tokenizer/$file"
done

sample_options=()
if [[ -n ${SDDF_IMAGES_ZIP:-} ]]; then
  sample_options+=(--archive "$SDDF_IMAGES_ZIP")
fi
python3 sample_ovcod.py "${sample_options[@]}"
