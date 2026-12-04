#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
scale=${1:-s}
case "$scale" in s|m|l) ;; *) echo "Usage: $0 [s|m|l]" >&2; exit 2 ;; esac

download() {
  local url=$1 output=$2
  if [ -s "$output" ]; then return; fi
  mkdir -p "$(dirname "$output")"
  curl --fail --location --retry 3 --output "$output.part" "$url"
  mv "$output.part" "$output"
}

dataset=https://www.modelscope.cn/datasets/yifengzhan/OVCOD-D/resolve/master
model=https://www.modelscope.cn/models/yifengzhan/SDDF/resolve/master
clip=https://www.modelscope.cn/models/openai-mirror/clip-vit-base-patch32/resolve/master
for path in annotations/train.json annotations/test.json texts/generated_class_texts_id.json; do
  download "$dataset/$path" "downloads/ovcod/$path"
done
download "$model/sddf-$scale.pth" "downloads/sddf-$scale.pth"
for file in config.json merges.txt special_tokens_map.json tokenizer.json tokenizer_config.json vocab.json; do
  download "$clip/$file" "downloads/clip-tokenizer/$file"
done
python3 sample_ovcod.py
