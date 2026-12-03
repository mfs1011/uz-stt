#!/bin/sh
# Download the diarizer's ONNX models into diarizer/models (sherpa-onnx releases, about 110 MB).
# Nemotron-3-Diarization and Sortformer are downloaded from Hugging Face by service.py on first start.
set -eu
cd "$(dirname "$0")"
mkdir -p models
base=https://github.com/k2-fsa/sherpa-onnx/releases/download
if [ ! -f models/nemo_en_titanet_large.onnx ]; then
  curl -fL -o models/nemo_en_titanet_large.onnx "$base/speaker-recongition-models/nemo_en_titanet_large.onnx"
fi
if [ ! -f models/pyannote-segmentation-3.0.onnx ]; then
  tmp=$(mktemp -d)
  curl -fL "$base/speaker-segmentation-models/sherpa-onnx-pyannote-segmentation-3-0.tar.bz2" | tar -xj -C "$tmp"
  mv "$tmp/sherpa-onnx-pyannote-segmentation-3-0/model.onnx" models/pyannote-segmentation-3.0.onnx
  mv "$tmp/sherpa-onnx-pyannote-segmentation-3-0/LICENSE" models/pyannote-segmentation-3.0.LICENSE
  rm -rf "$tmp"
fi
ls -l models
