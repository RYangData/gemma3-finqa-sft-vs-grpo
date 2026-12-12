#!/usr/bin/env bash
# Download the public ConvFinQA dataset (Chen et al., 2022; MIT licence) into data/raw/.
# Source: https://github.com/czyssrs/ConvFinQA (the dataset ships as data.zip in that repo).
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data/raw
tmp="$(mktemp -d)"
curl -fL -o "$tmp/convfinqa.zip" https://github.com/czyssrs/ConvFinQA/raw/main/data.zip
unzip -q "$tmp/convfinqa.zip" -d "$tmp"
cp "$(find "$tmp" -name train.json | head -1)" data/raw/train.json
cp "$(find "$tmp" -name dev.json | head -1)" data/raw/dev.json
rm -rf "$tmp"
echo "Wrote data/raw/train.json and data/raw/dev.json"
