#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
py="${PYTHON:-python}"
model="${MODEL_PATH:-Qwen/Qwen2.5-0.5B-Instruct}"
output="${OUTPUT_DIR:-artifacts/gpu-$(date +%Y%m%d-%H%M%S)}"
mkdir -p "$output"
"$py" -c 'import torch; assert torch.cuda.is_available(), "No CUDA device visible"; print(torch.cuda.get_device_name(), torch.cuda.get_device_capability(), torch.__version__)'
"$py" -m pytest -q
"$py" -m bench.validate --model "$model" --backend triton --output "$output/logits.json" --save-logits
"$py" -m bench.demo --model "$model" --output "$output/demo.json"
"$py" -m bench.kernel --backends triton --output "$output/kernel.json"
"$py" -m bench.decode --model "$model" --output "$output/decode.json"
"$py" -m bench.replay --model "$model" --policies A B C --output "$output/mixed"
