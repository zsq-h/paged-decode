#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
py="${PYTHON:-python}"
small="${SMALL_MODEL:-Qwen/Qwen2.5-0.5B-Instruct}"
large="${LARGE_MODEL:-Qwen/Qwen2.5-7B-Instruct}"
dest="${OUTPUT_DIR:-artifacts/a100-v2-rerun}"
if [[ -n "${FLASHINFER_WORKSPACE_BASE:-}" ]]; then
    export FLASHINFER_WORKSPACE_BASE
fi
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export TOKENIZERS_PARALLELISM=false
mkdir -p "$dest"
"$py" -m bench.weights "$large" --output "$dest/model-identity.json"
"$py" -m pytest -q > "$dest/tests.txt" 2>&1
"$py" -m bench.precision --limits bench/bf16_limits.json --output "$dest/holdout.json"
for dim in 64 128; do
    hq=14
    hk=2
    if [[ "$dim" == 128 ]]; then hq=28; hk=4; fi
    args=(--hq "$hq" --hk "$hk" --dim "$dim" --batches 1 4 8 16 32 --lengths 128 512 2048 4096
          --backends triton triton-wide triton-flash flashinfer)
    "$py" -m bench.kernel "${args[@]}" --output "$dest/roofline-$dim.json"
    "$py" -m bench.kernel "${args[@]}" --cuda-graph --iterations 20 --output "$dest/roofline-device-$dim.json"
done
"$py" -m bench.tune_splitk --output "$dest/tuning.json"
for backend in triton-flash flashinfer; do
    for length in short long; do
        lens=(15 31)
        steps=20
        if [[ "$length" == long ]]; then lens=(2016 2016); steps=32; fi
        for mode in eager graph; do
            flag=()
            if [[ "$mode" == graph ]]; then flag=(--cuda-graph); fi
            "$py" -m bench.validate --model "$large" --backend "$backend" "${flag[@]}" --hf-incremental \
                --prompt-lengths "${lens[@]}" --steps "$steps" --output "$dest/7b-$backend-$length-$mode.json"
        done
    done
done
for backend in triton triton-flash flashinfer; do
    for mode in eager graph; do
        flag=()
        if [[ "$mode" == graph ]]; then flag=(--cuda-graph); fi
        label="$dest/05b-$backend-$mode"
        "$py" -m bench.decode --model "$small" --backend "$backend" "${flag[@]}" --batch 8 --prompt 2016 \
            --steps 32 --output "$label.json" --profile "$label.trace.json"
        gzip -f "$label.trace.json"
    done
done
"$py" -m bench.replay --model "$small" --policies C D V3-eager F G --output "$dest/05b-replay"
"$py" -m bench.replay --model "$large" --policies A B F G --max-length 20480 --pool-gib 9 --output "$dest/7b-ablation"
"$py" -m bench.resident_trace --output "$dest/resident-input.json"
"$py" -m bench.replay --model "$large" --policies A B F G --trace "$dest/resident-input.json" \
    --max-length 19200 --pool-gib 8.25 --output "$dest/7b-resident"
"$py" -m bench.isolated --model "$large" --max-length 20480 --pool-gib 9 --output "$dest/7b-isolated"
echo PASS
