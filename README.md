# paged-decode

Single-GPU BF16 paged KV-cache decode runtime and Triton paged-attention kernels for `Qwen2.5-0.5B-Instruct` and `Qwen2.5-7B-Instruct`.

Implements on-demand 16-token KV paging, a GQA Tensor-Core Split-K paged decode kernel in Triton (`v1` through `v3`), a fused paged KV write kernel, power-of-two bucketed CUDA Graphs, and continuous batching, benchmarked against FlashInfer 0.6.6 on an A100 PCIe 40GB.

## What's Implemented

- **Triton paged attention (`kernels/paged_decode.py`)**: Progresses from `v1` (1 CTA per query head, 1 page/tile) and `v2` (4-page tile) to `v3` (`triton-flash`), where each CTA handles all `G = 7` query heads per KV head using SM80 `tl.dot`, base-2 online softmax (`tl.math.exp2`), and Split-K + Stage-2 log-sum-exp reduction. Stage-2 masks `MID_O` loads with `valid_split = s_mask & (lse > -inf)` so uninitialized `torch.empty` split buffers cannot propagate `0.0 * NaN`.
- **Fused paged KV write (`kernels/paged_decode.py`)**: `_write_kv_paged` replaces two PyTorch scatter ops per layer with a single coalesced Triton kernel. For padded rows in CUDA Graph buckets pointing at `scratch_page`, `(phys == SCRATCH) & (prev == SCRATCH)` suppresses duplicate writes to avoid concurrent write races.
- **Bucketed CUDA Graphs (`engine/graph.py`, `engine/model.py`)**: Captures the full decode step (`embed -> layers -> lm_head -> argmax`) per power-of-two batch bucket (`1, 2, 4, 8, ...`) with static Split-K workspaces, an out-of-pool `scratch_page`, and one packed pinned-memory H2D transfer for per-step metadata.
- **Paged KV pool & scheduler (`engine/pool.py`, `engine/scheduler.py`)**: Pre-allocated `[num_layers, num_pages, 16, num_kv_heads, head_dim]` BF16 cache (`12 KiB/tok` for 0.5B, `56 KiB/tok` for 7B). Admission checks worst-case quota (`prompt + max_new`) to avoid mid-sequence OOM, while physical pages are allocated lazily on write and returned immediately on finish.

## A100 40GB Benchmarks

Measured on a single `NVIDIA A100-PCIE-40GB` (`1,555 GB/s` theoretical HBM peak, CUDA 13.0, PyTorch `2.12.1+cu130`, Triton `3.7.1`, FlashInfer `0.6.6`, Transformers `4.51.3`, BF16, page size `16`). Full report and raw CSV/JSON outputs are in [`results/a100-v2/REPORT.md`](results/a100-v2/REPORT.md).

### Single-Layer Paged Attention (Qwen2.5-7B: 28Q / 4KV / 128D)

Median pure device latency over 5 rounds (20-call CUDA Graph replay; full eager and device data in [`results/a100-v2/roofline-summary.csv`](results/a100-v2/roofline-summary.csv)):

| Shape (`B × L`) | KV Working Set | `v1` (µs) | `v2` (µs) | `v3` (`triton-flash`, µs) | FlashInfer 0.6.6 (µs) | `v3` Effective BW (% of 1,555 GB/s) | `v1 / v3` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `8 × 2048` | 32 MiB | 435.81 | 160.82 | 28.36 | 30.26 | 1,183 GB/s (76.1%) | 15.36× |
| `8 × 4096` | 64 MiB | 866.10 | 314.52 | 59.39 | 63.44 | 1,130 GB/s (72.7%) | 14.58× |
| `16 × 2048` | 64 MiB | 663.96 | 237.88 | 60.01 | 65.38 | 1,118 GB/s (71.9%) | 11.06× |
| `16 × 4096` | 128 MiB | 1,334.43 | 485.48 | 107.93 | 111.92 | 1,244 GB/s (80.0%) | 12.36× |
| `32 × 2048` | 128 MiB | 1,207.81 | 434.18 | 114.43 | 112.69 | 1,173 GB/s (75.4%) | 10.55× |
| `32 × 4096` | 256 MiB | 2,437.10 | 880.90 | 209.00 | 210.59 | 1,284 GB/s (82.6%) | 11.66× |

Note on L2 residency: repeated graph replays touch the same K/V buffers without an explicit L2 flush, so `8 × 2048` (32 MiB) fits inside the A100's 40 MiB L2 cache. Across the five larger shapes (`64–256 MiB`, `1.6×–6.4×` L2), `v3` sustains `1,118–1,284 GB/s` (`71.9%–82.6%` of HBM peak).

![Dual-Model Memory Roofline on A100 PCIe 40GB](results/a100-v2/roofline.png)

![7B Effective KV Bandwidth Progression: v1 to v3 vs FlashInfer](results/a100-v2/bandwidth.png)

### CUDA Graph Launch Overhead (Qwen2.5-0.5B, 8 × 2016 Pure Decode, 32 Steps)

In eager mode, host kernel launch overhead masks attention kernel speedups (`FlashInfer / v1 = 0.97×`). Bucketed CUDA Graphs collapse per-step host launches from `1,052` to `1` and recover a `2.10×` whole-model speedup (`FlashInfer / v1`):

| Backend | Mode | Throughput (median, 5-round range) | Host Kernel Launches / Step | Graph Launches / Step | GPU Kernel Events / Step |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `triton` (`v1`) | Eager | 442.6 tok/s (437.6–446.1) | 1,028 | 0 | 1,028 |
| `triton` (`v1`) | CUDA Graph | 868.6 tok/s (867.8–871.5) | 0 | 1 | 1,028 |
| `triton-flash` (`v3`) | Eager | 400.5 tok/s (395.8–404.8) | 1,052 | 0 | 1,052 |
| `triton-flash` (`v3`) | CUDA Graph | 1,832.0 tok/s (1,804.3–1,842.3) | 0 | 1 | 1,052 |
| `flashinfer` | Eager | 429.0 tok/s (425.8–430.1) | 1,052 | 0 | 1,052 |
| `flashinfer` | CUDA Graph | 1,822.9 tok/s (1,810.5–1,833.3) | 0 | 1 | 1,052 |

In 0.5B mixed arrival replay ([`results/a100-v2/05b-replay/summary.csv`](results/a100-v2/05b-replay/summary.csv)), `triton-flash + Graph` reaches `857.3 tok/s` (P95 TTFT `390.6 ms`, P95 TPOT `13.43 ms`), compared to `833.3 tok/s` for `FlashInfer + Graph` and `251.0 tok/s` for eager `v1`.

### End-to-End 7B Serving (9 GiB KV Pool, Isolated Process per Policy)

16 mixed-length requests (`128 in / 16 out` and `1024 in / 128 out`, 5 ms arrival interval, `max_active = 8`, `max_length = 20480`, 5 rounds/policy, 200 ms `nvidia-smi` board sampling; [`results/a100-v2/7b-isolated/summary.csv`](results/a100-v2/7b-isolated/summary.csv)):

| Policy | KV Layout & Batching | Backend & Execution | Output tok/s | P95 TTFT | P50 ITL | P95 TPOT | Slot Util. | Assigned KV Peak | Board Peak VRAM |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `A` | Fixed-slot, Static | Triton `v1` Eager | 121.3 | 3.82 s | 22.40 ms | 41.63 ms | 3.6% | 8.750 GiB | 24.10 GiB |
| `B` | Paged, Static | Triton `v1` Eager | 120.4 | 3.85 s | 22.44 ms | 41.73 ms | 99.0% | 0.205 GiB | 24.10 GiB |
| `F` | Paged, Continuous | Triton `v3` + Graph | 255.3 | 1.21 s | 15.96 ms | 40.43 ms | 99.1% | 0.306 GiB | 24.29 GiB |
| `G` | Paged, Continuous | FlashInfer + Graph | 252.5 | 1.22 s | 16.22 ms | 40.72 ms | 99.1% | 0.306 GiB | 24.83 GiB |

- Moving from `B` to `F` increases throughput `2.12×`, cuts P95 TTFT by `68.6%` (`3.85 s -> 1.21 s`), and uses `0.54 GiB` less peak VRAM than `G` (FlashInfer allocates a 128 MiB workspace per batch bucket).
- **8 GiB resident KV stress test** ([`results/a100-v2/7b-resident/summary.csv`](results/a100-v2/7b-resident/summary.csv)): 8 concurrent 18,752-token prompts pushed active KV to `8.013 GiB` (`99.9%` slot utilization, `27.65 GiB` board peak, 0 failures across 520 total 7B requests, `10,532 / 10,532` pages freed at exit).
- **Limitation**: Continuous batching currently runs synchronous prefill when admitting a new request into an active decode batch, which raises P95 ITL (`40.5 ms` vs `23.3 ms` in static waves, with stalls up to ~106 ms during 1024-token prefill). Chunked prefill is not yet implemented.

### Numerical Checks & 7B Layer-27 Outlier

- `28 / 28` pytest cases pass on A100, covering page pool conservation, shuffled page tables, poisoned tail slots (`±1e3`), Split-K NaN-prefill resilience (`len = 1..2048`), FlashInfer Graph dynamic re-planning (`1 -> 2048`), fused KV write parity, and bit-identical Eager vs CUDA Graph KV pool state (`atol=0, rtol=0`) across `{1, 2, 4}` bucket transitions.
- All three `v3` tile sizes (`pages_per_tile ∈ {1, 2, 4}`) pass `18 / 18` frozen holdout batches (`max_rel_l2 <= 0.00224`; [`results/a100-v2/holdout.json`](results/a100-v2/holdout.json)).
- In 7B teacher-forced validation, Eager vs CUDA Graph achieves `100%` top-1 agreement (`42/42` short, `66/66` long up to 2048 tokens) for both `v3` and FlashInfer. On the short 7B set, `v3` matches Hugging Face's native incremental cache `42/42`, while FlashInfer (`use_tensor_cores=True`) matches `38/42`. Per-layer inspection ([`results/a100-v2/7b-layer-diagnostic.json`](results/a100-v2/7b-layer-diagnostic.json)) traced the gap to Layer 27 (`q_abs_max = 69.0`), where `v3` stays at `rel_l2 = 0.0017` vs `0.5205` for FlashInfer's Tensor Core path.

## Usage

Install PyTorch and Triton for your CUDA version first, then install the remaining dependencies:

```bash
pip install -r requirements.txt
# Optional: FlashInfer comparison and plotting
pip install flashinfer-python matplotlib
```

Run tests and benchmarks:

```bash
# Unit & GPU tests (CPU-only tests run when CUDA is unavailable)
python -m pytest -v

# CPU smoke run (no GPU required)
python -m bench.demo --device cpu --backend reference --output artifacts/cpu-demo.json

# Single-layer 7B roofline (CUDA Graph device timing)
python -m bench.kernel --hq 28 --hk 4 --dim 128 \
  --batches 8 16 32 --lengths 2048 4096 \
  --backends triton triton-wide triton-flash flashinfer \
  --cuda-graph --iterations 20 --output artifacts/roofline-7b.json

# 0.5B pure decode + PyTorch Profiler launch counts
python -m bench.decode --model Qwen/Qwen2.5-0.5B-Instruct \
  --backend triton-flash --cuda-graph --batch 8 --prompt 2016 --steps 32 \
  --output artifacts/05b-decode.json --profile artifacts/05b-decode.trace.json

# 7B end-to-end serving (isolated process per policy, 9 GiB KV pool)
python -m bench.isolated --model Qwen/Qwen2.5-7B-Instruct \
  --pool-gib 9 --max-length 20480 --output artifacts/7b-isolated

# Full A100 v2 reproduction script (override SMALL_MODEL / LARGE_MODEL for local paths)
OUTPUT_DIR=artifacts/a100-v2-rerun bash scripts/verify_a100_v2.sh
```

## Directory Overview

- `kernels/`: Triton `v1`/`v2`/`v3` paged attention kernels and `_write_kv_paged`.
- `engine/`: paged KV pool, continuous/static scheduler, Qwen2 decode loop, CUDA Graph buckets, and reference/FlashInfer attention wrappers.
- `bench/`: roofline, decode profiler, replay, isolated 7B, precision holdout, and plotting scripts.
- `tests/`: CPU/GPU unit, numerical, Split-K NaN, and bit-exact CUDA Graph tests.
- `scripts/`: `verify_a100_v2.sh` and `verify_gpu.sh`.
- `results/a100-v2/`: full A100 report, roofline/bandwidth figures, CSVs, and JSON outputs.

## License

MIT License. See [LICENSE](LICENSE).
