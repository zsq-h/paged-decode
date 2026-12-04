# paged-decode

**Single-GPU LLM Paged Decode Engine in Triton — GQA Tensor-Core Split-K Attention, Fused KV Cache Write, Bucketed CUDA Graphs & Continuous Batching**

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![Triton 3.7](https://img.shields.io/badge/Triton-GQA_TensorCore_%2B_Split--K-0EA5E9?style=flat-square)](https://triton-lang.org/)
[![CUDA Graph](https://img.shields.io/badge/CUDA_Graph-1052_to_1_Launch-76B900?style=flat-square&logo=nvidia&logoColor=white)](https://developer.nvidia.com/cuda-toolkit)
[![Qwen2.5-7B](https://img.shields.io/badge/Qwen2.5-0.5B_%2F_7B_BF16-6366F1?style=flat-square)](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct)
[![Tests](https://img.shields.io/badge/pytest-28%2F28_passed-16A34A?style=flat-square)](#verification--reproducibility)
[![License: MIT](https://img.shields.io/badge/License-MIT-94A3B8?style=flat-square)](LICENSE)

`paged-decode` is a clean, from-scratch **single-GPU LLM inference runtime and Triton kernel suite** targeting `Qwen2.5-0.5B-Instruct` and `Qwen2.5-7B-Instruct` (BF16). It implements on-demand **paged KV cache management**, a **GQA-grouped SM80 Tensor-Core Split-K paged decode kernel** (`1,118–1,284 GB/s` effective HBM bandwidth on A100 PCIe 40GB — **72%–83% of peak**, matching/edging out FlashInfer 0.6.6), a **fused coalesced KV write kernel**, **power-of-two bucketed CUDA Graphs** (`1,052 → 1` host launch/step), and **continuous batching**.

> Companion project: [PrefixMesh](https://github.com/zsq-h/PrefixMesh) handles multi-replica KV-prefix-aware distributed routing; `paged-decode` implements the single-GPU paged KV engine and Triton execution layer beneath each replica.
>
> Full Chinese benchmark & verification report: [`results/a100-v2/REPORT.md`](results/a100-v2/REPORT.md)

---

## Architecture

```mermaid
flowchart LR
    Q[Arrival Trace / Queue] --> S[Scheduler<br/>Continuous Batching<br/>Admission Quota + Instant Page Release]
    S --> P[PagePool<br/>16-token Pages<br/>On-Demand Alloc & In-Place Reuse]
    S -->|Prefill| HF[Qwen2 Prefill<br/>HF SDPA -> Paged K/V]
    S -->|Decode Step| G[DecodeBucket<br/>Power-of-Two CUDA Graphs<br/>1 Pinned H2D Pack + Out-of-Pool Scratch Page]
    G --> W[_write_kv_paged<br/>1 Fused Triton Kernel / Layer<br/>Race-Free Scratch Masking]
    W --> A{Attention Backend}
    A -->|triton-flash v3| K1[GQA Tensor-Core Split-K<br/>Stage 1: tl.dot + exp2 Softmax<br/>Stage 2: Valid-Split LSE Reduce]
    A -->|flashinfer| K2[FlashInfer 0.6.6<br/>FA2 Graph Wrapper]
    K1 --> O[o_proj + MLP + lm_head + argmax<br/>Captured in Single Graph Replay]
    K2 --> O
```

### Core Engineering Components

1. **Triton v3 GQA Tensor-Core + Split-K Paged Attention** ([`kernels/paged_decode.py`](kernels/paged_decode.py))
   - **Kernel progression**: `v1` (`1 CTA / Q-head`, 1 page/tile) → `v2` (4-page wide tile) → **`v3` (`triton-flash`)** where each CTA cooperatively processes all `G = 7` query heads sharing one KV head (eliminating 7× redundant KV HBM loads), uses SM80 Tensor Core `tl.dot` + base-2 online softmax (`tl.math.exp2`), and partitions long sequences across SMs via Split-K + Stage-2 log-sum-exp reduction.
   - **IEEE-754 `0.0 * NaN` Guard**: Stage-2 reduction explicitly masks `MID_O` loads with `valid_split = s_mask & (lse > -inf)` so stale `NaN` values in uninitialized `torch.empty` buffers for empty splits can never propagate (`0.0 * NaN == NaN`), backed by a dedicated NaN-poison regression test (`test_7b_splitk_poison_and_static_output`).
2. **Fused Paged KV Write Kernel** ([`kernels/paged_decode.py`](kernels/paged_decode.py))
   - `_write_kv_paged` replaces 2 PyTorch scatter launches/layer with 1 coalesced Triton kernel.
   - When CUDA Graph buckets pad active batches with dummy rows mapped to `scratch_page`, `(phys == SCRATCH) & (prev == SCRATCH)` suppresses duplicate writes so only the first dummy row writes to scratch, eliminating concurrent write races while guaranteeing finite scratch K/V.
3. **Power-of-Two Bucketed CUDA Graphs** ([`engine/graph.py`](engine/graph.py), [`engine/model.py`](engine/model.py))
   - Captures the full decode forward pass (`embed → 24/28 layers → lm_head → argmax`) per batch bucket (`1, 2, 4, 8, ...`) with stable device addresses, pre-allocated static Split-K workspaces, an out-of-pool `scratch_page` (zero contamination of allocatable pool pages), and a single packed pinned-memory H2D transfer for token IDs, positions, write slots, lengths, and page tables.
4. **On-Demand Paged KV Pool & Continuous Batching Scheduler** ([`engine/pool.py`](engine/pool.py), [`engine/scheduler.py`](engine/scheduler.py))
   - Pre-allocated `[num_layers, num_pages, 16, num_kv_heads, head_dim]` BF16 cache (`12 KiB/token` on 0.5B, `56 KiB/token` on 7B).
   - Admission reserves worst-case quota (`prompt + max_new`) to prevent mid-generation OOM while allocating physical pages lazily on write and reclaiming them immediately upon EOS or length completion.

---

## A100 PCIe 40GB Benchmark Results

All benchmarks were executed on a single **NVIDIA A100-PCIE-40GB** (`1,555 GB/s` theoretical HBM peak, CUDA 13.0, PyTorch `2.12.1+cu130`, Triton `3.7.1`, FlashInfer `0.6.6`, Transformers `4.51.3`, BF16, page size `16`). Every number below is backed by raw artifacts in [`results/a100-v2/`](results/a100-v2/).

### 1. Single-Layer Roofline & Effective HBM Bandwidth (Qwen2.5-7B: `28Q / 4KV / 128D`)

<p align="center">
  <img src="results/a100-v2/roofline.png" alt="Dual-Model Memory Roofline on A100 PCIe 40GB" width="96%"/>
</p>
<p align="center">
  <img src="results/a100-v2/bandwidth.png" alt="7B Effective KV Bandwidth Progression: v1 to v3 vs FlashInfer" width="96%"/>
</p>

Pure device timing (median over 5 rounds, 20-call CUDA Graph replay; full 320-row eager + device dataset in [`roofline-summary.csv`](results/a100-v2/roofline-summary.csv)):

| Shape (`B × L`) | KV Working Set | `v1` (µs) | `v2` (µs) | **`v3` (`triton-flash`) (µs)** | FlashInfer 0.6.6 (µs) | **`v3` Effective BW (% of 1,555 GB/s)** | Speedup (`v1 / v3`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `8 × 2048` | 32 MiB *(≤ L2)* | 435.81 | 160.82 | **28.36** | 30.26 | **1,183 GB/s (76.1%)** | **15.36×** |
| `8 × 4096` | 64 MiB *(1.6× L2)* | 866.10 | 314.52 | **59.39** | 63.44 | **1,130 GB/s (72.7%)** | **14.58×** |
| `16 × 2048` | 64 MiB *(1.6× L2)* | 663.96 | 237.88 | **60.01** | 65.38 | **1,118 GB/s (71.9%)** | **11.06×** |
| `16 × 4096` | 128 MiB *(3.2× L2)* | 1,334.43 | 485.48 | **107.93** | 111.92 | **1,244 GB/s (80.0%)** | **12.36×** |
| `32 × 2048` | 128 MiB *(3.2× L2)* | 1,207.81 | 434.18 | 114.43 | **112.69** | **1,173 GB/s (75.4%)** | **10.55×** |
| `32 × 4096` | 256 MiB *(6.4× L2)* | 2,437.10 | 880.90 | **209.00** | 210.59 | **1,284 GB/s (82.6%)** | **11.66×** |

> **L2 Cache Residency Note**: Because repeated CUDA Graph iterations access the same K/V buffers without an explicit L2 flush, `8 × 2048` (32 MiB) fits inside A100's 40 MiB L2 cache. Crucially, across all five larger shapes (`64–256 MiB`, `1.6×–6.4×` larger than L2), `v3` sustains **`1,118–1,284 GB/s` (71.9%–82.6% true HBM bandwidth)**, matching or slightly outperforming FlashInfer 0.6.6.

---

### 2. CUDA Graph & Profiler Launch Audit (`Qwen2.5-0.5B`, `8 × 2016` Pure Decode, 32 Steps)

In eager mode, Python/CUDA host kernel launch overhead masked attention kernel gains (`FlashInfer / v1 = 0.97×`). Bucketed CUDA Graphs collapse per-step host launches from **`1,052 → 1`** and restore a **`2.10×`** whole-model gap (`FlashInfer / v1`) while accelerating `v3` by **`4.57×`**:

| Backend | Mode | Decode Throughput (median, 5-round range) | Host Kernel Launches / Step | Graph Launches / Step | GPU Kernel Events / Step |
| --- | --- | ---: | ---: | ---: | ---: |
| `triton` (`v1`) | Eager | 442.6 tok/s (437.6–446.1) | 1,028 | 0 | 1,028 |
| `triton` (`v1`) | CUDA Graph | 868.6 tok/s (867.8–871.5) | 0 | **1** | 1,028 |
| `triton-flash` (`v3`) | Eager | 400.5 tok/s (395.8–404.8) | 1,052 | 0 | 1,052 |
| **`triton-flash` (`v3`)** | **CUDA Graph** | **1,832.0 tok/s** (1,804.3–1,842.3) **[4.57×]** | **0** | **1** | 1,052 |
| `flashinfer` | Eager | 429.0 tok/s (425.8–430.1) | 1,052 | 0 | 1,052 |
| `flashinfer` | CUDA Graph | 1,822.9 tok/s (1,810.5–1,833.3) [4.25×] | 0 | **1** | 1,052 |

On 0.5B end-to-end mixed arrival replay ([`05b-replay/summary.csv`](results/a100-v2/05b-replay/summary.csv)), `triton-flash + Graph` (`F`: **857.3 tok/s**, P95 TTFT **390.6 ms**, P95 TPOT **13.43 ms**) outperforms eager `v1` (`C`: 251.0 tok/s, **3.42×**), eager `v3` (`V3-eager`: 233.2 tok/s, **3.68×**), and `FlashInfer + Graph` (`G`: 833.3 tok/s).

---

### 3. Qwen2.5-7B-Instruct End-to-End Serving (`9 GiB` KV Pool, Fresh Process per Policy)

16 mixed-length requests (`128 in / 16 out` and `1024 in / 128 out`, 5 ms arrival interval, `max_active = 8`, `max_length = 20480`, 5 rounds/policy in isolated CUDA processes with external 200 ms `nvidia-smi` memory sampling; raw summary in [`7b-isolated/summary.csv`](results/a100-v2/7b-isolated/summary.csv) and [`board-peak-gib.json`](results/a100-v2/7b-isolated/board-peak-gib.json)):

| Policy | KV Layout & Scheduling | Backend & Execution | Output tok/s (median) | P95 TTFT | P50 ITL | P95 TPOT | Slot Util. | Assigned KV Peak | Board Peak VRAM |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **A** | Fixed-slot, Static Batch | Triton `v1` Eager | 121.3 | 3.82 s | 22.40 ms | 41.63 ms | 3.6% | 8.750 GiB | 24.10 GiB |
| **B** | Paged, Static Batch | Triton `v1` Eager | 120.4 | 3.85 s | 22.44 ms | 41.73 ms | 99.0% | 0.205 GiB | 24.10 GiB |
| **F** | **Paged, Continuous Batch** | **Triton `v3` + Graph** | **255.3 (2.12×)** | **1.21 s (-68.6%)** | **15.96 ms (-28.9%)** | **40.43 ms** | **99.1%** | 0.306 GiB | **24.29 GiB** |
| **G** | Paged, Continuous Batch | FlashInfer + Graph | 252.5 | 1.22 s | 16.22 ms | 40.72 ms | 99.1% | 0.306 GiB | 24.83 GiB |

Key takeaways:
- **Combined Serving Gain (`B → F`)**: Combining on-demand paging, continuous batching, Triton `v3`, and bucketed CUDA Graphs boosts throughput **2.12×** and cuts P95 TTFT by **68.6%** (`3.85 s → 1.21 s`), while saving **0.54 GiB** peak VRAM vs FlashInfer + Graph (`G` allocates a 128 MiB FlashInfer workspace per batch bucket).
- **High-Occupancy 8 GiB Resident KV Stress Test** ([`7b-resident/summary.csv`](results/a100-v2/7b-resident/summary.csv)): 8 concurrent 18,752-token prompts pushed real active valid KV to **8.013 GiB** (`99.9%` slot utilization, `27.65 GiB` board peak, 0 failures across 520 total 7B requests, **100% page conservation** `10,532 / 10,532` free at end).
- **Known Tradeoff (Future Work)**: Continuous batching currently runs synchronous serial prefill when admitting a new request into an active batch, raising P95 ITL (`40.5 ms` vs `23.3 ms` in static waves, max stall ~106 ms during 1024-token prefill). Adding **Chunked Prefill** and **Radix/Prefix Caching** are the natural next steps.

---

### 4. Numerical Correctness & Qwen2.5-7B Layer-27 Diagnostic

- **Unit & Integration Tests**: **28 / 28 passed** on A100 (`pytest -v`), covering page pool conservation, shuffled physical page tables, poisoned unused tail slots (`±1e3`), Split-K NaN-prefill resilience (`len = 1..2048`), FlashInfer Graph dynamic re-planning (`1 → 2048` tokens), fused KV write parity, and **bit-identical Eager vs CUDA Graph KV pool state (`atol=0, rtol=0`)** across `{1, 2, 4}` bucket switches.
- **Frozen Holdout Suite** ([`holdout.json`](results/a100-v2/holdout.json)): All 3 `v3` tile widths (`pages_per_tile ∈ {1, 2, 4}`) passed **18 / 18** randomized holdout batches with zero non-finite values (`max_rel_l2 ≤ 0.00224`).
- **7B 28-Layer Teacher-Forced Validation**:
  - **Eager vs Graph**: **100% top-1 agreement** (`42/42` short, `66/66` long up to 2048 tokens) for both Triton `v3` and FlashInfer.
  - **Short 7B (`15 / 31` prompt, 20 steps)**: Triton `v3` matched Hugging Face native incremental cache **42/42 (100%)** (both scored `40/42` vs `use_cache=False` recompute due to standard BF16 rounding), whereas FlashInfer (`use_tensor_cores=True`) scored `38/42` (`max_rel_l2 = 0.4576`).
  - **Layer-27 Outlier Root Cause** ([`7b-layer-diagnostic.json`](results/a100-v2/7b-layer-diagnostic.json)): Feeding identical real first-step 7B Q/K/V through every layer against FP32 gather revealed that at **Layer 27** (the 28th layer, `q_abs_max = 69.0`), Triton `v3` stayed at `rel_l2 = 0.0017` (`max_abs = 0.0282`, worst across all 28 layers `0.00226`), while FlashInfer's Tensor Core path diverged to `rel_l2 = 0.5205` (`max_abs = 6.0`).

---

## Repository Structure

```text
paged-decode/
├── kernels/
│   └── paged_decode.py          # Triton v1/v2, v3 GQA Tensor-Core Split-K, and _write_kv_paged
├── engine/
│   ├── pool.py                  # On-demand PagePool & fixed-slot baseline allocator
│   ├── scheduler.py             # Continuous & static batching scheduler with event tracing
│   ├── model.py                 # Qwen2 Decoder integrating prefill, fused KV write & backends
│   ├── graph.py                 # Power-of-two DecodeBucket CUDA Graph capture & pinned staging
│   ├── attention.py             # FP32 reference gather attention & FlashInfer wrapper
│   └── request.py               # Request lifecycle & latency tracking
├── bench/                       # Kernel roofline, decode profiler, replay, isolated 7B & validation suites
├── tests/                       # 28 unit, numerical, Split-K NaN, and bit-exact CUDA Graph tests
├── scripts/
│   ├── verify_a100_v2.sh        # End-to-end A100 reproduction pipeline
│   └── verify_gpu.sh            # Single-GPU quick verification script
└── results/a100-v2/             # Full Chinese report, Roofline/Bandwidth plots, CSVs & JSON summaries
```

---

## Quickstart & Reproduction

### 1. Environment Setup

Install PyTorch and Triton matching your CUDA driver first, then install package dependencies:

```bash
pip install -r requirements.txt
# Optional: for FlashInfer comparison and plotting
# pip install flashinfer-python matplotlib
```

### 2. Run Unit Tests

```bash
# Runs CPU tests anywhere; automatically enables all 28 GPU/Triton/Graph/FlashInfer tests on CUDA
python -m pytest -v
```

### 3. CPU Smoke Test (No GPU Required)

```bash
python -m bench.demo --device cpu --backend reference --output artifacts/cpu-demo.json
```

### 4. GPU Benchmarks (Qwen2.5-0.5B / Qwen2.5-7B)

```bash
# Single-layer roofline (7B dimensions, CUDA Graph pure device timing)
python -m bench.kernel --hq 28 --hk 4 --dim 128 \
  --batches 8 16 32 --lengths 2048 4096 \
  --backends triton triton-wide triton-flash flashinfer \
  --cuda-graph --iterations 20 --output artifacts/roofline-7b.json

# Whole-model pure decode + PyTorch Profiler launch counts
python -m bench.decode --model Qwen/Qwen2.5-0.5B-Instruct \
  --backend triton-flash --cuda-graph --batch 8 --prompt 2016 --steps 32 \
  --output artifacts/05b-decode.json --profile artifacts/05b-decode.trace.json

# 7B end-to-end serving ablation (isolated process per policy, 9 GiB KV pool)
python -m bench.isolated --model Qwen/Qwen2.5-7B-Instruct \
  --pool-gib 9 --max-length 20480 --output artifacts/7b-isolated

# Full A100 v2 reproduction suite (override SMALL_MODEL / LARGE_MODEL for local weights)
OUTPUT_DIR=artifacts/a100-v2-rerun bash scripts/verify_a100_v2.sh
```

---

## License

[MIT](LICENSE)
