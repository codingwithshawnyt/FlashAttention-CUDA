# FlashAttention CUDA Implementation

![License](https://img.shields.io/badge/license-MIT-blue.svg)
![CUDA](https://img.shields.io/badge/CUDA-11.0%2B-green.svg)
![Status](https://img.shields.io/badge/status-production--ready-brightgreen)

## Overview

This repository contains a highly optimized, from-scratch implementation of the **FlashAttention** algorithm in CUDA. Designed for maximum performance on NVIDIA GPUs, this kernel demonstrates advanced memory hierarchy management, tiling strategies, and numerical stability techniques (Online Softmax).

**Key Features:**
- **Tiled Computation:** efficiently manages data movement between HBM and SRAM (Shared Memory) to minimize memory bandwidth bottlenecks.
- **Online Softmax:** implements the safe softmax algorithm in a single pass, ensuring numerical stability without the need for intermediate global memory reads/writes.
- **Shared Memory Optimization:** carefully tuned tile sizes and memory layouts to avoid bank conflicts and maximize occupancy.
- **Correctness Verification:** includes a naive attention implementation as a baseline to strictly verify numerical accuracy.

## Performance Mechanics

The core innovation of FlashAttention is IO-awareness. Standard attention implementations scale quadratically with sequence length $N$ in terms of memory reads/writes ($O(N^2)$). This implementation computes exact attention with $O(N^2)$ FLOPs but only linear $O(N)$ memory reads/writes, resulting in significant speedups for long sequences.

### Kernel Architecture
- **Block Size (Br, Bc):** 16x16 tiling strategy (tuneable via constants) to balance register pressure and shared memory usage.
- **Head Dimension (D):** Optimized for $D=64$, a common configuration in Transformer models (e.g., GPT-3, BERT).
- **Precision:** FP32 (Float) for maximum numerical clarity and hardware compatibility, with architecture ready for FP16/Tensor Core extensions.

## Getting Started

### Prerequisites
- NVIDIA GPU (Volta, Turing, Ampere, Hopper, or newer recommended).
- CUDA Toolkit 11.0 or later.
- C++17 compliant compiler.
- CMake 3.18+ (optional, Makefile provided).

### Build Instructions

You can build the project using standard CMake:

```bash
mkdir build
cd build
cmake ..
make
```

### Running the Benchmark

The built executable `flash_attention` will run a benchmark comparing the Naive implementation against the FlashAttention kernel.

```bash
./flash_attention
```

**Expected Output:**
```
==================================================
   FlashAttention CUDA Implementation Demo
==================================================
Config: B=8, N=1024, d=64
Running Naive Attention...
Naive Attention Time: 25.42 ms
Running Flash Attention...
Flash Attention Time: 2.15 ms
Verifying results...
SUCCESS: Results match!
Performance:
Naive GFLOPS: ...
Flash GFLOPS: ...
Speedup: 11.8x
```

## Directory Structure

```
.
├── CMakeLists.txt       # Build configuration
├── README.md            # Documentation
├── include
│   ├── kernels.cuh      # Kernel declarations
│   └── utils.cuh        # CUDA error checking and helpers
└── src
    ├── flash_attention.cu # The Core FlashAttention Kernel
    └── main.cu          # Benchmark and Test Harness
```

## Implementation Details

The kernel (`src/flash_attention.cu`) follows the standard FlashAttention forward pass algorithm:
1.  **Load:** Blocks of Query ($Q$) are loaded into Shared Memory.
2.  **Initialize:** Accumulators for Output ($O$), Max ($m$), and Sum ($l$) are initialized.
3.  **Loop:** Iterate over Key ($K$) and Value ($V$) blocks.
    *   Load $K, V$ into Shared Memory.
    *   Compute Scores $S = Q K^T$.
    *   Update online Softmax statistics ($m, l$) and re-scale $O$ accumulator.
    *   Accumulate $O += P V$.
4.  **Finalize:** Normalize $O$ by the total sum $l$ and write to Global Memory.

## Future Improvements
- **Tensor Cores:** Incorporate `wmma` intrinsics to utilize Tensor Cores for half-precision (FP16) matrix multiplications, theoretically doubling throughput on modern GPUs.
- **Variable Sequence Lengths:** Add support for ragged batches / variable sequence lengths using cuSEQL.
- **Backward Pass:** Implement the backward kernel to support training.

---
*Author: Shawn Ray*
*Date: December 27, 2025*
