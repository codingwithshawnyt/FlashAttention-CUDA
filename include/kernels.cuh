#pragma once

#include <cuda_runtime.h>

// Dimensions:
// B: Batch size
// N: Sequence length
// d: Head dimension (embedding size)

// Host function to call the FlashAttention kernel
void launch_flash_attention(
    const float* Q, 
    const float* K, 
    const float* V, 
    float* O, 
    int B, int N, int d
);

// Host function to call a naive attention kernel (for verification)
void launch_naive_attention(
    const float* Q, 
    const float* K, 
    const float* V, 
    float* O, 
    int B, int N, int d
);
