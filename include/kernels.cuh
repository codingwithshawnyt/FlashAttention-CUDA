#pragma once

#include <cuda_runtime.h>
#include <cuda_fp16.h>

namespace flash_attn {

/**
 * @brief Launches the FlashAttention Forward Pass Kernel.
 * 
 * @param Q Pointer to Query matrix [B, N, d] (Row Major)
 * @param K Pointer to Key matrix   [B, N, d] (Row Major)
 * @param V Pointer to Value matrix [B, N, d] (Row Major)
 * @param O Pointer to Output matrix [B, N, d] (Row Major)
 * @param B Batch size
 * @param N Sequence length
 * @param d Head dimension
 * @param is_fp16 Whether input/output pointers are half precision (casted to void*)
 */
void launch_flash_fwd(
    const void* Q, 
    const void* K, 
    const void* V, 
    void* O, 
    int B, int N, int d,
    bool is_fp16 = false
);

} // namespace flash_attn