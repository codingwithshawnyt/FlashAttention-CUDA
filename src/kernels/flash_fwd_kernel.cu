#include "kernels.cuh"
#include <cstdio>
#include <cfloat>
#include <cmath>

namespace flash_attn {

// --------------------------------------------------------------------------------
// Constants & Config
// --------------------------------------------------------------------------------
// We fix Head Dim = 64 for this demo optimization.
constexpr int D = 64; 
constexpr int Br = 16; // Block Row size (Queries)
constexpr int Bc = 16; // Block Col size (Keys/Values)

// --------------------------------------------------------------------------------
// Helpers
// --------------------------------------------------------------------------------

// Vectorized load helper (float4 = 128 bit = 4 floats)
__device__ __forceinline__ void load_float4(const float* src, float* dst, int idx) {
    reinterpret_cast<float4*>(dst)[idx] = reinterpret_cast<const float4*>(src)[idx];
}

// Store helper
__device__ __forceinline__ void store_float4(float* dst, const float* src, int idx) {
    reinterpret_cast<float4*>(dst)[idx] = reinterpret_cast<const float4*>(src)[idx];
}

// --------------------------------------------------------------------------------
// FP32 Kernel
// --------------------------------------------------------------------------------
__global__ void flash_fwd_kernel_fp32(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    float* __restrict__ O,
    int N, float softmax_scale)
{
    // Shared Memory
    // Using simple layout [Br][D]
    __shared__ float sQ[Br][D];
    __shared__ float sK[Bc][D];
    __shared__ float sV[Bc][D];
    
    // Output Accumulators in Registers (to save Shared Mem bandwidth)
    // Each thread computes a subset of the output block.
    // Block size is 16x64 (Br x D).
    // We launch with blockDim.x = 128.
    // 16 * 64 = 1024 elements. 128 threads -> 8 elements per thread.
    float acc_o[8] = {0.0f}; // Accumulator for O[tr][td] 
    
    // Statistics for Online Softmax
    float m_i = -FLT_MAX; // max
    float l_i = 0.0f;     // sum
    
    // Thread ID params
    int tx = threadIdx.x; 
    
    // Global Block Indices
    int bx = blockIdx.x; // Block index along Sequence length (for Q)
    int by = blockIdx.y; // Batch index

    // Offsets
    int batch_offset = by * N * D;
    int q_block_offset = bx * Br; 
    
    // Pointers to Global Memory for this batch/block
    const float* Q_ptr = Q + batch_offset + q_block_offset * D;
    const float* K_base = K + batch_offset;
    const float* V_base = V + batch_offset;
    float* O_ptr = O + batch_offset + q_block_offset * D;

    // ----------------------------------------------------------------
    // 1. Load Q into Shared Memory
    // ----------------------------------------------------------------
    // Total float4 elements to load: (Br * D) / 4 = (16 * 64) / 4 = 256
    // Threads: 128. Each thread loads 2 float4s.
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        int load_idx = tx + i * 128; // stride 128
        // Convert load_idx (0..255) to float4 offset in Q
        // We treat Q as float4 array.
        reinterpret_cast<float4*>(&sQ[0][0])[load_idx] = 
            reinterpret_cast<const float4*>(Q_ptr)[load_idx];
    }
    __syncthreads();

    // ----------------------------------------------------------------
    // 2. Loop over KV blocks
    // ----------------------------------------------------------------
    int Tc = (N + Bc - 1) / Bc; 
    for (int j = 0; j < Tc; ++j) {
        // --------------------------------
        // 2a. Load K, V block into Shared
        // --------------------------------
        const float* K_ptr = K_base + j * Bc * D;
        const float* V_ptr = V_base + j * Bc * D;

        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            int load_idx = tx + i * 128;
            reinterpret_cast<float4*>(&sK[0][0])[load_idx] = 
                reinterpret_cast<const float4*>(K_ptr)[load_idx];
            reinterpret_cast<float4*>(&sV[0][0])[load_idx] = 
                reinterpret_cast<const float4*>(V_ptr)[load_idx];
        }
        __syncthreads();

        // --------------------------------
        // 2b. Compute S = Q * K^T
        // --------------------------------
        // We need to compute Br x Bc (16x16) score matrix S.
        // Each thread computes a part? No, 128 threads for 256 elements (16x16).
        // Let's assign 2 elements per thread. 
        
        // My thread handles elements (row, col) in S
        // element 1: idx = tx * 2
        // element 2: idx = tx * 2 + 1
        
        float scores[2];
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            int s_idx = tx * 2 + k;
            int row = s_idx / Bc; // 0..15
            int col = s_idx % Bc; // 0..15
            
            float dot = 0.0f;
            #pragma unroll
            for (int d = 0; d < D; ++d) {
                dot += sQ[row][d] * sK[col][d];
            }
            scores[k] = dot * softmax_scale;
        }

        // --------------------------------
        // 2c. Online Softmax Update
        // --------------------------------
        // We need row-wise max and sum-exp. 
        // Rows are independent.
        // We have 16 rows. 128 threads.
        // This mapping (2 elements per thread) makes row-reduction hard.
        // Let's reorganize: Threads 0..15 handle Row 0? 
        // 128 threads / 16 rows = 8 threads per row.
        // Perfect.
        
        int row_id = tx / 8;     // 0..15
        int lane_id = tx % 8;    // 0..7
        
        // Each thread computes 2 cols of this row? (Bc=16, 8 threads -> 2 cols each)
        // Yes.
        // Re-compute scores based on this mapping to allow efficient reduction. 
        
        float my_scores[2];
        float my_max = -FLT_MAX;

        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            int col = lane_id * 2 + k; // 0..15
            float dot = 0.0f;
            for (int d = 0; d < D; ++d) {
                dot += sQ[row_id][d] * sK[col][d];
            }
            my_scores[k] = dot * softmax_scale;
            my_max = fmaxf(my_max, my_scores[k]);
        }

        // Warp-shuffle reduction for Max within the 8 threads (subset of warp)
        // Note: standard warp is 32. 8 threads are contiguous.
        // We can use shfl_down_sync.
        
        #pragma unroll
        for (int offset = 4; offset > 0; offset /= 2) {
            my_max = fmaxf(my_max, __shfl_down_sync(0xffffffff, my_max, offset));
        }
        // Lane 0 of each 8-group has the max for the row (partial).
        // But wait, the row is split across 8 threads. 
        // We need to broadcast this max back to all 8 threads? 
        // Actually, we just need the max to proceed.
        my_max = __shfl_sync(0xffffffff, my_max, (tx & ~7)); // Broadcast from lane 0 of the group
        
        // Now update global max (m_i)
        float m_prev = m_i;
        m_i = fmaxf(m_i, my_max);
        
        // Compute Exponentials
        float p_val[2];
        float sum_exp = 0.0f;
        for (int k = 0; k < 2; ++k) {
            p_val[k] = expf(my_scores[k] - m_i);
            sum_exp += p_val[k];
        }
        
        // Reduce sum_exp
        #pragma unroll
        for (int offset = 4; offset > 0; offset /= 2) {
            sum_exp += __shfl_down_sync(0xffffffff, sum_exp, offset);
        }
        sum_exp = __shfl_sync(0xffffffff, sum_exp, (tx & ~7)); // Broadcast

        // Update Global Sum (l_i) and Rescale Accumulators
        float l_prev = l_i;
        // The scaling logic from the paper:
        // O_new = diag(l_prev * exp(m_prev - m_new))^-1 * ...
        // Wait, standard accumulation:
        // alpha = exp(m_prev - m_new)
        // l_new = alpha * l_prev + sum_exp
        // O_new = alpha * O_prev + P * V
        
        float alpha = (m_prev == -FLT_MAX) ? 0.0f : expf(m_prev - m_i); // Check init case
        if (j == 0) alpha = 0.0f; // Force 0 on first step just in case
        
        l_i = alpha * l_prev + sum_exp;

        // --------------------------------
        // 2d. Accumulate O += P * V
        // --------------------------------
        // We need to update acc_o (which holds a part of O row).
        // Current thread `tx` is responsible for `row_id` (0..15).
        // It needs to output D=64 elements. 
        // But we only have 8 threads per row. 
        // So each thread must handle 64 / 8 = 8 elements of D.
        // Let's call them d_out = lane_id * 8 .. lane_id * 8 + 7.
        
        // Rescale existing acc
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            acc_o[k] *= alpha;
        }
        
        // Matmul P(1xBc) * V(BcxD) -> (1xD)
        // My P row is `p_val` (distributed across 8 threads).
        // Wait, `p_val` computed above holds 2 columns per thread.
        // We need the full P row to multiply with V.
        // We don't have the full P row in one thread. We have it distributed.
        // This is tricky with the current mapping.
        
        // Alternative:
        // We computed P distributed.
        // We need output distributed (8 elements per thread).
        // O[r][d_out] += sum_c ( P[r][c] * V[c][d_out] )
        
        // Loop over all columns c=0..15
        for (int c = 0; c < Bc; ++c) {
             // Who has P[r][c]?
             // The thread where (lane_id * 2 + k) == c.
             // lane_id = c / 2. k = c % 2.
             // We can use shuffle to get P[r][c] from the neighbor who has it.
             
             int src_lane = (c / 2);
             int k_idx = c % 2;
             
             // Get the value from the specific lane in my 8-thread group
             // Note: my_p is p_val[k_idx] in src_lane.
             // But shfl doesn't allow picking array indices.
             // We need to broadcast.
             
             // Optimization: Iterate c=0..15 is fine.
             float p_rc = __shfl_sync(0xffffffff, p_val[k_idx], (tx & ~7) + src_lane);
             
             // Now multiply with V[c][d_out..]
             // d_out indices: lane_id*8 + 0..7 (This is MY output responsibility)
             // sV is in shared memory.
             
             int my_d_start = lane_id * 8;
             #pragma unroll
             for (int k = 0; k < 8; ++k) {
                 acc_o[k] += p_rc * sV[c][my_d_start + k];
             }
        }
        __syncthreads();
    }

    // ----------------------------------------------------------------
    // 3. Finalize and Write O
    // ----------------------------------------------------------------
    // O = acc_o / l_i
    
    // Each thread writes its 8 elements for its row.
    // row_id = tx/8.
    // d_start = (tx%8)*8.
    
    int row = tx / 8;
    int col_start = (tx % 8) * 8;
    
    // Destination in Global Memory
    // O_ptr points to the start of this Q-block [0, 0] relative to batch
    // We need row `row` and cols `col_start..col_start+7`.
    
    // O is row-major.
    float inv_l = 1.0f / l_i;
    
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        int d_idx = col_start + k;
        if (d_idx < D) {
            O_ptr[row * D + d_idx] = acc_o[k] * inv_l;
        }
    }
}

void launch_flash_fwd(const void* Q, const void* K, const void* V, void* O, int B, int N, int d, bool is_fp16) {
    if (d != 64) {
        fprintf(stderr, "Error: Only D=64 is supported in this optimized kernel.\n");
        return;
    }
    
    if (is_fp16) {
        fprintf(stderr, "Error: FP16 not yet implemented in this path.\n");
        return;
    }

    dim3 grid(N / Br, B);
    dim3 block(128); 
    // 128 threads perfectly matches our logic:
    // 16 rows * 8 threads/row = 128 threads.
    
    float softmax_scale = 1.0f / sqrtf((float)d);
    
    flash_fwd_kernel_fp32<<<grid, block>>>( 
        (const float*)Q, 
        (const float*)K, 
        (const float*)V, 
        (float*)O, 
        N, softmax_scale
    );
}

} // namespace flash_attn
