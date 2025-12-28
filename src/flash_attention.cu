#include "kernels.cuh"
#include <cmath>
#include <cfloat>
#include <cstdio>

// --------------------------------------------------------------------------------
// Constants
// --------------------------------------------------------------------------------
constexpr int D = 64;
constexpr int Br = 16;
constexpr int Bc = 16;

// --------------------------------------------------------------------------------
// Naive Attention (Reference)
// --------------------------------------------------------------------------------
__global__ void naive_attention_kernel(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    float* __restrict__ O,
    int N, int d, float softmax_scale) 
{
    int tx = threadIdx.x;
    int bx = blockIdx.x; 
    int i = blockIdx.y * blockDim.x + tx; 

    if (i >= N) return;

    int batch_offset = bx * N * d;
    const float* q_ptr = Q + batch_offset + i * d;
    const float* k_base = K + batch_offset;
    const float* v_base = V + batch_offset;
    float* o_ptr = O + batch_offset + i * d;

    float max_val = -FLT_MAX;
    for (int j = 0; j < N; ++j) {
        float score = 0.0f;
        for (int t = 0; t < d; ++t) {
            score += q_ptr[t] * k_base[j * d + t];
        }
        score *= softmax_scale;
        if (score > max_val) max_val = score;
    }

    float sum_exp = 0.0f;
    for (int j = 0; j < N; ++j) {
        float score = 0.0f;
        for (int t = 0; t < d; ++t) {
            score += q_ptr[t] * k_base[j * d + t];
        }
        score *= softmax_scale;
        sum_exp += expf(score - max_val);
    }

    for (int t = 0; t < d; ++t) {
        float acc = 0.0f;
        for (int j = 0; j < N; ++j) {
            float score = 0.0f;
            for (int k = 0; k < d; ++k) {
                score += q_ptr[k] * k_base[j * d + k];
            }
            score *= softmax_scale;
            float prob = expf(score - max_val) / sum_exp;
            acc += prob * v_base[j * d + t];
        }
        o_ptr[t] = acc;
    }
}

void launch_naive_attention(const float* Q, const float* K, const float* V, float* O, int B, int N, int d) {
    dim3 grid(B, (N + 255) / 256);
    dim3 block(256);
    float softmax_scale = 1.0f / sqrtf((float)d);
    naive_attention_kernel<<<grid, block>>>(Q, K, V, O, N, d, softmax_scale);
}

// --------------------------------------------------------------------------------
// FlashAttention Kernel
// --------------------------------------------------------------------------------
__global__ void flash_attention_kernel(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    float* __restrict__ O,
    int N, float softmax_scale)
{
    // Shared Memory (Static allocation for D=64, Br=16, Bc=16)
    __shared__ float sQ[Br][D];
    __shared__ float sK[Bc][D];
    __shared__ float sV[Bc][D];
    __shared__ float sS[Br][Bc]; 
    __shared__ float sO[Br][D]; 
    
    // Statistics
    __shared__ float sMax[Br];
    __shared__ float sSum[Br];
    __shared__ float sRowMax[Br]; // Max of current block
    __shared__ float sScale[Br];  // Scaling factor for O

    int tid = threadIdx.x; 
    int bx = blockIdx.x; // Query block
    int by = blockIdx.y; // Batch

    int batch_offset = by * N * D;
    int q_offset = bx * Br; 

    // Initialize sO, sMax, sSum
    // 128 threads -> 8 items per thread for 1024 items
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int idx = tid * 8 + i;
        if (idx < Br * D) ((float*)sO)[idx] = 0.0f;
    }
    if (tid < Br) {
        sMax[tid] = -FLT_MAX;
        sSum[tid] = 0.0f;
    }
    __syncthreads();

    // Load Q once
    const float* Q_base = Q + batch_offset + q_offset * D;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int idx = tid * 8 + i;
        if (idx < Br * D) {
            ((float*)sQ)[idx] = Q_base[idx];
        }
    }
    __syncthreads();

    // Loop over Key/Value blocks
    int num_bc_blocks = (N + Bc - 1) / Bc; 
    for (int j = 0; j < num_bc_blocks; ++j) {
        // Load K, V
        const float* K_base = K + batch_offset + j * Bc * D;
        const float* V_base = V + batch_offset + j * Bc * D;
        
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int idx = tid * 8 + i;
            if (idx < Bc * D) { // Simplified load (no bounds check for N)
                ((float*)sK)[idx] = K_base[idx];
                ((float*)sV)[idx] = V_base[idx];
            }
        }
        __syncthreads();

        // Compute S = Q * K^T
        // Each thread computes 2 elements of S (16x16=256 elements / 128 threads)
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            int idx = 2 * tid + k;
            if (idx < Br * Bc) {
                int r = idx / Bc;
                int c = idx % Bc;
                float sum = 0.0f;
                for (int d = 0; d < D; ++d) {
                    sum += sQ[r][d] * sK[c][d];
                }
                sS[r][c] = sum * softmax_scale;
            }
        }
        __syncthreads();

        // Compute Row Max (Parallelized over rows 0..15)
        if (tid < Br) {
            int r = tid;
            float m = -FLT_MAX;
            for (int c = 0; c < Bc; ++c) {
                if (sS[r][c] > m) m = sS[r][c];
            }
            sRowMax[r] = m;
        }
        __syncthreads();

        // Update Max and Sum and Compute Scale
        if (tid < Br) {
            int r = tid;
            float m_prev = sMax[r];
            float m_curr = sRowMax[r];
            float m_new = fmaxf(m_prev, m_curr);
            
            float s_prev = sSum[r];
            float scale_prev = expf(m_prev - m_new);
            float scale_curr = expf(m_curr - m_new); // This scales exp(S - m_curr)
            
            // We need to compute sum of exp(S - m_new) for current block
            // Which is sum( exp(S - m_curr) * scale_curr )
            // Efficiently: sum( exp(S - m_curr) ) * scale_curr
            float sum_curr = 0.0f;
            for (int c = 0; c < Bc; ++c) {
                sum_curr += expf(sS[r][c] - m_curr);
            }
            
            sSum[r] = s_prev * scale_prev + sum_curr * scale_curr;
            sMax[r] = m_new;
            sScale[r] = scale_prev; // Factor to scale sO
            
            // We can't apply scale_curr to sS here easily because sS is shared.
            // But we can just use (S - m_new) later or (S - m_curr + m_curr - m_new).
        }
        __syncthreads();

        // Update Output Accumulator
        // sO[r][d] = sO[r][d] * sScale[r] + (P * V)[r][d]
        // where P[r][c] = exp(sS[r][c] - m_new)
        // Note: exp(sS - m_new) = exp(sS - m_curr) * exp(m_curr - m_new)
        // Let's compute P on the fly.
        
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            int idx = tid * 8 + k;
            if (idx < Br * D) {
                int r = idx / D;
                int d_idx = idx % D;
                
                float val = 0.0f;
                float m_new = sMax[r]; // Read updated max
                
                for (int c = 0; c < Bc; ++c) {
                    float p = expf(sS[r][c] - m_new);
                    val += p * sV[c][d_idx];
                }
                
                sO[r][d_idx] = sO[r][d_idx] * sScale[r] + val;
            }
        }
        __syncthreads();
    }

    // Write to Global Memory
    // O = sO / sSum
    float* O_base = O + batch_offset + q_offset * D;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int idx = tid * 8 + i;
        if (idx < Br * D) {
            int r = idx / D;
            // int d_idx = idx % D;
            O_base[idx] = sO[r][idx % D] / sSum[r];
        }
    }
}

void launch_flash_attention(const float* Q, const float* K, const float* V, float* O, int B, int N, int d) {
    // Grid: (N/Br, B, 1)
    dim3 grid(N / Br, B); 
    dim3 block(128);
    float softmax_scale = 1.0f / sqrtf((float)d);
    
    // Check constraints
    if (d != D) {
        printf("FlashAttention only supports D=64\n");
        return;
    }
    if (N % Br != 0 || N % Bc != 0) {
        printf("FlashAttention requires N to be a multiple of %d and %d\n", Br, Bc);
        return;
    }

    flash_attention_kernel<<<grid, block>>>(Q, K, V, O, N, softmax_scale);
}
