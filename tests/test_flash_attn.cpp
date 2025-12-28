#include <gtest/gtest.h>
#include <cuda_runtime.h>
#include <cmath>
#include <vector>
#include <random>
#include <iostream>
#include "kernels.cuh"

// --------------------------------------------------------------------------------
// CPU Reference Implementation
// --------------------------------------------------------------------------------
void cpu_attention(const float* Q, const float* K, const float* V, float* O, int B, int N, int d) {
    float scale = 1.0f / sqrtf((float)d);
    
    for (int b = 0; b < B; ++b) {
        for (int i = 0; i < N; ++i) {
            int offset = b * N * d;
            const float* q_vec = Q + offset + i * d;
            
            // Compute scores
            std::vector<float> scores(N);
            float max_score = -1e9;
            
            for (int j = 0; j < N; ++j) {
                const float* k_vec = K + offset + j * d;
                float val = 0.0f;
                for (int k = 0; k < d; ++k) {
                    val += q_vec[k] * k_vec[k];
                }
                scores[j] = val * scale;
                if (scores[j] > max_score) max_score = scores[j];
            }
            
            // Softmax
            float sum_exp = 0.0f;
            for (int j = 0; j < N; ++j) {
                scores[j] = expf(scores[j] - max_score);
                sum_exp += scores[j];
            }
            
            // Weighted sum
            float* o_vec = O + offset + i * d;
            for (int k = 0; k < d; ++k) {
                float val = 0.0f;
                for (int j = 0; j < N; ++j) {
                    const float* v_vec = V + offset + j * d;
                    val += (scores[j] / sum_exp) * v_vec[k];
                }
                o_vec[k] = val;
            }
        }
    }
}

// --------------------------------------------------------------------------------
// Test Fixture
// --------------------------------------------------------------------------------
class FlashAttentionTest : public ::testing::Test {
protected:
    void SetUp() override {
        // Check for CUDA device
        int count = 0;
        cudaGetDeviceCount(&count);
        if (count == 0) {
            GTEST_SKIP() << "No CUDA device found, skipping tests.";
        }
    }
};

TEST_F(FlashAttentionTest, ForwardPassCorrectness) {
    int B = 2;
    int N = 256; // Multiple of 16
    int d = 64;  // Fixed d=64
    
    size_t size = B * N * d * sizeof(float);
    
    std::vector<float> h_Q(B * N * d);
    std::vector<float> h_K(B * N * d);
    std::vector<float> h_V(B * N * d);
    std::vector<float> h_O_gpu(B * N * d);
    std::vector<float> h_O_cpu(B * N * d);
    
    // Initialize
    std::mt19937 gen(42);
    std::uniform_real_distribution<float> dis(-1.0f, 1.0f);
    for (auto& val : h_Q) val = dis(gen);
    for (auto& val : h_K) val = dis(gen);
    for (auto& val : h_V) val = dis(gen);
    
    // CPU Ref
    cpu_attention(h_Q.data(), h_K.data(), h_V.data(), h_O_cpu.data(), B, N, d);
    
    // GPU Run
    float *d_Q, *d_K, *d_V, *d_O;
    cudaMalloc(&d_Q, size);
    cudaMalloc(&d_K, size);
    cudaMalloc(&d_V, size);
    cudaMalloc(&d_O, size);
    
    cudaMemcpy(d_Q, h_Q.data(), size, cudaMemcpyHostToDevice);
    cudaMemcpy(d_K, h_K.data(), size, cudaMemcpyHostToDevice);
    cudaMemcpy(d_V, h_V.data(), size, cudaMemcpyHostToDevice);
    
    flash_attn::launch_flash_fwd(d_Q, d_K, d_V, d_O, B, N, d, false);
    cudaDeviceSynchronize();
    
    cudaMemcpy(h_O_gpu.data(), d_O, size, cudaMemcpyDeviceToHost);
    
    // Verify
    float max_diff = 0.0f;
    for (size_t i = 0; i < h_O_cpu.size(); ++i) {
        float diff = std::abs(h_O_cpu[i] - h_O_gpu[i]);
        if (diff > max_diff) max_diff = diff;
        // Basic check
        ASSERT_LT(diff, 1e-3) << "Mismatch at index " << i << " CPU: " << h_O_cpu[i] << " GPU: " << h_O_gpu[i];
    }
    std::cout << "Max Difference: " << max_diff << std::endl;
    
    cudaFree(d_Q);
    cudaFree(d_K);
    cudaFree(d_V);
    cudaFree(d_O);
}
