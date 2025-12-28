#include <iostream>
#include <vector>
#include <cmath>
#include <iomanip>
#include <cuda_runtime.h>
#include "kernels.cuh"
#include "utils.cuh"

// Configuration
constexpr int B = 8;     // Batch size
constexpr int N = 1024;  // Sequence length
constexpr int d = 64;    // Head dimension

int main() {
    std::cout << "==================================================" << std::endl;
    std::cout << "   FlashAttention CUDA Implementation Demo" << std::endl;
    std::cout << "==================================================" << std::endl;
    std::cout << "Config: B=" << B << ", N=" << N << ", d=" << d << std::endl;

    size_t size_bytes = B * N * d * sizeof(float);
    size_t num_elements = B * N * d;

    // Allocate Host Memory
    std::vector<float> h_Q(num_elements);
    std::vector<float> h_K(num_elements);
    std::vector<float> h_V(num_elements);
    std::vector<float> h_O_naive(num_elements);
    std::vector<float> h_O_flash(num_elements);

    // Initialize Data
    randomize_matrix(h_Q.data(), num_elements);
    randomize_matrix(h_K.data(), num_elements);
    randomize_matrix(h_V.data(), num_elements);

    // Allocate Device Memory
    float *d_Q, *d_K, *d_V, *d_O_naive, *d_O_flash;
    CHECK_CUDA(cudaMalloc(&d_Q, size_bytes));
    CHECK_CUDA(cudaMalloc(&d_K, size_bytes));
    CHECK_CUDA(cudaMalloc(&d_V, size_bytes));
    CHECK_CUDA(cudaMalloc(&d_O_naive, size_bytes));
    CHECK_CUDA(cudaMalloc(&d_O_flash, size_bytes));

    CHECK_CUDA(cudaMemcpy(d_Q, h_Q.data(), size_bytes, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_K, h_K.data(), size_bytes, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_V, h_V.data(), size_bytes, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemset(d_O_naive, 0, size_bytes));
    CHECK_CUDA(cudaMemset(d_O_flash, 0, size_bytes));

    // ----------------------------------------------------------------
    // Run Naive Attention (Correctness Reference)
    // ----------------------------------------------------------------
    std::cout << "Running Naive Attention..." << std::endl;
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);
    launch_naive_attention(d_Q, d_K, d_V, d_O_naive, B, N, d);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    float ms_naive = 0;
    cudaEventElapsedTime(&ms_naive, start, stop);
    
    CHECK_LAST_CUDA_ERROR();
    CHECK_CUDA(cudaMemcpy(h_O_naive.data(), d_O_naive, size_bytes, cudaMemcpyDeviceToHost));
    std::cout << "Naive Attention Time: " << ms_naive << " ms" << std::endl;


    // ----------------------------------------------------------------
    // Run Flash Attention
    // ----------------------------------------------------------------
    std::cout << "Running Flash Attention..." << std::endl;
    // Warmup
    launch_flash_attention(d_Q, d_K, d_V, d_O_flash, B, N, d);
    
    cudaEventRecord(start);
    launch_flash_attention(d_Q, d_K, d_V, d_O_flash, B, N, d);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    float ms_flash = 0;
    cudaEventElapsedTime(&ms_flash, start, stop);

    CHECK_LAST_CUDA_ERROR();
    CHECK_CUDA(cudaMemcpy(h_O_flash.data(), d_O_flash, size_bytes, cudaMemcpyDeviceToHost));
    std::cout << "Flash Attention Time: " << ms_flash << " ms" << std::endl;

    // ----------------------------------------------------------------
    // Verification
    // ----------------------------------------------------------------
    std::cout << "Verifying results..." << std::endl;
    if (verify_results(h_O_naive.data(), h_O_flash.data(), num_elements, 1e-3f)) {
        std::cout << "SUCCESS: Results match!" << std::endl;
    } else {
        std::cout << "FAILURE: Results mismatch!" << std::endl;
    }

    // ----------------------------------------------------------------
    // Performance Analysis
    // ----------------------------------------------------------------
    double flops = 4.0 * B * N * N * d;
    double gflops_naive = (flops / (ms_naive / 1000.0)) / 1e9;
    double gflops_flash = (flops / (ms_flash / 1000.0)) / 1e9;

    std::cout << "Performance:" << std::endl;
    std::cout << "Naive GFLOPS: " << gflops_naive << std::endl;
    std::cout << "Flash GFLOPS: " << gflops_flash << std::endl;
    std::cout << "Speedup: " << ms_naive / ms_flash << "x" << std::endl;

    // Cleanup
    cudaFree(d_Q);
    cudaFree(d_K);
    cudaFree(d_V);
    cudaFree(d_O_naive);
    cudaFree(d_O_flash);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    return 0;
}
