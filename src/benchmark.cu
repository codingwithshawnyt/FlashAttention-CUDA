#include <iostream>
#include <vector>
#include <chrono>
#include <cuda_runtime.h>
#include "kernels.cuh"
#include "utils.cuh"

int main(int argc, char** argv) {
    int B = 16;
    int N = 4096;
    int d = 64; // Must be 64 for our kernel
    
    if (argc > 1) B = atoi(argv[1]);
    if (argc > 2) N = atoi(argv[2]);
    
    std::cout << "FlashAttention Benchmark" << std::endl;
    std::cout << "Batch=" << B << ", SeqLen=" << N << ", HeadDim=" << d << std::endl;
    
    size_t n_elements = B * N * d;
    size_t size_bytes = n_elements * sizeof(float);
    
    float *d_Q, *d_K, *d_V, *d_O;
    CHECK_CUDA(cudaMalloc(&d_Q, size_bytes));
    CHECK_CUDA(cudaMalloc(&d_K, size_bytes));
    CHECK_CUDA(cudaMalloc(&d_V, size_bytes));
    CHECK_CUDA(cudaMalloc(&d_O, size_bytes));
    
    // Initialize with dummy data (doesn't matter for performance)
    // We won't copy from host to save time, just memset or leave garbage
    // (NaNs might slow down some hardware slightly, but usually fine for throughput test)
    // Let's memset to 0 for safety.
    CHECK_CUDA(cudaMemset(d_Q, 0, size_bytes));
    CHECK_CUDA(cudaMemset(d_K, 0, size_bytes));
    CHECK_CUDA(cudaMemset(d_V, 0, size_bytes));
    
    // Warmup
    flash_attn::launch_flash_fwd(d_Q, d_K, d_V, d_O, B, N, d);
    CHECK_CUDA(cudaDeviceSynchronize());
    
    int num_runs = 20;
    cudaEvent_t start, stop;
    CHECK_CUDA(cudaEventCreate(&start));
    CHECK_CUDA(cudaEventCreate(&stop));
    
    CHECK_CUDA(cudaEventRecord(start));
    for (int i = 0; i < num_runs; ++i) {
        flash_attn::launch_flash_fwd(d_Q, d_K, d_V, d_O, B, N, d);
    }
    CHECK_CUDA(cudaEventRecord(stop));
    CHECK_CUDA(cudaEventSynchronize(stop));
    
    float milliseconds = 0;
    CHECK_CUDA(cudaEventElapsedTime(&milliseconds, start, stop));
    float avg_time_ms = milliseconds / num_runs;
    
    // Calculate FLOPs
    // 4 * B * N^2 * d
    double flops = 4.0 * B * (double)N * (double)N * d;
    double gflops = flops / (avg_time_ms * 1e-3) / 1e9;
    
    std::cout << "Average Time: " << avg_time_ms << " ms" << std::endl;
    std::cout << "Throughput:   " << gflops << " GFLOPS" << std::endl;
    
    CHECK_CUDA(cudaFree(d_Q));
    CHECK_CUDA(cudaFree(d_K));
    CHECK_CUDA(cudaFree(d_V));
    CHECK_CUDA(cudaFree(d_O));
    
    return 0;
}
