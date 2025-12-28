#pragma once

#include <cuda_runtime.h>
#include <iostream>
#include <vector>
#include <random>
#include <cmath>

#define CHECK_CUDA(func)                                                       \
  {\
    cudaError_t status = (func);                                               \
    if (status != cudaSuccess) {                                               \
      std::cerr << "CUDA Error at line " << __LINE__ << ": "                   \
                << cudaGetErrorString(status) << std::endl;                    \
      std::exit(EXIT_FAILURE);                                                 \
    }                                                                          \
  }

#define CHECK_LAST_CUDA_ERROR()                                                \
  {\
    cudaError_t status = cudaGetLastError();                                   \
    if (status != cudaSuccess) {                                               \
      std::cerr << "CUDA Error at line " << __LINE__ << ": "                   \
                << cudaGetErrorString(status) << std::endl;                    \
      std::exit(EXIT_FAILURE);                                                 \
    }                                                                          \
  }

// Helper to fill a float array with random numbers
inline void randomize_matrix(float *mat, int N) {
  std::random_device rd;
  std::mt19937 gen(rd());
  std::uniform_real_distribution<float> dist(0.0f, 1.0f);
  for (int i = 0; i < N; ++i) {
    mat[i] = dist(gen);
  }
}

// Helper to verify results
inline bool verify_results(float *mat1, float *mat2, int N, float tol = 1e-4f) {
  for (int i = 0; i < N; ++i) {
    if (std::abs(mat1[i] - mat2[i]) > tol) {
      std::cerr << "Mismatch at index " << i << ": " << mat1[i] << " vs "
                << mat2[i] << std::endl;
      return false;
    }
  }
  return true;
}
