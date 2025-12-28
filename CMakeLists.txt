cmake_minimum_required(VERSION 3.18)
project(FlashAttentionCUDA LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_ARCHITECTURES 80 86 89 90) # Ampere, Ada, Hopper

# Optimization flags
if(MSVC)
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} /O2")
else()
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O3 -march=native")
    set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -O3 --use_fast_math --ptxas-options=-v -lineinfo")
endif()

# Include directories
include_directories(include)

# -------------------------------------------------------------------------
# Dependencies
# -------------------------------------------------------------------------
include(FetchContent)

# Pybind11 for Python bindings
FetchContent_Declare(
  pybind11
  GIT_REPOSITORY https://github.com/pybind/pybind11.git
  GIT_TAG        v2.11.1
)
FetchContent_MakeAvailable(pybind11)

# GoogleTest for Unit Testing
FetchContent_Declare(
  googletest
  GIT_REPOSITORY https://github.com/google/googletest.git
  GIT_TAG        v1.14.0
)
# For Windows: Prevent overriding the parent project's compiler/linker settings
set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(googletest)

# -------------------------------------------------------------------------
# Library (The Core)
# -------------------------------------------------------------------------
# We separate the CUDA kernels into a static library
add_library(flash_attn_lib STATIC
    src/kernels/flash_fwd_kernel.cu
)
target_link_libraries(flash_attn_lib PUBLIC cuda)

# -------------------------------------------------------------------------
# Python Bindings
# -------------------------------------------------------------------------
# This creates a .so/.pyd file importable in Python
pybind11_add_module(flash_attn_cuda
    src/python/bindings.cpp
)
target_link_libraries(flash_attn_cuda PRIVATE flash_attn_lib)

# -------------------------------------------------------------------------
# Benchmark Tool
# -------------------------------------------------------------------------
add_executable(benchmark
    src/benchmark.cu
)
target_link_libraries(benchmark PRIVATE flash_attn_lib)

# -------------------------------------------------------------------------
# C++ Unit Tests
# -------------------------------------------------------------------------
enable_testing()

add_executable(unit_tests
    tests/test_flash_attn.cpp
)
target_link_libraries(unit_tests 
    PRIVATE 
    flash_attn_lib 
    GTest::gtest_main
)

add_test(NAME FlashAttentionTests COMMAND unit_tests)