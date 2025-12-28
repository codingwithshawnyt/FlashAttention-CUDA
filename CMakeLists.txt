cmake_minimum_required(VERSION 3.18)
project(FlashAttentionCUDA LANGUAGES CXX CUDA)

set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CXX_STANDARD 17)

# Set architecture flags - targeting modern GPUs (Volta+)
# You might need to adjust this based on the specific GPU: -arch=sm_XX
if(NOT CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 70 75 80 86 89 90)
endif()

include_directories(include)

# Main executable
add_executable(flash_attention
    src/main.cu
    src/flash_attention.cu
)

# Compiler optimization flags
if(MSVC)
else()
    target_compile_options(flash_attention PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3 -use_fast_math>)
    target_compile_options(flash_attention PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-O3>)
endif()
