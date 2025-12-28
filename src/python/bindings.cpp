#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <cuda_runtime.h>
#include "kernels.cuh"

namespace py = pybind11;

// Helper to get raw pointer from PyTorch tensor (via DLPack or similar later, but simple numpy/ptr here)
// Actually, raw pointers are tricky with PyBind without a proper Torch extension setup.
// However, since we are building a standalone cmake project, we might expect the user to pass pointers as Long Integers (common hack) or use Buffer Protocol.
// For this "Groundbreaking" project, we should emulate a PyTorch extension.
// But we don't have LibTorch here.
// Best Approach: Accept integers as pointers (standard ctypes/triton style) or simple numpy arrays if on CPU (but this is CUDA).
// We will expose a function that takes `intptr_t`.

void flash_attn_fwd(
    size_t q_ptr,
    size_t k_ptr,
    size_t v_ptr,
    size_t o_ptr,
    int B, int N, int d,
    bool is_fp16
) {
    flash_attn::launch_flash_fwd(
        reinterpret_cast<void*>(q_ptr),
        reinterpret_cast<void*>(k_ptr),
        reinterpret_cast<void*>(v_ptr),
        reinterpret_cast<void*>(o_ptr),
        B, N, d,
        is_fp16
    );
}

PYBIND11_MODULE(flash_attn_cuda, m) {
    m.doc() = "FlashAttention CUDA Kernel Bindings";

    m.def("flash_attn_fwd", &flash_attn_fwd, 
          "Launch FlashAttention Forward Kernel",
          py::arg("q_ptr"),
          py::arg("k_ptr"),
          py::arg("v_ptr"),
          py::arg("o_ptr"),
          py::arg("B"),
          py::arg("N"),
          py::arg("d"),
          py::arg("is_fp16") = false
    );
}
