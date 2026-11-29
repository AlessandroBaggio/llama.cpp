#pragma once

enum class ggml_backend_xdna_kernel_profile {
    none,
    i16_256,
    q4k_q8k_k2560,
    // W2IN block profile: dedicated slot for the proven real npu1/AIE2
    // W2IN block kernel. It carries a different, smaller ABI than K=2560 and
    // advertises no scheduler ops; it is driven only by the explicit block probe.
    q4k_q8k_w2in_256,
};
