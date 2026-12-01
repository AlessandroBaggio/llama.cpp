#pragma once
// Q8_G64 quantiser: 4 x float32 scales per 256-element block, 304 B per block.
//
// Derived from experiments/xdna-ffn-attribution-a0/q8g64_kernel_emulation.py
// (quantize_q8g64), whose packing produced nrmse 3.020641e-05 against the GGUF
// oracle and was validated on silicon through @run_GATE_UP_M9216.
//
// Layout of one 304-byte block, matching the Python packer byte for byte:
//     0   ..  16   4 x float32 d, one scale per 64-element group
//    16   .. 272   256 x int8 q
//   272   .. 304    16 x int16 block sums, over 16-element slices of the 256
//
// No ggml dependency: this header compiles standalone so the byte-identity test
// does not need the backend.

#include <cmath>
#include <cstdint>

namespace ggml_xdna {

constexpr int Q8G64_QK     = 256;
constexpr int Q8G64_GROUP  = 64;
constexpr int Q8G64_GROUPS = 4;
constexpr int Q8G64_SUMS   = 16;
constexpr int Q8G64_BLOCK  = 304;   // 16 + 256 + 32

inline void quantize_row_q8_g64(const float * x, void * dst, int64_t k) {
    auto * out = static_cast<uint8_t *>(dst);
    const int64_t blocks = k / Q8G64_QK;
    for (int64_t b = 0; b < blocks; ++b) {
        const float * v = x + b * Q8G64_QK;
        uint8_t * blk = out + b * Q8G64_BLOCK;
        float   * d    = reinterpret_cast<float   *>(blk);
        int8_t  * q    = reinterpret_cast<int8_t  *>(blk + 16);
        int16_t * sums = reinterpret_cast<int16_t *>(blk + 272);
        for (int g = 0; g < Q8G64_GROUPS; ++g) {
            const float * vg = v + g * Q8G64_GROUP;
            float amax = 0.0f;
            for (int i = 0; i < Q8G64_GROUP; ++i) {
                const float a = std::fabs(vg[i]);
                if (a > amax) amax = a;
            }
            const float scale = amax > 0.0f ? amax / 127.0f : 1.0f;
            d[g] = scale;
            for (int i = 0; i < Q8G64_GROUP; ++i) {
                int32_t r = static_cast<int32_t>(std::lrint(vg[i] / scale));
                if (r >   127) r =   127;
                if (r <  -127) r =  -127;
                q[g * Q8G64_GROUP + i] = static_cast<int8_t>(r);
            }
        }
        for (int j = 0; j < Q8G64_SUMS; ++j) {
            int32_t s = 0;
            for (int i = 0; i < 16; ++i) s += q[j * 16 + i];
            sums[j] = static_cast<int16_t>(s);
        }
    }
}

} // namespace ggml_xdna
