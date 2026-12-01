// Q8_G64 host-side activation quantizer.
//
// Matches the byte layout the patched AIE kernels read (see
// docs/xdna/single-xclbin-ffn-design.md):
//
//   struct block_q8_g64 {   // 304 bytes, 4-byte aligned
//       float  d[4];        // one scale per 64 elements
//       int8_t qs[256];
//       int16_t bsums[16];
//   };
//
// The quantizer is verified byte-for-byte against the offline Python reference
// that produced the measured 1.93x accuracy figure, so the host path and the
// kernel agree on the format rather than merely on the intent.
//
// Header-only and free of ggml/XRT dependencies so it can be unit tested on its
// own.
#pragma once

#include <cmath>
#include <cstdint>

namespace ggml_xdna {

inline constexpr int64_t q8_g64_block_bytes      = 304;
inline constexpr int64_t q8_g64_quant_block      = 256;   // Q4_K superblock
inline constexpr int64_t q8_g64_group            = 64;
inline constexpr int64_t q8_g64_groups_per_block = 4;
inline constexpr int64_t q8_g64_qs_offset        = 16;
inline constexpr int64_t q8_g64_bsums_offset     = 272;
inline constexpr int64_t q8_g64_bsums_count      = 16;

// Row size for a K-element activation vector. K must be a multiple of 256,
// which is the Q4_K/Q6_K superblock and the contract every kernel enforces.
inline int64_t q8_g64_row_size(int64_t k) {
    return (k / q8_g64_quant_block) * q8_g64_block_bytes;
}

// Symmetric per-64 quantisation: one scale per 64 values, round-half-to-even,
// clamped to +/-127, plus the per-16 sums the Q4_K minimum term consumes.
inline void quantize_row_q8_g64(const float * x, uint8_t * dst, int64_t k) {
    const int64_t blocks = k / q8_g64_quant_block;
    for (int64_t b = 0; b < blocks; ++b) {
        const float  * xb     = x   + b * q8_g64_quant_block;
        uint8_t      * db     = dst + b * q8_g64_block_bytes;
        float        * scales = reinterpret_cast<float *>(db);
        int8_t       * qs     = reinterpret_cast<int8_t *>(db + q8_g64_qs_offset);
        int16_t      * bsums  = reinterpret_cast<int16_t *>(db + q8_g64_bsums_offset);

        for (int64_t g = 0; g < q8_g64_groups_per_block; ++g) {
            const float * xg = xb + g * q8_g64_group;
            float amax = 0.0f;
            for (int64_t i = 0; i < q8_g64_group; ++i) {
                const float a = std::fabs(xg[i]);
                if (a > amax) amax = a;
            }
            // An all-zero group keeps d = 1 so the kernel never divides or
            // multiplies by zero; every q is 0, so the contribution is 0.
            const float d = amax > 0.0f ? amax / 127.0f : 1.0f;
            scales[g] = d;
            for (int64_t i = 0; i < q8_g64_group; ++i) {
                long q = std::lrintf(xg[i] / d);
                if (q > 127)  q = 127;
                if (q < -127) q = -127;
                qs[g * q8_g64_group + i] = static_cast<int8_t>(q);
            }
        }

        for (int64_t j = 0; j < q8_g64_bsums_count; ++j) {
            int32_t s = 0;
            for (int64_t i = 0; i < 16; ++i) s += qs[j * 16 + i];
            bsums[j] = static_cast<int16_t>(s);
        }
    }
}

} // namespace ggml_xdna
