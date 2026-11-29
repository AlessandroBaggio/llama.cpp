// Q8_0 -> AIE transport packer for the blk.32 kernels.
//
// GGUF stores Q8_0 as 34-byte blocks: ggml_half d + int8_t qs[32].
// The kernel consumes 288-byte superblocks covering 256 values:
//
//     float   d[8]      32 B   the eight per-32 scales widened to f32
//     int8_t  qs[256]  256 B
//
// The widen happens here, once, on the host. Doing it in the kernel would cost a
// vector op per superblock and buys nothing: ggml_half is exact in f32.
//
// Row layout: superblock s <-> GGUF blocks 8s .. 8s+7. A 2560-value row is 80 GGUF
// blocks (2720 B) and becomes 10 superblocks (2880 B); a 9216-value row is 288
// GGUF blocks (9792 B) and becomes 36 superblocks (10368 B).
//
// Verified byte-exact against the Python reference on real blk.32 rows; see
// experiments/xdna-ffn-attribution-a0/build_q8_0_pack_cases.py.

#pragma once

#include <cstdint>
#include <cstring>

namespace ggml_xdna {

// IEEE binary16 -> binary32, exact for every finite value and for +/-Inf.
// Written out rather than pulled from ggml so this header stays dependency-free,
// the same way ggml-xdna-q8-g64.h does for its quantizer.
inline float fp16_to_fp32(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t man  = h & 0x3FFu;
    uint32_t bits;
    if (exp == 0) {
        if (man == 0) {
            bits = sign;                                  // +/-0
        } else {
            // subnormal: normalise
            uint32_t e = 0, m = man;
            while ((m & 0x400u) == 0) { m <<= 1; ++e; }
            m &= 0x3FFu;
            bits = sign | ((127 - 15 - e + 1) << 23) | (m << 13);
        }
    } else if (exp == 0x1Fu) {
        bits = sign | 0x7F800000u | (man << 13);          // Inf / NaN
    } else {
        bits = sign | ((exp - 15 + 127) << 23) | (man << 13);
    }
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

// Pack one Q8_0 row (gguf_blocks * 34 bytes) into the kernel transport
// (gguf_blocks / 8 * 288 bytes). gguf_blocks must be a multiple of 8.
inline void pack_q8_0_row(const uint8_t * src, uint8_t * dst, int64_t gguf_blocks) {
    const int64_t superblocks = gguf_blocks / 8;
    for (int64_t s = 0; s < superblocks; ++s) {
        uint8_t * out = dst + s * 288;
        float * d = reinterpret_cast<float *>(out);
        int8_t * q = reinterpret_cast<int8_t *>(out + 32);
        for (int b = 0; b < 8; ++b) {
            const uint8_t * blk = src + (s * 8 + b) * 34;
            uint16_t h;
            std::memcpy(&h, blk, sizeof(h));              // little-endian
            d[b] = fp16_to_fp32(h);
            std::memcpy(q + b * 32, blk + 2, 32);
        }
    }
}

inline int64_t q8_0_row_bytes(int64_t k) { return (k / 256) * 288; }

} // namespace ggml_xdna
