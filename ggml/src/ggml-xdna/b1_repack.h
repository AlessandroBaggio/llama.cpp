// Undo ggml's Q4_K repack, so the route can read a weight that GGML_CPU_REPACK=ON rewrote.
//
// With repacking on, the CPU buffer type rewrites a weight in place into block_q4_Kx8: eight rows
// interleaved per block. ggml cannot read it back -- the repack buffer sets get_tensor = nullptr --
// and no other backend handles the layout, so this is the only way to recover the plain blocks.
//
// The layout and its inverse were derived and checked byte-exact against both forms of six real
// tensors (plain from the GGUF, repacked from a REPACK=ON run). See repack_inverse.py in
// experiments/xdna-gemm-paper and STATE.md for the derivation and the failure that localised it:
// in the second half a byte holds (high 2 bits of scale(sub i) << 4) | (low 4 bits of scale(sub i+4)).
//
// Only Q4_K is inverted here. Q6_K and Q8_0 have their own interleaved blocks; until they are done
// the route refuses them explicitly rather than dequantising the wrong bytes.

#ifndef B1_REPACK_H
#define B1_REPACK_H

#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace b1 {

constexpr size_t kQ4KBlock    = 144;    // block_q4_K
constexpr size_t kQ4Kx8Block  = 1152;   // block_q4_Kx8 = 8 x block_q4_K
constexpr int64_t kQK_K       = 256;

// true when this tensor's buffer is the CPU repack one. The name is the only handle ggml exposes
// from outside the CPU DLL, and it is what the XDNA_B1_WHY log prints.
inline bool is_repacked_buffer(const char * buffer_name) {
    return buffer_name != nullptr && std::string(buffer_name).find("REPACK") != std::string::npos;
}

// block_q4_Kx8 stream -> block_q4_K stream. Returns false for a type this does not handle.
inline bool unpack_q4_Kx8(const uint8_t * src, int64_t nrows, int64_t k, std::vector<uint8_t> & out) {
    if (nrows % 8 != 0 || k % kQK_K != 0) {
        return false;
    }
    const int64_t nblocks = k / kQK_K;
    out.assign(static_cast<size_t>(nrows * nblocks) * kQ4KBlock, 0);

    for (int64_t b = 0; b < nrows / 8; ++b) {
        for (int64_t x = 0; x < nblocks; ++x) {
            const uint8_t * blk = src + static_cast<size_t>(b * nblocks + x) * kQ4Kx8Block;
            const uint8_t * d    = blk;            // 16 B: 8 x ggml_half
            const uint8_t * dmin = blk + 16;       // 16 B
            const uint8_t * sc   = blk + 32;       // 96 B
            const uint8_t * qs   = blk + 128;      // 1024 B

            for (int j = 0; j < 8; ++j) {
                uint8_t * o = out.data() + static_cast<size_t>((b * 8 + j) * nblocks + x) * kQ4KBlock;
                std::memcpy(o, d + j * 2, 2);
                std::memcpy(o + 2, dmin + j * 2, 2);

                // quants: out.qs[i*I] held row i%8, chunk i//8
                for (int i = 0; i < kQK_K * 4 / 8; ++i) {
                    if (i % 8 == j) {
                        std::memcpy(o + 16 + (i / 8) * 8, qs + i * 8, 8);
                    }
                }

                uint8_t q[12] = {0};
                for (int i = 0; i < 4; ++i) {
                    const uint8_t * h0 = sc + i * 12;
                    const uint8_t * h1 = sc + 48 + i * 12;
                    uint8_t s2, m2;
                    if (j < 4) {
                        q[i]     = h0[j] & 63;
                        q[4 + i] = h0[4 + j] & 63;
                        s2 = h1[j] & 63;
                        m2 = h1[4 + j] & 63;
                    } else {
                        const int kk = j - 4;
                        q[i]     = uint8_t((((h0[kk] >> 6) & 3) << 4) | (h0[8 + kk] & 15));
                        q[4 + i] = uint8_t((((h0[4 + kk] >> 6) & 3) << 4) | ((h0[8 + kk] >> 4) & 15));
                        s2 = uint8_t((((h1[kk] >> 6) & 3) << 4) | (h1[8 + kk] & 15));
                        m2 = uint8_t((((h1[4 + kk] >> 6) & 3) << 4) | ((h1[8 + kk] >> 4) & 15));
                    }
                    // s2 = (high 2 of scale(sub i) << 4) | (low 4 of scale(sub i+4))
                    // m2 = (high 2 of min(sub i)   << 4) | (high 4 of min(sub i+4))
                    q[i]     |= uint8_t(((s2 >> 4) & 3) << 6);
                    q[4 + i] |= uint8_t(((m2 >> 4) & 3) << 6);
                    q[8 + i]  = uint8_t((s2 & 15) | ((m2 & 15) << 4));
                }
                std::memcpy(o + 4, q, 12);
            }
        }
    }
    return true;
}

} // namespace b1

#endif // B1_REPACK_H

