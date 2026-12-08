// The B1 route's single predicate. Both callers include this file:
//
//   b1_xrt_dispatch.cpp            validates the shape it is asked to launch
//   ggml-xdna.cpp / supports_op    decides which MUL_MAT nodes the route accepts
//
// One definition, two callers, so that "a node the scheduler assigns is a node the
// dispatch accepts" holds by construction instead of by two copies agreeing.
//
// Deliberately free of ggml and of XRT: it must be usable from the standalone runner
// that has no tensors, and testable with nothing but a compiler.

#ifndef B1_SHAPES_H
#define B1_SHAPES_H

#include <cstddef>
#include <cstdint>

struct b1_shape {
    int64_t m;   // rows of the weight matrix
    int64_t k;   // reduction length
    const char * tag;
};

// the four artifact pairs in aot/b1/, see AOT-MANIFEST.md
static const struct b1_shape b1_shapes[] = {
    { 9216, 2560, "ffn_gate"  },   // and ffn_up, same pair
    { 2560, 9216, "ffn_down"  },   // tile 32x128x32
    { 8192, 2560, "attn_qkv"  },
    { 4096, 2560, "attn_gate" },
};

#define B1_SHAPE_COUNT 4

// N is compiled into every instruction stream: only the batches we have artifacts for.
// 512 for the prefill set; 64 is the smallest the tile geometry can express (n = 16 x 4 columns,
// and n must be a multiple of 4*t for a bf16 mmul). 256 sits between them so that a prompt tail
// between 105 and 256 rows does not have to be padded up to 512 to be accepted: every rung only
// pays for itself above 0.41 * its own N (2.8 us/row here against 6.8 us/row on the CPU).
// Anything else falls through to the CPU.
#define B1_N 512
#define B1_N_LOW 128    // third stream in the shared engine only
#define B1_N_MID 256
#define B1_N_MIN 64

// the tile geometry, for the K multiple check
#define B1_K_ALIGN 256

// Returns the matching artifact tag, or NULL. This is the whole contract: shape and
// batch. dtypes and contiguity are checked by each caller against its own types,
// because the runner has none.
static inline const char * b1_route_tag(int64_t m, int64_t k, int64_t n) {
    if (n != B1_N && n != B1_N_MID && n != B1_N_LOW && n != B1_N_MIN) {
        return 0;
    }
    if (k % B1_K_ALIGN != 0) {
        return 0;
    }
    for (size_t i = 0; i < B1_SHAPE_COUNT; ++i) {
        if (b1_shapes[i].m == m && b1_shapes[i].k == k) {
            return b1_shapes[i].tag;
        }
    }
    return 0;
}


// Artifact fingerprints, checked when a pair is opened.
//
// Not cryptographic: FNV-1a over the file plus its exact size. That catches the failure mode this
// work has actually met -- a truncated, replaced or wrong-file artifact -- and it does not pretend
// to catch a deliberate substitution, which would need the SHA-256 values already pinned in
// AOT-MANIFEST.md. Upgrade to those if the artifacts ever travel between machines.
//
// The reason this exists: a corrupted instruction stream is not always detected at dispatch. One
// that produces an incomplete command fails loudly (exercised); one that completes while computing
// the wrong product would report success and return garbage. That is the failure this campaign has
// paid for most often -- the one that looks like a pass.
//
// Keyed by (name, N), not by name alone: the same file name exists for each rung, and the byte
// count does not tell them apart -- attn_gate.insts.bin is 51728 B at both 256 and 512, and the
// xclbin is 73070 B at every shape and every rung. Two artifacts of the same name differ by as
// little as 86 bytes, so only the hash distinguishes "the right file" from "a plausible one".
struct b1_artifact_fingerprint {
    const char * name;
    int64_t n;            // the batch this artifact was compiled for
    size_t bytes;
    uint32_t fnv1a;
};

static const struct b1_artifact_fingerprint b1_fingerprints[] = {
    // N = 512, the prefill rung, in aot/b1/
    { "attn_gate.insts.bin",   512,  51728, 0xb60e79a9u },
    { "attn_gate.xclbin",      512,  73070, 0x8dc50e1bu },
    { "attn_qkv.insts.bin",    512, 145424, 0x073bdfbau },
    { "attn_qkv.xclbin",       512,  73070, 0xceb01d98u },
    { "ffn_down.insts.bin",    512,  32336, 0x35314527u },
    { "ffn_down.xclbin",       512,  73070, 0x0955fa57u },
    { "ffn_gate.insts.bin",    512, 163600, 0x49342e55u },
    { "ffn_gate.xclbin",       512,  73070, 0xc38dbdbdu },
    // N = 256, in aot/b1n256/
    { "attn_gate.insts.bin",   256,  51728, 0x4b474735u },
    { "attn_gate.xclbin",      256,  73070, 0x862395c3u },
    { "attn_qkv.insts.bin",    256, 103440, 0x260394f0u },
    { "attn_qkv.xclbin",       256,  73070, 0x492f576bu },
    { "ffn_down.insts.bin",    256,  32336, 0xeae07c63u },
    { "ffn_down.xclbin",       256,  73070, 0x13c0b879u },
    { "ffn_gate.insts.bin",    256, 116368, 0xbe74e183u },
    { "ffn_gate.xclbin",       256,  73070, 0x3ed83210u },
    // N = 64, in aot/b1n64/ -- the batched-decode rung. Note the insts sizes repeat the 256 ones
    // exactly (51728/103440/32336/116368): only the xclbin size differs, and only the hash is
    // reliable for all eight
    { "attn_gate.insts.bin",    64,  51728, 0x4345ec41u },
    { "attn_gate.xclbin",       64,  70508, 0x7238977au },
    { "attn_qkv.insts.bin",     64, 103440, 0x07547b84u },
    { "ffn_gate.xclbin",       512,  71790, 0x1697cb22u },   // parametric + FINISH_EACH_ROW
    { "ffn_gate.insts.bin",    512, 258064, 0xb6be5874u },   // parametric + FINISH_EACH_ROW
    { "attn_gate.xclbin",      512,  71790, 0xffbdceebu },   // parametric
    { "attn_gate.insts.bin",   256,  51728, 0x7dbe8821u },   // parametric
    { "attn_gate.insts.bin",   512,  51728, 0x38c077d9u },   // parametric
    { "ffn_gate.xclbin",       512,  71790, 0x909614b2u },   // parametric
    { "ffn_gate.insts.bin",    256, 163600, 0xd6f1c2adu },   // parametric
    { "attn_qkv.xclbin",       128,  71790, 0xb11faf7bu },   // parametric (aot/b1parqkv)
    { "attn_qkv.insts.bin",    256, 103440, 0xb30c6274u },   // parametric
    { "attn_qkv.insts.bin",    512, 103440, 0x7d94fbd4u },   // parametric
    { "attn_qkv.xclbin",        64,  70508, 0xda156100u },
    { "ffn_down.insts.bin",     64,  32336, 0xee8be2f7u },
    { "ffn_down.xclbin",        64,  70508, 0x918275e5u },
    { "ffn_down.xclbin",       128,  71790, 0xa4ca4ab5u },   // parametric (aot/b1param)
    { "ffn_gate.insts.bin",     64, 116368, 0x4ea42bdfu },
    { "ffn_gate.xclbin",        64,  70508, 0x82705402u },
    // N = 128, aot/b1n128 -- the small-server rung. One rung at a time: mixing 512 and 128
    // would need eight contexts, which the device refuses.
    { "attn_gate.insts.bin", 128, 51728, 0xc4ecf5c5u },
    { "attn_gate.xclbin", 128, 73070, 0xfa4526a9u },
    { "attn_qkv.insts.bin", 128, 103440, 0x37ccc470u },
    { "attn_qkv.xclbin", 128, 73070, 0x3cd65ea8u },
    { "ffn_down.insts.bin", 128, 32336, 0x2060d02bu },
    { "ffn_down.insts.bin", 128, 32336, 0xa26ce8ebu },   // parametric (aot/b1param)
    { "ffn_down.xclbin", 128, 73070, 0xbd2dc539u },
    { "ffn_gate.insts.bin", 128, 116368, 0x761ff843u },
    { "ffn_gate.xclbin", 128, 73070, 0x4b7825c8u },
};

#define B1_FINGERPRINT_COUNT (sizeof(b1_fingerprints)/sizeof(b1_fingerprints[0]))

static inline uint32_t b1_fnv1a(const void * data, size_t bytes) {
    const unsigned char * p = (const unsigned char *) data;
    uint32_t h = 0x811c9dc5u;
    for (size_t i = 0; i < bytes; ++i) {
        h ^= p[i];
        h = (h * 0x01000193u) & 0xffffffffu;
    }
    return h;
}

// the basename, so that a path from any directory compares against the pinned names
static inline const char * b1_basename(const char * name) {
    const char * base = name;
    for (const char * p = name; *p != '\0'; ++p) {
        if (*p == '/' || *p == '\\') {
            base = p + 1;
        }
    }
    return base;
}

static inline int b1_name_matches(const char * a, const char * b) {
    while (*a != '\0' && *a == *b) { ++a; ++b; }
    return *a == '\0' && *b == '\0';
}

// is this file name pinned for any rung at all? separates "unknown artifact" from "wrong bytes"
static inline int b1_fingerprint_named(const char * name) {
    if (name == NULL) {
        return 0;
    }
    const char * base = b1_basename(name);
    for (size_t i = 0; i < B1_FINGERPRINT_COUNT; ++i) {
        if (b1_name_matches(b1_fingerprints[i].name, base)) {
            return 1;
        }
    }
    return 0;
}

// true when some pinned rung of this name has exactly these bytes. The caller does not know which
// N it opened (the engine cache does, the file does not), so the hash decides, not a lookup key.
static inline int b1_fingerprint_matches(const char * name, size_t bytes, uint32_t fnv1a) {
    if (name == NULL) {
        return 0;
    }
    const char * base = b1_basename(name);
    for (size_t i = 0; i < B1_FINGERPRINT_COUNT; ++i) {
        if (b1_name_matches(b1_fingerprints[i].name, base) &&
            b1_fingerprints[i].bytes == bytes &&
            b1_fingerprints[i].fnv1a == fnv1a) {
            return 1;
        }
    }
    return 0;
}

// the pinned size for a name at a given rung, or 0 when that pair is not pinned
static inline size_t b1_fingerprint_bytes(const char * name, int64_t n) {
    if (name == NULL) {
        return 0;
    }
    const char * base = b1_basename(name);
    for (size_t i = 0; i < B1_FINGERPRINT_COUNT; ++i) {
        if (b1_fingerprints[i].n == n && b1_name_matches(b1_fingerprints[i].name, base)) {
            return b1_fingerprints[i].bytes;
        }
    }
    return 0;
}

// Shared prefill fixtures (aot/b1shared): 512 and 256 in one hardware context per shape.
//
// ffn_down was recompiled for this route -- its xclbin is 71790 B where the standard one is 73070,
// and both of its instruction streams differ, because the shared worker consumes a single output
// tile and lets the DMA stream set the count (see shared_down in gemm_paper.py). The other three
// shapes reuse the standard artifacts byte for byte, and are repeated here anyway: this table must
// not accept the standard ffn_down pair, so the route needs its own complete set.
struct b1_shared_fingerprint {
    const char * name;
    int64_t n;
    size_t bytes;
    uint32_t fnv1a;
};

static const struct b1_shared_fingerprint b1_shared_fingerprints[] = {
    { "attn_gate.xclbin",    512,  73070, 0x8dc50e1bu },
    { "attn_gate.insts.bin", 512,  51728, 0xb60e79a9u },
    { "attn_qkv.xclbin",     512,  73070, 0xceb01d98u },
    { "attn_qkv.insts.bin",  512, 145424, 0x073bdfbau },
    { "ffn_down.xclbin",     512,  71790, 0xa4ca4ab5u },
    { "ffn_down.insts.bin",  512,  32336, 0x7317d957u },
    { "ffn_gate.xclbin",     512,  73070, 0xc38dbdbdu },
    { "ffn_gate.insts.bin",  512, 163600, 0x49342e55u },
    { "attn_gate.insts.bin", 256,  51728, 0x4b474735u },
    { "attn_qkv.insts.bin",  256, 103440, 0x260394f0u },
    { "ffn_down.insts.bin",  256,  32336, 0x4eac792fu },
    { "ffn_gate.insts.bin",  256, 116368, 0xbe74e183u },
    { "ffn_gate.xclbin",     512,  72814, 0x0ab115f3u }, // m64
    { "ffn_gate.insts.bin",  512, 129040, 0x0c97f3c7u }, // m64
    { "ffn_gate.insts.bin",  256,  81808, 0xb129c4e7u }, // m64

};

#define B1_SHARED_FINGERPRINT_COUNT (sizeof(b1_shared_fingerprints)/sizeof(b1_shared_fingerprints[0]))

static const struct b1_shared_fingerprint b1_shared_128_fingerprints[] = {
    { "attn_qkv.xclbin", 512, 72814, 0xa7e9343du },
    { "attn_qkv.insts.bin", 512, 51728, 0x4d6886e9u },
    { "attn_qkv.insts.bin", 256, 51728, 0xd5d53629u },
    { "attn_qkv.insts.bin", 128, 51728, 0x495b16cdu },
    { "attn_gate.xclbin", 512, 72814, 0x042c2734u },
    { "attn_gate.insts.bin", 512, 25872, 0x23a09dd5u },
    { "attn_gate.insts.bin", 256, 25872, 0x99246445u },
    { "attn_gate.insts.bin", 128, 25872, 0x5b8afb09u },
    { "ffn_down.xclbin", 512, 73070, 0xac811a65u },
    { "ffn_down.insts.bin", 512, 32336, 0x7317d957u },
    { "ffn_down.insts.bin", 256, 32336, 0x4eac792fu },
    { "ffn_down.insts.bin", 128, 32336, 0xa26ce8ebu },
    { "ffn_gate.xclbin", 512, 72814, 0x62418c0fu },
    { "ffn_gate.insts.bin", 512, 129040, 0x0c97f3c7u },
    { "ffn_gate.insts.bin", 256, 81808, 0xb129c4e7u },
    { "ffn_gate.insts.bin", 128, 58192, 0x9d25c913u },
};

// true when THIS shared fixture, at THIS rung, has exactly these bytes
static const struct b1_shared_fingerprint b1_shared_down_pair_fingerprints[] = {
    { "ffn_down.xclbin", 512, 73070, 0x595a910du },
    { "ffn_down.insts.bin", 512, 32336, 0x236b52e7u },
    { "ffn_down.insts.bin", 256, 32336, 0x9f4d2fcfu },
    { "ffn_down.insts.bin", 128, 32336, 0x9eb5cfebu },
};
static inline int b1_shared_fingerprint_matches(const char * name, size_t bytes, uint32_t fnv1a, int64_t n, int with_128, int paired_down) {
    if (name == NULL) {
        return 0;
    }
    const char * base = b1_basename(name);
    const struct b1_shared_fingerprint * table = paired_down ? b1_shared_down_pair_fingerprints
        : with_128 ? b1_shared_128_fingerprints : b1_shared_fingerprints;
    const size_t count = paired_down ? sizeof(b1_shared_down_pair_fingerprints) / sizeof(*table)
        : with_128 ? sizeof(b1_shared_128_fingerprints) / sizeof(*table) : B1_SHARED_FINGERPRINT_COUNT;
    for (size_t i = 0; i < count; ++i) {
        if (table[i].n == n && table[i].bytes == bytes && table[i].fnv1a == fnv1a &&
            b1_name_matches(table[i].name, base)) {
            return 1;
        }
    }
    return 0;
}

#endif // B1_SHAPES_H
