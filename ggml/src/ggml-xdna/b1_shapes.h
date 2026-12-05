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
// and n must be a multiple of 4*t for a bf16 mmul). Anything else falls through to the CPU.
#define B1_N 512
#define B1_N_MIN 64

// the tile geometry, for the K multiple check
#define B1_K_ALIGN 256

// Returns the matching artifact tag, or NULL. This is the whole contract: shape and
// batch. dtypes and contiguity are checked by each caller against its own types,
// because the runner has none.
static inline const char * b1_route_tag(int64_t m, int64_t k, int64_t n) {
    if (n != B1_N && n != B1_N_MIN) {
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
struct b1_artifact_fingerprint {
    const char * name;
    size_t bytes;
    uint32_t fnv1a;
};

static const struct b1_artifact_fingerprint b1_fingerprints[] = {
    { "attn_gate.insts.bin",    51728, 0xb60e79a9u },
    { "attn_gate.xclbin",       73070, 0x8dc50e1bu },
    { "attn_qkv.insts.bin",    145424, 0x073bdfbau },
    { "attn_qkv.xclbin",        73070, 0xceb01d98u },
    { "ffn_down.insts.bin",     32336, 0x35314527u },
    { "ffn_down.xclbin",        73070, 0x0955fa57u },
    { "ffn_gate.insts.bin",    163600, 0x49342e55u },
    { "ffn_gate.xclbin",        73070, 0xc38dbdbdu },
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

// returns the fingerprint for a file name, or NULL when the name is not pinned
static inline const struct b1_artifact_fingerprint * b1_fingerprint_of(const char * name) {
    if (name == NULL) {
        return NULL;
    }
    const char * base = name;
    for (const char * p = name; *p != '\0'; ++p) {
        if (*p == '/' || *p == '\\') {
            base = p + 1;
        }
    }
    for (size_t i = 0; i < B1_FINGERPRINT_COUNT; ++i) {
        const char * a = b1_fingerprints[i].name;
        const char * b = base;
        while (*a != '\0' && *a == *b) { ++a; ++b; }
        if (*a == '\0' && *b == '\0') {
            return &b1_fingerprints[i];
        }
    }
    return NULL;
}
#endif // B1_SHAPES_H
