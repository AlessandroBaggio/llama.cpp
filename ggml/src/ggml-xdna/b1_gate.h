// The B1 route gate, as the single definition both the self-test and ggml-xdna.cpp use.
//
// Shape and batch come from b1_shapes.h, which the standalone AOT driver also includes. That is
// the point: a node the scheduler assigns and a shape the runner launches are accepted by one
// predicate, so they cannot drift.
//
// The route is opt-in. Nothing changes in the backend unless GGML_XDNA_B1 is set, which is what
// keeps the original weights and the CPU fallback intact while this is being brought up.
//
// The weight types are the ones the model really carries, read from Qwen3.5-4B-Q4_K_M.gguf:
// attn_qkv on layer 0 is Q6_K, attn_gate on layer 0 is Q4_K, attn_q is Q8_0. A gate that accepted
// only Q4_K would have refused the attention route entirely.

#ifndef B1_GATE_H
#define B1_GATE_H

#include "ggml.h"
#include "b1_shapes.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <string>

// A weight whose buffer is the CPU repack one is not row-contiguous any more: ggml interleaved
// eight rows per block in place. The route can still read it -- b1_repack.h undoes the layout --
// so the contiguity requirement is replaced by that knowledge, not dropped.
static inline bool ggml_xdna_b1_is_repacked(const ggml_tensor * w) {
    if (w == NULL || w->buffer == NULL) {
        return false;
    }
    const char * name = ggml_backend_buffer_name(w->buffer);
    return name != NULL && std::string(name).find("REPACK") != std::string::npos;
}

// opt-in, default off: an unset variable must behave exactly like the build before this file
static inline bool ggml_xdna_b1_enabled(void) {
    const char * v = std::getenv("GGML_XDNA_B1");
    return v != nullptr && v[0] != '\0' && v[0] != '0';
}

// the quant types the route can dequantise row by row; the dispatch picks the dequantiser from
// this, the same way it picks the artifact from the shape
static inline bool ggml_xdna_b1_weight_type_ok(enum ggml_type t) {
    return t == GGML_TYPE_Q4_K || t == GGML_TYPE_Q6_K || t == GGML_TYPE_Q8_0;
}
// f32 -> bf16, round to nearest even. One definition, shared with the standalone benches that
// proved the bytes match the staged path. Truncation would differ in the low bit.
static inline uint16_t ggml_xdna_b1_f32_to_bf16(float v) {
    uint32_t u;
    memcpy(&u, &v, sizeof(u));
    if ((u & 0x7fffffffu) > 0x7f800000u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);   // quiet NaN
    }
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return static_cast<uint16_t>(u >> 16);
}


// what the dispatch needs to know, answered by the same predicate that decided to accept
struct ggml_xdna_b1_route {
    const char * tag;    // which artifact pair, from b1_shapes.h
    bool act_f32;        // activations arrive as F32 and must be converted per call
};

static inline bool ggml_xdna_b1_shared_enabled() {
    const char * value = std::getenv("GGML_XDNA_B1_SHARED_512_256");
    return value != nullptr && value[0] == '1' && value[1] == '\0';
}
static inline int64_t ggml_xdna_b1_artifact_n(int64_t n) {
    // 128 is not free: a graph that also has 512 chunks needs a second engine per shape, i.e.
    // eight contexts, and the device refuses the sixth (measured: a 585-token prompt aborted at
    // llama_decode ret=-3). So it is opt-in, for runs that keep every ubatch at or below 128.
    const char * rung128 = std::getenv("GGML_XDNA_B1_RUNG128");
    const bool want128 = rung128 != nullptr && rung128[0] == '1';
    if (ggml_xdna_b1_shared_enabled()) {
        // 512 and 256 are the two streams the shared engine carries. 128 would need a third
        // stream from an image the shared kernel does not serve, so it stays out unless asked.
        return n == B1_N || n == B1_N_MID || (want128 && n == B1_N_LOW) ? n : 0;
    }
    // the "off" arm of the A/B: without it the ladder would make the padding gain unmeasurable
    // with the same invocation it was measured with, since the gate now always accepts the tail
    const char * nopad = std::getenv("GGML_XDNA_B1_NOPAD");
    if (nopad != nullptr && nopad[0] == '1') {
        return n;
    }
    // The smallest rung that covers n, but only above that rung's break-even: a rung of A rows
    // pays for itself above N > 0.41*A, measured 2.8 us/row here against 6.8 us/row on the CPU.
    // Below it the node is better left to the CPU, which happens by returning n unchanged -- no
    // rung equals it, so the gate refuses and the CPU runs the real rows instead of the padded ones.
    static const int64_t rungs[] = { B1_N_MIN, B1_N_LOW, B1_N_MID, B1_N };
    for (size_t i = 0; i < sizeof(rungs)/sizeof(rungs[0]); ++i) {
        if (rungs[i] == B1_N_LOW && !want128) {
            continue;
        }
        if (n <= rungs[i]) {
            return n > (rungs[i] * 41) / 100 ? rungs[i] : -1;
        }
    }
    return -1;
}
// Answers whether the route can run this node, and fills `out` when it can.
static inline bool ggml_xdna_b1_route_of(const ggml_tensor * op, ggml_xdna_b1_route * out) {
    if (op->op != GGML_OP_MUL_MAT) {
        return false;
    }
    const ggml_tensor * w = op->src[0];   // weights, (M, K), quantised in the model
    const ggml_tensor * a = op->src[1];   // activations, (N, K), whatever the graph hands
    const ggml_tensor * d = op;           // (M, N), f32

    if (w == NULL || a == NULL) {
        return false;
    }
    if (!ggml_xdna_b1_weight_type_ok(w->type)) {
        return false;
    }
    // activations: bf16 as-is, or f32 converted per call. Anything else is refused rather than
    // converted, because an unlisted type means the graph changed shape on us.
    if (a->type != GGML_TYPE_BF16 && a->type != GGML_TYPE_F32) {
        return false;
    }
    if (d->type != GGML_TYPE_F32) {
        return false;
    }
    // Scheduling runs before buffer allocation; dispatch validates the actual buffers.
    // the buffers travel as plain rows: a view or a permute would be copied linearly
    // and silently produce wrong numbers
    if (!(ggml_is_contiguous(w) || ggml_xdna_b1_is_repacked(w)) ||
        !ggml_is_contiguous(a) || !ggml_is_contiguous(d)) {
        return false;
    }
    // K must agree between the two operands before the shape table means anything
    if (a->ne[0] != w->ne[0]) {
        return false;
    }
    // no extra batch dimensions, and the output must have as many rows as the weights
    if (w->ne[2] != 1 || w->ne[3] != 1 || a->ne[2] != 1 || a->ne[3] != 1 ||
        d->ne[2] != 1 || d->ne[3] != 1 || d->ne[0] != w->ne[1]) {
        return false;
    }
    // shape and batch, from the one table
    const char * tag = b1_route_tag(w->ne[1], w->ne[0], ggml_xdna_b1_artifact_n(d->ne[1]));
    if (tag == NULL || a->ne[1] != d->ne[1]) {
        return false;
    }
    if (out != NULL) {
        out->tag = tag;
        out->act_f32 = (a->type == GGML_TYPE_F32);
    }
    return true;
}


// Why a node was refused. Same checks, in the same order, returning the first failing one.
//
// A gate that says "no" without saying why cost half a day twice: once with GGML_CPU_REPACK=ON
// (coverage fell 152 -> 44 silently) and once with llama-server's N=1 graphs. Call this only when
// a diagnostic is armed; the hot path does not pay for it.
static inline const char * ggml_xdna_b1_refusal(const ggml_tensor * op) {
    if (op->op != GGML_OP_MUL_MAT)              return "not a MUL_MAT";
    const ggml_tensor * w = op->src[0];
    const ggml_tensor * a = op->src[1];
    if (w == NULL || a == NULL)                 return "null operand";
    if (!ggml_xdna_b1_weight_type_ok(w->type))  return "weight type not Q4_K/Q6_K/Q8_0";
    if (a->type != GGML_TYPE_BF16 &&
        a->type != GGML_TYPE_F32)               return "activation type not BF16/F32";
    if (op->type != GGML_TYPE_F32)              return "output type not F32";
    if (!ggml_is_contiguous(w) ||
        !ggml_is_contiguous(a) ||
        !ggml_is_contiguous(op))                return "non-contiguous operand";
    if (a->ne[0] != w->ne[0])                   return "K mismatch between operands";
    if (w->ne[2] != 1 || w->ne[3] != 1 ||
        a->ne[2] != 1 || a->ne[3] != 1 ||
        op->ne[2] != 1 || op->ne[3] != 1)       return "extra batch dimensions";
    if (op->ne[0] != w->ne[1])                  return "output rows != weight rows";
    if (b1_route_tag(w->ne[1], w->ne[0], ggml_xdna_b1_artifact_n(op->ne[1])) == NULL)
                                                return "shape or batch not in the table (N must be 64/128/256/512)";
    if (a->ne[1] != op->ne[1])                  return "activation N != output N";
    return NULL;
}

static inline bool ggml_xdna_b1_supports_op(const ggml_tensor * op) {
    return ggml_xdna_b1_route_of(op, NULL);
}

// Census of a graph that was actually built, not a capability query.
//
// supports_op is the wrong place to count: it may be called on the fallback graph, several times
// for the same node, or not at all for nodes already assigned elsewhere. This walks the graph the
// scheduler is about to split, so the number means "how many nodes in THIS graph the route could
// run", independent of which backend they land on.
//
// Needs the complete ggml_cgraph, so the including translation unit must have ggml-backend-impl.h
// (or whatever defines it) in scope. Assigned-to-XDNA is deliberately absent: the assignment lives
// in the split, not in the graph, and only the scheduler can report it.
struct ggml_xdna_b1_census {
    int mul_mat;    // every MUL_MAT in the graph, the denominator
    int eligible;   // those the gate would accept
};

// Takes the node array, not the cgraph: the complete ggml_cgraph type is not visible from every
// translation unit that needs this, and the counts do not need it. Callers pass graph->nodes and
// graph->n_nodes.
static inline ggml_xdna_b1_census ggml_xdna_b1_census_nodes(
        const struct ggml_tensor * const * nodes, int n_nodes) {
    ggml_xdna_b1_census c{ 0, 0 };
    if (nodes == NULL || n_nodes <= 0) {
        return c;
    }
    for (int i = 0; i < n_nodes; ++i) {
        const struct ggml_tensor * node = nodes[i];
        if (node != NULL && node->op == GGML_OP_MUL_MAT) {
            ++c.mul_mat;
            if (ggml_xdna_b1_supports_op(node)) {
                ++c.eligible;
            }
        }
    }
    return c;
}

#endif // B1_GATE_H

