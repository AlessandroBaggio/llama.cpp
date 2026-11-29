#pragma once

#include "ggml.h"

#include <cstddef>
#include <array>
#include <cstdint>
#include <string>
#include <memory>
#include <vector>

struct ggml_backend_xdna_xrt_session;

namespace ggml_xdna_ffn {
// Quantisation of one FFN dispatch, as the (gate/up, down) type pair.
//
// `mix` is the combination Qwen3.5-4B-Q4_K_M actually produces on 16 of its 33
// layers: gate/up Q4_K, down Q6_K. The kernels take the pair as two independent
// runtime mode RTPs, so one dispatch can carry both.
enum class mode { q4, q6, mix, q8 };

// The mode a role-specific kernel must run in. `mix` is never passed down.
inline mode gate_up_mode(mode m) noexcept {
    return m == mode::q6 ? mode::q6 : (m == mode::q8 ? mode::q8 : mode::q4);
}
inline mode down_mode(mode m) noexcept {
    return m == mode::q4 ? mode::q4 : (m == mode::q8 ? mode::q8 : mode::q6);
}

// Map the two weight types to a mode. Returns false for combinations no quantised
// model produces (gate/up Q6_K with down Q4_K), which the caller must reject
// rather than silently pick a side.
inline bool is_kquant(ggml_type t) noexcept {
    return t == GGML_TYPE_Q4_K || t == GGML_TYPE_Q6_K;
}

inline bool mode_from_types(ggml_type gate_up, ggml_type down, mode * out) noexcept {
    // Q8_0 is the format of blk.32 in Qwen3.5-4B-Q4_K_M. It must be uniform: no
    // quantised model mixes Q8_0 with a K-quant in one FFN block, and a partial
    // match would have to pick a side silently. The packers reject it for now, so
    // recognising the mode changes no behaviour.
    if (gate_up == GGML_TYPE_Q8_0 && down == GGML_TYPE_Q8_0) {
        if (out) *out = mode::q8;
        return true;
    }
    if (!is_kquant(gate_up) || !is_kquant(down)) return false;
    const bool gq4 = gate_up == GGML_TYPE_Q4_K;
    const bool dq4 = down == GGML_TYPE_Q4_K;
    if (gq4 && dq4) { if (out) *out = mode::q4; return true; }
    if (!gq4 && !dq4) { if (out) *out = mode::q6; return true; }
    if (gq4 && !dq4) { if (out) *out = mode::mix; return true; }
    return false;
}

inline const char * mode_name(mode m) noexcept {
    switch (m) {
        case mode::q4: return "Q4_K";
        case mode::q6: return "Q6_K";
        default:       return "Q4_KxQ6_K";
    }
}

inline const char * atomic_node_name(mode m) noexcept {
    switch (m) {
        case mode::q4: return "xdna_ffn_q4_atomic";
        case mode::q6: return "xdna_ffn_q6_atomic";
        default:       return "xdna_ffn_mix_atomic";
    }
}
inline bool valid_memory_groups(const std::array<int, 4> & groups) noexcept {
    constexpr uint32_t memory_indices[4] = {1, 0, 0, 0};
    int slot = -1;
    for (size_t i = 0; i < groups.size(); ++i) {
        if (groups[i] < 0) return false;
        const uint32_t id = static_cast<uint32_t>(groups[i]);
        const int current_slot = static_cast<int>((id >> 16) & 0xffu);
        if ((id & 0xffffu) != memory_indices[i] || ((id >> 24) & 0xffu) != 0 ||
            (slot >= 0 && current_slot != slot)) return false;
        slot = current_slot;
    }
    return true;
}
inline constexpr uint32_t task335_opcode = 3;
inline constexpr uint32_t task335_instruction_words = 86840;
template <typename Kernel, typename Instructions, typename GateUp, typename Down, typename Output>
auto submit_task335_kernel(Kernel & kernel, Instructions & instructions, GateUp & gateup,
                           Down & down, Output & output)
    -> decltype(kernel(task335_opcode, instructions, task335_instruction_words, gateup, down, output)) {
    return kernel(task335_opcode, instructions, task335_instruction_words, gateup, down, output);
}
// Off on purpose. Nothing in llama.cpp constructs an FFN node, so enabling this
// would change no behaviour; and the measured FFN dispatch at M=9216 costs
// 13.2 ms for 28 MB of weights (~2.4 GB/s, no device residency), about 13x worse
// than the CPU path it would replace. The gate stays closed until the weight
// traffic per token drops, which needs batching, not a flag.
// scheduler_allows_q4_matvec: 9216 is excluded by the same measurement; the
// shapes below it are small enough that the transfer is not the whole cost.
// Temporarily ON: the per-op path is being tested as the carrier for the FFN now
// that R13 (the M=9216 refusal) is removed.
inline constexpr bool scheduler_ffn_dispatch_enabled = false;
inline constexpr bool scheduler_allows_q4_matvec(int64_t rows) noexcept {
    return rows == 1024 || rows == 4096 || rows == 8192;
}
class runtime;

struct graph_match {
    const ggml_tensor * gate = nullptr;
    const ggml_tensor * up = nullptr;
    const ggml_tensor * down = nullptr;
    const ggml_tensor * input = nullptr;
    const ggml_tensor * output = nullptr;
    mode selected = mode::q4;
};

bool recognize(const ggml_cgraph * graph, graph_match * match, std::string * reason);
bool validate_capture_identity(const graph_match & graph, int64_t * layer_index);

struct invocation {
    mode selected = mode::q4;
    uint64_t diagnostic_sequence = 0;
    uint64_t timing_dispatch_id = 0;
    std::string diagnostic_directory;
    std::vector<uint8_t> diagnostic_q8;
    std::vector<uint8_t> instructions;
    std::vector<uint8_t> gateup;
    std::vector<uint8_t> down;
};

struct timings {
    uint64_t packing_ns = 0;
    uint64_t upload_sync_ns = 0;
    uint64_t submit_wait_ns = 0;
    uint64_t download_sync_ns = 0;
    uint64_t total_ns = 0;
};
bool verify_instruction_file(mode selected, const char * path);
const char * task335_xclbin_sha256() noexcept;

bool execute_graph(const ggml_cgraph * graph, const char * q4_instructions, const char * q6_instructions,
                   const char * xclbin_path, runtime & xrt, float * output, size_t output_elements,
                   timings * elapsed, std::string * error, const char * mix_instructions = nullptr);

class q4_weight_cache {
public:
    struct stats {
        uint64_t hits = 0, misses = 0, evictions = 0, invalidations = 0, fallbacks = 0;
        uint64_t native_bytes_packed = 0, static_bytes_reused = 0;
        size_t bytes = 0, peak_bytes = 0, limit_bytes = 0;
        uint64_t h2d_requested = 0, h2d_avoided = 0;
        bool enabled = false;
    };
    q4_weight_cache();
    ~q4_weight_cache();
    q4_weight_cache(const q4_weight_cache &) = delete;
    q4_weight_cache & operator=(const q4_weight_cache &) = delete;
    stats snapshot() const;
    void invalidate(const graph_match & graph) noexcept;
private:
    struct impl;
    std::unique_ptr<impl> p_;
    friend bool pack_weights(const graph_match &, const std::vector<uint8_t> &, invocation *, std::string *, timings *, q4_weight_cache *);
};

bool pack_weights(const graph_match & graph, const std::vector<uint8_t> & instructions,
                  invocation * result, std::string * error, timings * elapsed = nullptr,
                  q4_weight_cache * cache = nullptr);
bool pack(const graph_match & graph, const char * q4_instructions, const char * q6_instructions,
          invocation * result, std::string * error, timings * elapsed = nullptr, q4_weight_cache * cache = nullptr,
          const char * mix_instructions = nullptr);

class runtime {
public:
    virtual ~runtime() = default;
    virtual bool open(const char * xclbin_path, const char * expected_sha256, std::string * error) = 0;
    virtual bool allocate(size_t instruction_bytes, size_t gateup_bytes, size_t down_bytes,
                          size_t output_bytes, std::string * error) = 0;
    virtual bool upload(const invocation & input, std::string * error) = 0;
    virtual bool submit_and_wait(std::string * error) = 0;
    virtual bool download(float * output, size_t elements, std::string * error) = 0;
    virtual q4_weight_cache * q4_cache() noexcept { return nullptr; }
    virtual void close() noexcept = 0;
};

bool execute(runtime & xrt, const char * xclbin_path, const invocation & input,
             float * output, size_t output_elements, timings * elapsed, std::string * error);

class xrt_runtime final : public runtime {
public:
    explicit xrt_runtime(ggml_backend_xdna_xrt_session * session = nullptr, q4_weight_cache * cache = nullptr);
    ~xrt_runtime() override;
    bool open(const char * xclbin_path, const char * expected_sha256, std::string * error) override;
    bool allocate(size_t instruction_bytes, size_t gateup_bytes, size_t down_bytes,
                  size_t output_bytes, std::string * error) override;
    bool upload(const invocation & input, std::string * error) override;
    bool submit_and_wait(std::string * error) override;
    bool download(float * output, size_t elements, std::string * error) override;
    q4_weight_cache * q4_cache() noexcept override;
    void close() noexcept override;
private:
    struct impl;
    impl * p_;
};
} // namespace ggml_xdna_ffn
